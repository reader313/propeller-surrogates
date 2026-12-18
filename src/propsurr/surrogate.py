"""Loading a model file and predicting propeller thrust and power coefficients.

A model file (.npz, read with allow_pickle=False) holds one of four surrogates:

  gp0     Gaussian-process regression, one model per family, design variables only
  gp_b    Gaussian-process regression, one model per family, BEM thrust and power coefficients as extra inputs
  mtgp_b  multi-task Gaussian-process regression over the three families, BEM coefficients as extra inputs
  nn_b    ensemble of multilayer perceptrons, one per family, log BEM coefficients as extra inputs,
          output = BEM coefficient x exp(network output)

Inputs per operating point: family, the 12 design variables of VARIABLES, advance ratio J, rotational speed n_rpm and,
for the BEM-informed models, ct_bem and cp_bem. Outputs: ct, cp, eta = J ct / cp and the standard deviation of
ln ct and ln cp (ct_rel_sd, cp_rel_sd, i.e. approximately relative standard deviations).
"""
from pathlib import Path

import numpy as np

from .gp import GaussianProcess, MultiTaskGP
from .mlp import MLPEnsemble

FORMAT = "propsurr-1"
MODELS = ("gp0", "gp_b", "mtgp_b", "nn_b")
FAMILIES = ("apc_type", "e63", "clark_y")
VARIABLES = ("chord_ratio_r030", "chord_ratio_r050", "chord_ratio_r090", "chord_ratio_r095",
             "beta_offset_r030_deg", "beta_offset_r045_deg", "beta_offset_r065_deg", "beta_offset_r095_deg",
             "tc_ratio_r030", "tc_ratio_r060", "tc_ratio_r090", "D_in")
OPERATING = ("J", "n_rpm")
BEM_INPUTS = ("ct_bem", "cp_bem")
OUTPUTS = ("ct", "cp")
J_OFFSET, J_SPAN = 0.3, 0.6              # J scaled as (J - 0.3) / 0.6
RPM_OFFSET, RPM_SPAN = 3000.0, 4000.0     # n scaled as (n - 3000) / 4000


def _rel_sd(mu, s):
    return np.where(mu > 0, s / np.maximum(np.abs(mu), 1e-12), np.nan)


def _str(z, key):
    return str(z[key][()])


class Surrogate:
    """A loaded surrogate; use load_model(path) to create one."""

    def __init__(self, z):
        if _str(z, "format") != FORMAT:
            raise ValueError(f"not a {FORMAT} model file")
        self.name = _str(z, "model")
        if self.name not in MODELS:
            raise ValueError(f"unknown model type: {self.name!r}")
        self.families = tuple(str(f) for f in z["families"])
        if tuple(str(v) for v in z["variables"]) != VARIABLES:
            raise ValueError("model file uses a different variable order")
        self.lo = {f: z[f"{f}.scale_lo"] for f in self.families}
        self.hi = {f: z[f"{f}.scale_hi"] for f in self.families}
        self.train_min = {f: z[f"{f}.train_min"] for f in self.families}
        self.train_max = {f: z[f"{f}.train_max"] for f in self.families}
        self.bem_scale = {f: z[f"{f}.bem_scale"] for f in self.families} if self.name in ("gp_b", "mtgp_b") else {}
        if self.name in ("gp0", "gp_b"):
            self.parts = {f: [self._gp(z, f, f"{f}.{o}") for o in OUTPUTS] for f in self.families}
        elif self.name == "mtgp_b":
            self.parts = [MultiTaskGP(z["X"], z["task"], z[f"{o}.alpha"], z[f"{o}.length_scales"], z[f"{o}.task_cov"],
                                      z[f"{o}.task_var"], z[f"{o}.task_length_scales"], z[f"{o}.noise_var"],
                                      z[f"{o}.y_mean"], z[f"{o}.y_std"], _str(z, "kernel")) for o in OUTPUTS]
        else:
            self.parts = {f: self._mlp(z, f) for f in self.families}

    @staticmethod
    def _gp(z, f, p):
        return GaussianProcess(z[f"{f}.X"], z[f"{p}.alpha"], z[f"{p}.length_scales"], z[f"{p}.signal_var"],
                               z[f"{p}.noise_var"], z[f"{p}.y_mean"], z[f"{p}.y_std"], _str(z, f"{p}.kernel"))

    @staticmethod
    def _mlp(z, f):
        n_members, n_layers = int(z[f"{f}.n_members"]), int(z[f"{f}.n_layers"])
        members = [([z[f"{f}.m{k}.W{i}"] for i in range(n_layers)], [z[f"{f}.m{k}.b{i}"] for i in range(n_layers)])
                   for k in range(n_members)]
        return MLPEnsemble(members, _str(z, f"{f}.activation"), z[f"{f}.x_mean"], z[f"{f}.x_std"], z[f"{f}.y_mean"],
                           z[f"{f}.y_std"])

    @property
    def needs_bem(self):
        return self.name != "gp0"

    def _scaled(self, family, U, J, rpm):
        lo, hi = self.lo[family], self.hi[family]
        return np.c_[(U - lo) / (hi - lo), (J - J_OFFSET) / J_SPAN, (rpm - RPM_OFFSET) / RPM_SPAN]

    def predict(self, family, design, J, n_rpm, ct_bem=None, cp_bem=None):
        """Predict at one or more operating points of one family.

        design: the 12 values of VARIABLES (one row, or one row per point); J, n_rpm, ct_bem, cp_bem: scalars or one
        value per point. Returns a dict of arrays: ct, cp, eta, ct_rel_sd, cp_rel_sd and n_outside (number of the
        14 inputs outside the per-variable range of the training data; a coarse extrapolation warning).
        """
        if family not in self.families:
            raise ValueError(f"unknown family {family!r}; expected one of {self.families}")
        U = np.atleast_2d(np.asarray(design, float))
        if U.shape[1] != len(VARIABLES):
            raise ValueError(f"design needs {len(VARIABLES)} values per row ({', '.join(VARIABLES)})")
        n = max(len(U), np.size(J), np.size(n_rpm))
        U = np.broadcast_to(U, (n, U.shape[1]))
        J = np.broadcast_to(np.asarray(J, float).reshape(-1), (n,))
        rpm = np.broadcast_to(np.asarray(n_rpm, float).reshape(-1), (n,))
        X14 = self._scaled(family, U, J, rpm)
        raw = np.c_[U, J, rpm]
        n_out = np.sum((raw < self.train_min[family]) | (raw > self.train_max[family]), 1)
        if self.needs_bem:
            if ct_bem is None or cp_bem is None:
                raise ValueError(f"model {self.name} needs ct_bem and cp_bem")
            L = np.c_[np.broadcast_to(np.asarray(ct_bem, float).reshape(-1), (n,)),
                      np.broadcast_to(np.asarray(cp_bem, float).reshape(-1), (n,))]
        mu, rel = np.full((n, 2), np.nan), np.full((n, 2), np.nan)
        if self.name == "gp0":
            for j in (0, 1):
                m, s = self.parts[family][j].predict(X14)
                mu[:, j], rel[:, j] = m, _rel_sd(m, s)
        elif self.name == "gp_b":
            X = np.c_[X14, L / self.bem_scale[family]]
            for j in (0, 1):
                m, s = self.parts[family][j].predict(X)
                mu[:, j], rel[:, j] = m, _rel_sd(m, s)
        elif self.name == "mtgp_b":
            X = np.c_[X14, L / self.bem_scale[family]]
            k = self.families.index(family)
            for j in (0, 1):
                m, s = self.parts[j].predict(X, k)
                mu[:, j], rel[:, j] = m, _rel_sd(m, s)
        else:
            ok = (L > 0).all(1)
            if ok.any():
                m, s = self.parts[family].predict(np.c_[X14[ok], np.log(L[ok])])
                mu[ok], rel[ok] = L[ok] * np.exp(m), s
        with np.errstate(divide="ignore", invalid="ignore"):
            eta = J * mu[:, 0] / mu[:, 1]
        return dict(ct=mu[:, 0], cp=mu[:, 1], eta=eta, ct_rel_sd=rel[:, 0], cp_rel_sd=rel[:, 1], n_outside=n_out)


def load_model(path):
    """Load a surrogate from a .npz model file (no pickle)."""
    with np.load(Path(path), allow_pickle=False) as z:
        return Surrogate(z)
