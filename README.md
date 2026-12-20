# propeller-surrogates

Trained surrogate models that predict the thrust and power coefficients of small two-bladed UAV propellers, with the
code to run them. They were developed in a study of the author on surrogate-based propeller optimization; the related
publication will be linked here when it is available.

## Contents

| Folder | Content |
|---|---|
| `models/` | the four trained surrogates as `.npz` files (plain arrays, no pickle) |
| `src/propsurr/` | prediction code (NumPy and SciPy only) |
| `tutorial/` | three worked examples with input files |
| `tests/` | checks that an installation reproduces the reference predictions |

The repository contains prediction code only. How the data were generated and how the models were built is described
in the paper.

## Installation

With conda:

```
conda env create -f environment.yml
conda activate propsurr
pip install -e .
python -m pytest tests
```

With pip only (Python 3.10 or newer):

```
pip install -e ".[test]"
python -m pytest tests
```

## Quick start

```python
import propsurr

model = propsurr.load_model("models/gp0.npz")
design = [0.9439, 0.7422, 0.8799, 0.8961,       # chord ratios at r/R = 0.30, 0.50, 0.90, 0.95
          10.9445, 10.9363, 9.0795, 6.6561,     # blade-angle offsets (deg) at r/R = 0.30, 0.45, 0.65, 0.95
          0.958, 1.0172, 0.9238,                # thickness ratios at r/R = 0.30, 0.60, 0.90
          9.1979]                               # diameter (in)
p = model.predict("apc_type", design, J=0.6, n_rpm=5000)
print(p["ct"], p["cp"], p["eta"])
```

The BEM-informed models also need the BEM coefficients of the same design and operating point:
`model.predict(family, design, J, n_rpm, ct_bem=..., cp_bem=...)`. See `tutorial/` for complete examples and the
command line tool (`python -m propsurr`).

## Models

| File | Name in the paper | Description | Inputs besides the design and operating point |
|---|---|---|---|
| `gp0.npz` | GP-0 | Gaussian-process regression, one model per family | none |
| `gp_b.npz` | GP-B | Gaussian-process regression, one model per family | `ct_bem`, `cp_bem` |
| `mtgp_b.npz` | MTGP-B | multi-task Gaussian-process regression over the three families | `ct_bem`, `cp_bem` |
| `nn_b.npz` | NN-B | ensemble of 8 multilayer perceptrons per family; predicts ln(y / y_BEM) | ln `ct_bem`, ln `cp_bem` |

"B" marks the BEM-informed models; GP-0 uses the design variables and the operating point only.

## Inputs

**Family** (blade sections; each family has a template blade, see the paper):

| `family` | Sections |
|---|---|
| `apc_type` | E63 at the root (r/R = 0.162) blending linearly to NACA 4412 at r/R = 0.736 |
| `e63` | E63 over the whole blade |
| `clark_y` | Clark-Y over the whole blade |

**Design variables** (relative to the family template; subscript t = template):

| Column | Meaning |
|---|---|
| `chord_ratio_r030`, `_r050`, `_r090`, `_r095` | chord ratio c / c_t at r/R = 0.30, 0.50, 0.90, 0.95 |
| `beta_offset_r030_deg`, `_r045_deg`, `_r065_deg`, `_r095_deg` | blade-angle offset β − β_t (deg) at r/R = 0.30, 0.45, 0.65, 0.95 |
| `tc_ratio_r030`, `_r060`, `_r090` | thickness ratio (t/c) / (t/c)_t at r/R = 0.30, 0.60, 0.90 |
| `D_in` | diameter D (in) |

**Operating point:** advance ratio `J` = V / (n D) and rotational speed `n_rpm` (rpm).

**BEM coefficients** (`ct_bem`, `cp_bem`, BEM-informed models only): thrust and power coefficients of the same design
and operating point from the blade-element-momentum set-up described in the paper. The tutorial input files contain
these values. For other designs, use `gp0`, or supply BEM values computed as described in the paper; values from a
different BEM implementation can change the predictions.

**Scaling.** Inputs are scaled linearly with fixed per-family bounds (lo, hi) stored in the model files. These bounds
are not the limits of the training data, which fill a rotated box, so scaled values between about −0.5 and 1.5 are
normal.

## Outputs

| Key / column | Meaning |
|---|---|
| `ct`, `cp` | thrust and power coefficients, C_T = T / (ρ n² D⁴), C_P = P / (ρ n³ D⁵), n in rev/s |
| `eta` | efficiency J C_T / C_P |
| `ct_rel_sd`, `cp_rel_sd` | the model's standard deviation of ln C_T and ln C_P (about the relative standard deviation) |
| `n_outside` | number of inputs outside the per-variable minimum and maximum of the training data |

`n_outside` is a coarse extrapolation warning; the paper uses a stricter support criterion. A value above zero means
the prediction is an extrapolation and should be treated with care.

## Tested with

- Python 3.12.10, NumPy 2.4.4, SciPy 1.18.0 (Windows 11): full test suite passed.
- Python 3.13.3, NumPy 2.2.5, SciPy 1.15.2 (Linux): the reference predictions were reproduced with relative
  differences below 1e-9.

## Citation

The models, this code and the RANS dataset they were trained on are archived on Zenodo:

> F. Baykal, *Small UAV propeller RANS dataset and surrogate models*, version 1.0.0, Zenodo, 2026.
> https://doi.org/10.5281/zenodo.25458492

The related publication will be added when it is available.

## License

MIT for the code and the model files; see `LICENSE`.
