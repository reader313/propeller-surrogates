"""Reading operating points from a CSV file and writing predictions back (standard library csv only)."""
import csv
from pathlib import Path

import numpy as np

from .surrogate import BEM_INPUTS, OPERATING, VARIABLES

RESULT_COLUMNS = ("ct", "cp", "eta", "ct_rel_sd", "cp_rel_sd", "n_outside")


def read_cases(path):
    """Rows of a CSV file with columns case, family, the 12 design variables, J, n_rpm and (optionally) ct_bem, cp_bem."""
    with open(Path(path), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    need = ("case", "family") + VARIABLES + OPERATING
    missing = [c for c in need if rows and c not in rows[0]]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    return rows


def predict_rows(model, rows):
    """Predict every row (grouped by family internally, returned in the input order)."""
    out = [None] * len(rows)
    for fam in dict.fromkeys(r["family"] for r in rows):
        idx = [i for i, r in enumerate(rows) if r["family"] == fam]
        U = np.array([[float(rows[i][v]) for v in VARIABLES] for i in idx])
        J = np.array([float(rows[i]["J"]) for i in idx])
        rpm = np.array([float(rows[i]["n_rpm"]) for i in idx])
        bem = {}
        if model.needs_bem:
            if any(rows[i].get(c, "") == "" for i in idx for c in BEM_INPUTS):
                raise ValueError(f"model {model.name} needs ct_bem and cp_bem in every row")
            bem = {c: np.array([float(rows[i][c]) for i in idx]) for c in BEM_INPUTS}
        p = model.predict(fam, U, J, rpm, **bem)
        for k, i in enumerate(idx):
            out[i] = {c: p[c][k] for c in RESULT_COLUMNS}
    return out


def write_results(path, rows, results, model_name):
    """Write predictions to CSV; model_name is one name for all rows or one name per row."""
    names = [model_name] * len(rows) if isinstance(model_name, str) else list(model_name)
    with open(Path(path), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("case", "family", "J", "n_rpm", "model") + RESULT_COLUMNS)
        for r, p, name in zip(rows, results, names):
            w.writerow((r["case"], r["family"], r["J"], r["n_rpm"], name)
                       + tuple(int(p[c]) if c == "n_outside" else f"{p[c]:.10g}" for c in RESULT_COLUMNS))
