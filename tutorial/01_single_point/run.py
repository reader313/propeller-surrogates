"""Tutorial 1: one design at one operating point, predicted with each of the four surrogates.

Run from the repository root:  python tutorial/01_single_point/run.py
"""
from pathlib import Path

import propsurr

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[1] / "models"

row = propsurr.read_cases(HERE / "input.csv")[0]
design = [float(row[v]) for v in propsurr.VARIABLES]
J, n_rpm = float(row["J"]), float(row["n_rpm"])
print(f"family {row['family']}, D = {row['D_in']} in, J = {J}, n = {n_rpm:.0f} rpm\n")
print(f"{'model':<8}{'ct':>10}{'cp':>10}{'eta':>8}{'sd ln ct':>10}{'sd ln cp':>10}{'outside':>9}")
for name in propsurr.MODELS:
    model = propsurr.load_model(MODELS / f"{name}.npz")
    bem = dict(ct_bem=float(row["ct_bem"]), cp_bem=float(row["cp_bem"])) if model.needs_bem else {}
    p = model.predict(row["family"], design, J, n_rpm, **bem)
    print(f"{name:<8}{p['ct'][0]:>10.5f}{p['cp'][0]:>10.5f}{p['eta'][0]:>8.4f}"
          f"{p['ct_rel_sd'][0]:>10.4f}{p['cp_rel_sd'][0]:>10.4f}{int(p['n_outside'][0]):>9d}")
