"""Tutorial 3: one design swept over the advance ratio J at a fixed rotational speed, all four surrogates.

Run from the repository root:  python tutorial/03_j_sweep/run.py
Writes results_j_sweep.csv; if matplotlib is installed, also results_j_sweep.png (ct, cp and eta against J).
"""
from pathlib import Path

import numpy as np

import propsurr

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[1] / "models"

rows = propsurr.read_cases(HERE / "input.csv")
family = rows[0]["family"]
design = [float(rows[0][v]) for v in propsurr.VARIABLES]          # the same design in every row
J = np.array([float(r["J"]) for r in rows])
n_rpm = np.array([float(r["n_rpm"]) for r in rows])
bem = dict(ct_bem=np.array([float(r["ct_bem"]) for r in rows]), cp_bem=np.array([float(r["cp_bem"]) for r in rows]))

curves = {}
for name in propsurr.MODELS:
    model = propsurr.load_model(MODELS / f"{name}.npz")
    curves[name] = model.predict(family, design, J, n_rpm, **(bem if model.needs_bem else {}))

out = Path("results_j_sweep.csv")
with open(out, "w", encoding="utf-8") as f:
    f.write("J," + ",".join(f"{q}_{m}" for m in curves for q in ("ct", "cp", "eta")) + "\n")
    for i, j in enumerate(J):
        f.write(f"{j:.2f}," + ",".join(f"{curves[m][q][i]:.6g}" for m in curves for q in ("ct", "cp", "eta")) + "\n")
print(f"sweep of {len(J)} points written to {out.resolve()}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib not installed: no plot")
else:
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for m, p in curves.items():
        for a, q in zip(ax, ("ct", "cp", "eta")):
            a.plot(J, p[q], marker="o", ms=3, lw=1.5, label=m)
    for a, q in zip(ax, ("$C_T$", "$C_P$", r"$\eta$")):
        a.set_xlabel("J")
        a.set_ylabel(q)
        a.grid(alpha=0.3)
    ax[0].legend(frameon=False)
    fig.savefig("results_j_sweep.png", dpi=150)
    print(f"plot written to {Path('results_j_sweep.png').resolve()}")
