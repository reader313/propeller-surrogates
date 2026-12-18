"""Tutorial 2: several designs of all three families from a CSV file, all four surrogates, results to a CSV file.

Run from the repository root:  python tutorial/02_batch/run.py
The same with the command line tool:
  python -m propsurr --model models/gp0.npz models/gp_b.npz models/mtgp_b.npz models/nn_b.npz \
      --input tutorial/02_batch/input.csv --output results_batch.csv
"""
from pathlib import Path

import propsurr

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[1] / "models"

rows = propsurr.read_cases(HERE / "input.csv")
all_rows, all_results, names = [], [], []
for name in propsurr.MODELS:
    model = propsurr.load_model(MODELS / f"{name}.npz")
    results = propsurr.predict_rows(model, rows)
    all_rows += rows
    all_results += results
    names += [name] * len(rows)
out = Path("results_batch.csv")
propsurr.write_results(out, all_rows, all_results, names)
print(f"{len(all_results)} predictions ({len(rows)} cases x {len(propsurr.MODELS)} models) written to {out.resolve()}")
