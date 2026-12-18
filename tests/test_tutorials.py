"""Checks that the installed package reproduces the reference predictions of the tutorial cases.

Run from the repository root:  python -m pytest tests     (or: python tests/test_tutorials.py)
"""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

import propsurr

ROOT = Path(__file__).resolve().parents[1]
REF = Path(__file__).resolve().parent / "reference"
TUTORIALS = sorted(p.parent.name for p in (ROOT / "tutorial").glob("*/input.csv"))
COLUMNS = ("ct", "cp", "eta", "ct_rel_sd", "cp_rel_sd")
RTOL = 1e-8


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_files_present():
    assert len(TUTORIALS) == 3
    for name in propsurr.MODELS:
        assert (ROOT / "models" / f"{name}.npz").is_file()


def test_reference_predictions():
    for tut in TUTORIALS:
        rows = propsurr.read_cases(ROOT / "tutorial" / tut / "input.csv")
        for name in propsurr.MODELS:
            model = propsurr.load_model(ROOT / "models" / f"{name}.npz")
            got = propsurr.predict_rows(model, rows)
            ref = _read(REF / f"{tut}__{name}.csv")
            assert [r["case"] for r in ref] == [r["case"] for r in rows]
            for c in COLUMNS:
                a = np.array([float(r[c]) for r in ref])
                b = np.array([p[c] for p in got])
                np.testing.assert_allclose(b, a, rtol=RTOL, atol=0, err_msg=f"{tut} {name} {c}")


def test_inputs_inside_training_range():
    for tut in TUTORIALS:
        rows = propsurr.read_cases(ROOT / "tutorial" / tut / "input.csv")
        for p in propsurr.predict_rows(propsurr.load_model(ROOT / "models" / "gp0.npz"), rows):
            assert p["n_outside"] == 0


def test_command_line(tmp_path):
    out = tmp_path / "results.csv"
    cmd = [sys.executable, "-m", "propsurr", "--model", str(ROOT / "models" / "gp_b.npz"),
           "--input", str(ROOT / "tutorial" / "02_batch" / "input.csv"), "--output", str(out)]
    subprocess.run(cmd, check=True, capture_output=True)
    assert len(_read(out)) == len(_read(ROOT / "tutorial" / "02_batch" / "input.csv"))


def test_bem_inputs_required():
    model = propsurr.load_model(ROOT / "models" / "gp_b.npz")
    row = propsurr.read_cases(ROOT / "tutorial" / "01_single_point" / "input.csv")[0]
    try:
        model.predict(row["family"], [float(row[v]) for v in propsurr.VARIABLES], 0.6, 5000)
    except ValueError:
        return
    raise AssertionError("missing BEM inputs were not reported")


if __name__ == "__main__":
    import tempfile
    test_files_present()
    test_reference_predictions()
    test_inputs_inside_training_range()
    with tempfile.TemporaryDirectory() as d:
        test_command_line(Path(d))
    test_bem_inputs_required()
    print("all checks passed")
