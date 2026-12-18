"""Command line: python -m propsurr --model models/gp_b.npz --input cases.csv [--output results.csv]"""
import argparse
import sys

from .surrogate import load_model
from .table import predict_rows, read_cases, write_results


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m propsurr", description="Predict propeller ct, cp and eta with a surrogate.")
    ap.add_argument("--model", required=True, nargs="+", help="one or more .npz model files")
    ap.add_argument("--input", required=True, help="CSV file of operating points")
    ap.add_argument("--output", help="CSV file for the results (default: print to the screen)")
    a = ap.parse_args(argv)
    rows = read_cases(a.input)
    all_rows, all_res, names = [], [], []
    for path in a.model:
        m = load_model(path)
        res = predict_rows(m, rows)
        all_rows += rows
        all_res += res
        names += [m.name] * len(rows)
    if a.output:
        write_results(a.output, all_rows, all_res, names)
        print(f"wrote {len(all_res)} rows to {a.output}")
    else:
        print(f"{'case':<14}{'model':<8}{'ct':>10}{'cp':>10}{'eta':>8}{'ct_sd%':>8}{'cp_sd%':>8}{'out':>5}")
        for r, p, n in zip(all_rows, all_res, names):
            print(f"{r['case']:<14}{n:<8}{p['ct']:>10.5f}{p['cp']:>10.5f}{p['eta']:>8.4f}"
                  f"{100 * p['ct_rel_sd']:>8.2f}{100 * p['cp_rel_sd']:>8.2f}{int(p['n_outside']):>5d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
