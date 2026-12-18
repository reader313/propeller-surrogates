# Tutorials

Run each tutorial from the repository root after installing the package (see the main README).
The input files are ordinary CSV files; copy one and change the values to predict your own cases.

| Tutorial | What it shows | Command |
|---|---|---|
| `01_single_point` | One design at one operating point, predicted with each of the four surrogates | `python tutorial/01_single_point/run.py` |
| `02_batch` | Several designs of all three families from a CSV file; results written to a CSV file | `python tutorial/02_batch/run.py` |
| `03_j_sweep` | One design over a range of advance ratios at a fixed rotational speed | `python tutorial/03_j_sweep/run.py` |

The command line tool does the same as tutorial 2 for any input file:

```
python -m propsurr --model models/gp0.npz models/gp_b.npz models/mtgp_b.npz models/nn_b.npz --input tutorial/02_batch/input.csv
```

## Input columns

| Column | Meaning |
|---|---|
| `case` | free label |
| `family` | `apc_type`, `e63` or `clark_y` |
| 12 design variables | see the main README |
| `J` | advance ratio V / (n D) |
| `n_rpm` | rotational speed (rpm) |
| `ct_bem`, `cp_bem` | BEM thrust and power coefficients of the same design and operating point; needed by `gp_b`, `mtgp_b` and `nn_b`, ignored by `gp0` |

The example designs are not designs from the paper; they were made for these tutorials only.
