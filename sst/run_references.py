"""The references on the SST data: the climatology (no sensors) and the ridge regression on the 25-sample sensor history, three sensor layouts (seeds).

The ridge penalty is chosen per seed on the validation years from a grid relative to the mean squared singular value of the training inputs.
"""
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))    # the repository root
import numpy as np

import sst_run as R

CONFIG = {
    "smoke": False,
    "ridge_alpha_grid": [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0],
}

STAGES = ["climatology (no sensors)", "ridge (25-sample history)"]


def ridge(Xtr, Ytr, Xva, Yva, held, grid):
    xm, xs = Xtr.mean(0), Xtr.std(0) + 1e-12
    ym, ys = Ytr.mean(0), Ytr.std(0) + 1e-12
    U, S, Vt = np.linalg.svd((Xtr - xm) / xs, full_matrices=False)
    UtY = U.T @ ((Ytr - ym) / ys)
    s2 = float(np.mean(S ** 2))
    Xv = (Xva - xm) / xs
    best = None
    for g in grid:
        a = g * s2
        Wm = Vt.T @ ((S / (S ** 2 + a))[:, None] * UtY)
        err = np.sqrt(np.mean(((Xv @ Wm) * ys + ym - Yva)[:, held] ** 2))
        if best is None or err < best[0]:
            best = (err, g, Wm)
    Wm = best[2]
    return lambda X: ((X - xm) / xs) @ Wm * ys + ym


def run_seed(ex, cfg, s):
    flat_clim = ex.clim.reshape(ex.clim.shape[0], -1)
    win, rows = s.win, s.rows
    out_val, out_test = OrderedDict(), OrderedDict()
    out_val[STAGES[0]], out_test[STAGES[0]] = flat_clim[s.tid["val"]], flat_clim[s.tid["test"]]
    X = win["X"].reshape(len(win["X"]), -1)
    f = ridge(X[rows["train"]], win["Y"][rows["train"]], X[rows["val"]], win["Y"][rows["val"]], s.held,
              cfg["ridge_alpha_grid"])
    out_val[STAGES[1]], out_test[STAGES[1]] = f(X[rows["val"]]), f(X[rows["test"]])
    ex.record(s, out_test, out_val)


def main(cfg=CONFIG):
    with R.Experiment("references", cfg) as ex:
        ex.start()
        for seed in ex.seeds:
            run_seed(ex, cfg, ex.seed_setup(seed))


if __name__ == "__main__":
    main()
