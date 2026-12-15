"""The two-stage reconstruction of the GNSS experiment (run_shred.py, run_deeponet.py, run_senseiver.py).

Rows per model X: Climatology (no sensors), X (stage 1), X, stages 1-2 (stage 1 + stage 2, A e(t) + c + g(E(t)) with g = X).
Stage 1 is cross-fitted over contiguous blocks of the training period (CONFIG "crossfit_folds", with a buffer of CONFIG "buffer_days"); stage 2 is trained on these out-of-sample residuals.
"""
from collections import OrderedDict

import numpy as np

import gnss_backbones as BB
import gnss_data as D
import gnss_models as PM
import gnss_run as R
from gnss_config import SHARED

CLIM = "Climatology (no sensors)"


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2)))


def residual_windows(data, prev, ch, tids, lags):
    """Residual of a previous prediction `prev` (T, P; NaN where unavailable): X (n, lags, p) at the sensors, Y (n, P) of the field, and ok (windows without missing values)."""
    y = data["y"]
    E = y - prev
    X = D.windows(E, ch, tids, lags)
    Y = E[tids]
    ok = np.isfinite(X).all((1, 2)) & np.isfinite(Y).all(1)
    return X, Y, ok


def full(T, P, tids, values):
    out = np.full((T, P), np.nan)
    out[tids] = values
    return out


def mask_before(a, t0):
    b = a.copy()
    b[:t0] = np.nan
    return b


def blocks(data, k):
    """Contiguous blocks of the training days."""
    tr = np.nonzero(data["split"] == 0)[0]
    return [b for b in np.array_split(tr, int(k))]


def outside(ids, block, buffer):
    """Targets of `ids` outside `block`, at least `buffer` days from its edges."""
    return ids[(ids < block[0] - buffer) | (ids > block[-1] + buffer)]


class Stage2:
    """Stage 2, A e(t) + c + g(E(t)), on (residual history at the sensors, residual field) pairs.
    A and c are fitted first (closed form, ridge penalty selected among `alphas` on the held-out channels of the validation period), and g then with A and c fixed.
    """

    def __init__(self, kind, alphas, held, geo):
        self.kind, self.alphas, self.held, self.geo = kind, list(alphas), np.asarray(held), geo
        self.lin, self.net = None, None

    def fit(self, Xtr, Ytr, Xva, Yva, ch, arch, tcfg, epochs, label):
        scores = []
        for a in self.alphas:
            lin = PM.Linear(a).fit(Xtr, Ytr)
            scores.append((rms((Yva - lin.predict(Xva))[:, self.held]), a, lin))
        self.lin = min(scores, key=lambda x: x[0])[2]
        Ytr, Yva = Ytr - self.lin.predict(Xtr), Yva - self.lin.predict(Xva)
        self.net = BB.fit(self.kind, Xtr, Ytr, Xva, Yva, ch, arch, tcfg, epochs, label, self.geo)
        return self

    def predict(self, X):
        return self.net.predict(X) + self.lin.predict(X)


def run_seed(ex, cfg, kind, data, s):
    L = int(SHARED["lags"])
    T, P = data["y"].shape
    ch, held = s.ch, s.held
    E = ex.epochs
    arch, tc = cfg["arch"], cfg["train"]
    y = data["y"]
    t_all = np.arange(L - 1, T)
    i_va = int(np.nonzero(data["split"] == 1)[0][0])
    tr_ids, va_ids, te_ids = D.target_ids(data, 0, L), D.target_ids(data, 1, L), s.test_tids
    folds = blocks(data, cfg["crossfit_folds"])
    buf = int(cfg["buffer_days"])
    geo = {"lat": data["lat"], "lon": data["lon"], "sensor_stations": s.st}
    X1 = BB.LABELS[kind]
    rows_test, rows_val = OrderedDict(), OrderedDict()
    rows_test[CLIM], rows_val[CLIM] = data["clim"][te_ids], data["clim"][va_ids]

    # Stage 1 and its cross-fitted copies
    Xtr1, Ytr1 = D.windows(y, ch, tr_ids, L), y[tr_ids]
    Xva1, Yva1 = D.windows(y, ch, va_ids, L), y[va_ids]
    f1 = BB.fit(kind, Xtr1, Ytr1, Xva1, Yva1, ch, arch, tc, E(tc["epochs"]), "stage 1 (%s)" % X1, geo)
    P1 = full(T, P, t_all, f1.predict(D.windows(y, ch, t_all, L)))
    P1o = np.full((T, P), np.nan)
    for k, b in enumerate(folds):
        ids = outside(tr_ids, b, buf)
        fc = BB.fit(kind, D.windows(y, ch, ids, L), y[ids], Xva1, Yva1, ch, arch, tc, E(tc["epochs"]),
                    "stage-1 copy %d/%d" % (k + 1, len(folds)), geo)
        tb = b[b >= L - 1]
        P1o[tb] = fc.predict(D.windows(y, ch, tb, L))
    rows_val[X1], rows_test[X1] = P1[va_ids], P1[te_ids]

    # Stage 2
    prev_v = mask_before(P1, i_va)
    Xb, Yb, okb = residual_windows(data, P1o, ch, tr_ids, L)
    Xv, Yv, okv = residual_windows(data, prev_v, ch, va_ids, L)
    Xall, _, ok_all = residual_windows(data, P1, ch, t_all, L)
    args = (Xb[okb], Yb[okb], Xv[okv], Yv[okv], ch, arch, tc, E(tc["epochs"]))
    # The reported runs trained, at this point of the random-number stream, a network on the residual ("auxiliary") whose results are not reported.
    # It is still trained and discarded, so that stage 2 below is reproduced exactly.
    BB.fit(kind, *args, "auxiliary", geo)
    st = Stage2(kind, cfg["skip_alphas"], held, geo).fit(*args, "stage 2")
    P12 = P1 + full(T, P, t_all[ok_all], st.predict(Xall[ok_all]))
    nm = "%s, stages 1-2" % X1
    rows_val[nm], rows_test[nm] = P12[va_ids], P12[te_ids]
    if not np.isfinite(np.stack(list(rows_test.values()))).all():
        raise RuntimeError("a test prediction has missing values")
    ex.record(data, s, rows_test, rows_val)


def main(name, cfg, kind):
    SHARED["sensors"]["n_stations"] = int(cfg["sensor_stations"])
    with R.Experiment(name, cfg) as ex:
        ex.start()
        print("device: %s" % PM.DEVICE)
        for seed in ex.seeds:
            run_seed(ex, cfg, kind, ex.data, ex.seed_setup(seed))
