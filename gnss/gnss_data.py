"""GNSS data: loading, station selection, preprocessing, splits, the training climatology, sensors and time-delay windows.

Channels are north, east and up of each station, station-major (channel = 3 * station + component), in mm.
Split codes per day: 0 train, 1 validation, 2 test.
A window's target is its last day; windows may reach back across a split boundary.
"""
import json

import numpy as np
from scipy import ndimage, signal

from gnss_config import DATA_ROOT

COMPONENTS = ("N", "E", "U")
SPLIT_NAMES = ("train", "val", "test")
YEAR = 365.25


def _longest_run(mask):
    best = run = 0
    for m in mask:
        run = run + 1 if m else 0
        best = max(best, run)
    return best


def _harmonics(t_days, n):
    cols = [np.ones_like(t_days)]
    for k in range(1, n + 1):
        cols += [np.cos(2 * np.pi * k * t_days / YEAR), np.sin(2 * np.pi * k * t_days / YEAR)]
    return np.stack(cols, 1)


def _fill(x):
    bad = ~np.isfinite(x)
    if bad.any():
        x = x.copy()
        x[bad] = np.interp(np.nonzero(bad)[0], np.nonzero(~bad)[0], x[~bad])
    return x


def load(dcfg, pcfg, ecfg):
    root = DATA_ROOT / dcfg["tag"]
    gpath = root / dcfg["grid"]
    z = np.load(gpath)
    with open(root / "manifest.json") as f:
        man = json.load(f)
    D = z["disp_mm"].astype(np.float64)                     # (S0, 3, T0), NaN = missing
    S_all = [str(s) for s in z["stations"]]
    dates0 = z["dates"].astype(str)
    sig0 = z["sigma_mm"].astype(np.float64)
    T0 = len(dates0)
    a = int(np.searchsorted(dates0, dcfg["analysis_start"]))
    end = T0 - int(pcfg["trim_days"])
    i_tr, i_va = (int(np.searchsorted(dates0, dcfg[k])) for k in ("train_end", "val_end"))

    # Station selection (analysis period)
    keep, why = [], {"coverage": 0, "gap": 0}
    for i in range(len(S_all)):
        miss = np.isnan(D[i, 0, a:end])
        if 1.0 - miss.mean() < dcfg["min_coverage"]:
            why["coverage"] += 1
        elif _longest_run(miss) > dcfg["max_gap_days"]:
            why["gap"] += 1
        else:
            keep.append(i)
    D, sig = D[keep], sig0[keep]
    stations = [S_all[i] for i in keep]
    lat, lon = z["lat"][keep].astype(float), z["lon"][keep].astype(float)
    S = len(stations)
    t = np.arange(T0, dtype=np.float64)
    obs = np.isfinite(D)

    # Step offsets, outliers, gap filling (whole record)
    n_steps, n_out = [], 0
    X = np.zeros_like(D)
    steps_removed = {}
    for i, s in enumerate(stations):
        sd = sorted({st["date"] for st in man["stations"][s]["steps_in_store_window"]
                     if dates0[0] < st["date"] <= dates0[-1]}) if pcfg["remove_steps"] else []
        ks = [int(np.searchsorted(dates0, d)) for d in sd]
        n_steps.append(len(ks))
        Hs = np.stack([(t >= k).astype(float) for k in ks], 1) if ks else np.zeros((T0, 0))
        A = np.concatenate([_harmonics(t, 2), (t - t.mean())[:, None] / YEAR, Hs], 1)
        offs = []
        for c in range(3):
            y = D[i, c].copy()
            ok = np.isfinite(y)
            for _ in range(2):                                 # fit, flag outliers, refit
                coef = np.linalg.lstsq(A[ok], y[ok], rcond=None)[0]
                r = y - A @ coef
                rm = ndimage.median_filter(_fill(r), size=int(pcfg["outlier_window_days"]), mode="nearest")
                dev = r - rm
                mad = np.nanmedian(np.abs(dev[ok] - np.nanmedian(dev[ok])))
                out = ok & (np.abs(dev) > pcfg["outlier_mad"] * 1.4826 * max(mad, 1e-9))
                ok = ok & ~out
            n_out += int((np.isfinite(y) & ~ok).sum())
            y[~ok] = np.nan
            obs[i, c] = ok
            off = Hs @ coef[A.shape[1] - Hs.shape[1]:] if ks else 0.0
            X[i, c] = _fill(y - off)
            offs.append(np.round(coef[A.shape[1] - Hs.shape[1]:], 2).tolist() if ks else [])
        steps_removed[s] = {"dates": sd, "offsets_mm_NEU": offs}

    # Channels: station-major
    Y = X.transpose(2, 0, 1).reshape(T0, S * 3)
    OBS = obs.transpose(2, 0, 1).reshape(T0, S * 3)
    SIG = sig.transpose(2, 0, 1).reshape(T0, S * 3)

    # Climatology (training days) and slow background (zero-phase low-pass of the anomaly)
    test_days = end - i_va
    hp = pcfg["highpass_days"] or test_days / float(ecfg["n_cycles"])
    H = _harmonics(t, int(pcfg["n_harmonics"]))
    trm = np.zeros(T0, bool)
    trm[a:i_tr] = True
    clim = np.zeros_like(Y)
    for p in range(Y.shape[1]):
        okp = trm & OBS[:, p]
        clim[:, p] = H @ np.linalg.lstsq(H[okp], Y[okp, p], rcond=None)[0]
    anom = Y - clim
    sos = signal.butter(int(pcfg["order"]), 1.0 / hp, btype="lowpass", fs=1.0, output="sos")
    background = signal.sosfiltfilt(sos, anom, axis=0)
    field = clim + anom - background

    # Crop to the analysis period
    sl = slice(a, end)
    out = {"y": field[sl], "clim": clim[sl], "background": background[sl], "raw": Y[sl], "observed": OBS[sl],
           "sigma": SIG[sl], "dates": dates0[sl], "stations": stations, "lat": lat, "lon": lon, "S": S,
           "P": S * 3, "comp": np.tile(np.arange(3), S), "station_of": np.repeat(np.arange(S), 3), "dt": 1.0}
    T = end - a
    split = np.full(T, 2, int)
    split[: i_tr - a] = 0
    split[i_tr - a: i_va - a] = 1
    out["split"] = split
    tr = split == 0

    def v(x):
        return float((x[tr] - x[tr].mean(0)).var(0).sum())

    total = v(Y[sl])
    out["info"] = {
        "file": gpath.name, "tag": dcfg["tag"],
        "stations_in_grid": len(S_all), "stations_kept": S, "excluded": why,
        "analysis_period": [str(dates0[a]), str(dates0[end - 1])], "n_days": T,
        "split_dates": {nm: [str(out["dates"][split == k][0]), str(out["dates"][split == k][-1])]
                        for k, nm in enumerate(SPLIT_NAMES)},
        "samples_per_split": {nm: int((split == k).sum()) for k, nm in enumerate(SPLIT_NAMES)},
        "steps_per_station_median": float(np.median(n_steps)), "steps_total": int(np.sum(n_steps)),
        "outliers_removed": n_out, "filled_fraction": float(1.0 - OBS[sl].mean()),
        "filled_fraction_test": float(1.0 - OBS[sl][split == 2].mean()),
        "highpass_days": float(hp),
        "variance_fraction_train": {"climatology": v(clim[sl]) / total, "background_removed": v(background[sl]) / total,
                                    "field": v(field[sl]) / total},
        "steps_removed": steps_removed}
    return out


def describe(data):
    """Lines describing the loaded record."""
    i = data["info"]
    n = i["samples_per_split"]
    return ["data: %s; analysis period %s .. %s (%d days)" % (i["file"], *i["analysis_period"], i["n_days"]),
            "  %d of %d stations kept, %d channels" % (i["stations_kept"], i["stations_in_grid"], data["P"]),
            "  offsets removed: %d (median %.0f per station); outliers removed: %d; filled: %.2f%% of all values, "
            "%.2f%% in the test period" % (i["steps_total"], i["steps_per_station_median"], i["outliers_removed"],
                                           100 * i["filled_fraction"], 100 * i["filled_fraction_test"]),
            "  training %d, validation %d, test %d days; split dates %s" % (n["train"], n["val"], n["test"],
                                                                           i["split_dates"])]


# Sensors and windows
def choose_sensor_stations(data, n, seed):
    st = np.sort(np.random.RandomState(seed).choice(data["S"], int(n), replace=False))
    ch = np.concatenate([[3 * s, 3 * s + 1, 3 * s + 2] for s in st])
    return st, ch


def target_ids(data, split_code, lags, first=None, last=None):
    t = np.arange(data["y"].shape[0])
    m = (data["split"] == split_code) & (t >= lags - 1)
    if first is not None:
        m &= t >= first
    if last is not None:
        m &= t < last
    return t[m]


def windows(series, ch, tids, lags):
    """X (n, lags, p) from series (T, P) at channels ch, for targets tids; NaN propagates."""
    hist = np.asarray(tids)[:, None] - np.arange(lags)[::-1][None, :]
    return series[:, ch][hist]
