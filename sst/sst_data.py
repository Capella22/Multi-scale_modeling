"""SST data: loading, gap filling, two-day means, splits, the training climatology, sensors, time-delay windows and datasets.

Fields are in deg C, shape (N, H, W), latitude ascending; flattened cells are row-major (index = row * W + col).
Split codes per sample: 0 train, 1 validation, 2 test, 3 dropped (a two-day block across a split boundary).
A window's target is its last sample; windows may reach back across a split boundary.
"""
import numpy as np

import repo_common as C
from sst_config import DATA_ROOT

SPLIT_NAMES = ("train", "val", "test")


def find_npz(region):
    folder = DATA_ROOT / region
    files = sorted(folder.glob("oisst_%s_*.npz" % region), key=lambda p: (len(p.name), p.name))
    if not files:
        raise FileNotFoundError("no oisst_%s_*.npz under %s" % (region, folder))
    return files[0]


def _longest_run(mask):
    best = run = 0
    for m in mask:
        run = run + 1 if m else 0
        best = max(best, run)
    return best


def load_box(dcfg):
    """Box cells over `period`; linear gap filling (refused above max_gap_days), step_days block means and the split of every block."""
    path = find_npz(dcfg["region"])
    z = np.load(path, allow_pickle=False)
    lat_all, lon_all = z["lat"].astype(float), z["lon_pm180"].astype(float)
    li = np.where((lat_all >= dcfg["lat_range"][0]) & (lat_all <= dcfg["lat_range"][1]))[0]
    lj = np.where((lon_all >= dcfg["lon_range"][0]) & (lon_all <= dcfg["lon_range"][1]))[0]
    lj = lj[np.argsort(lon_all[lj])]
    if z["land"][li][:, lj].any():
        raise ValueError("box contains land cells")
    dates_all = np.array(z["dates"], dtype="datetime64[D]")
    d0, d1 = (np.datetime64(x) for x in dcfg["period"])
    sel = (dates_all >= d0) & (dates_all <= d1)
    dates = dates_all[sel]
    sst = z["sst"][sel][:, li][:, :, lj].astype(np.float64)
    present = z["present"][sel].astype(bool)
    T, H, W = sst.shape
    flat = sst.reshape(T, -1)
    miss = ~present | ~np.isfinite(flat).all(axis=1)
    gap = _longest_run(miss)
    if gap > dcfg["max_gap_days"]:
        raise ValueError("longest gap %d days > max_gap_days %d" % (gap, dcfg["max_gap_days"]))
    if miss.any():
        good, bad = np.nonzero(~miss)[0], np.nonzero(miss)[0]
        for p in range(flat.shape[1]):
            flat[bad, p] = np.interp(bad, good, flat[good, p])
    k = int(dcfg["step_days"])
    n = T // k
    field = flat[:n * k].reshape(n, k, -1).mean(axis=1).reshape(n, H, W)
    bdates = dates[:n * k:k]
    last = bdates + np.timedelta64(k - 1, "D")
    tr_end, va_end = np.datetime64(dcfg["train_end"]), np.datetime64(dcfg["val_end"])
    split = np.where(last < tr_end, 0, np.where(last < va_end, 1, 2))
    split[(bdates < tr_end) & (last >= tr_end)] = 3
    split[(bdates < va_end) & (last >= va_end)] = 3
    info = {"file": path.name, "grid": [H, W],
            "lat": [float(lat_all[li][0]), float(lat_all[li][-1])],
            "lon": [float(lon_all[lj][0]), float(lon_all[lj][-1])],
            "period": [str(bdates[0]), str(last[-1])], "n_days": int(T), "filled_days": int(miss.sum()),
            "longest_gap_days": int(gap), "step_days": k, "n_samples": int(n),
            "samples_per_split": {nm: int((split == i).sum()) for i, nm in
                                  enumerate(SPLIT_NAMES + ("dropped",))},
            "split_dates": {nm: [str(bdates[split == i][0]), str(last[split == i][-1])]
                            for i, nm in enumerate(SPLIT_NAMES)}}
    return {"field": field, "dates": bdates, "split": split, "lat": lat_all[li], "lon": lon_all[lj],
            "H": H, "W": W, "dt": float(k), "info": info}


def climatology(data, n_harmonics=3):
    """Per-cell mean + annual harmonics fitted on the training samples (the no-sensor reference row)."""
    t = (data["dates"] - np.datetime64("1999-01-01")).astype(float) + data["dt"] / 2
    w = 2 * np.pi / 365.25
    cols = [np.ones_like(t)]
    for h in range(1, n_harmonics + 1):
        cols += [np.cos(h * w * t), np.sin(h * w * t)]
    A = np.stack(cols, axis=1)
    N, H, W = data["field"].shape
    Y = data["field"].reshape(N, -1)
    tr = data["split"] == 0
    coef, *_ = np.linalg.lstsq(A[tr], Y[tr], rcond=None)
    return (A @ coef).reshape(N, H, W)


def choose_sensors(data, n, seed):
    """Random sensor cells (seeded); returns (locs [n, 2], flat index)."""
    C.use_reference()
    from shred import select_sensors
    locs = select_sensors(data["field"][data["split"] == 0], n, seed=seed)
    idx = locs[:, 0] * data["W"] + locs[:, 1]
    return np.asarray(locs), np.asarray(idx)


def windows(data, sensor_idx, lags):
    """Time-delay windows over the whole record: X [M, lags, p], Y [M, H*W] (deg C), tid [M] (target sample), split [M].
    Targets with split 3 are dropped.
    """
    N = data["field"].shape[0]
    flat = data["field"].reshape(N, -1)
    sens = flat[:, sensor_idx]
    tid = np.arange(lags - 1, N)
    tid = tid[data["split"][tid] != 3]
    X = np.stack([sens[t - lags + 1:t + 1] for t in tid])
    return {"X": X, "Y": flat[tid], "tid": tid, "split": data["split"][tid]}


def split_rows(win, name):
    return np.nonzero(win["split"] == SPLIT_NAMES.index(name))[0]


def datasets(win, sensor_idx):
    """The reference SHREDDataset for the training, validation and test windows (scalers fitted on the training windows)."""
    C.use_reference()
    from shred import SHREDDataset
    r = {s: split_rows(win, s) for s in SPLIT_NAMES}
    ds = {"train": SHREDDataset(win["X"][r["train"]], win["Y"][r["train"]], sensor_idx, fit_scaler=True)}
    sc = dict(scaler_sensor=ds["train"].scaler_sensor, scaler_state=ds["train"].scaler_state)
    ds["val"] = SHREDDataset(win["X"][r["val"]], win["Y"][r["val"]], sensor_idx, **sc)
    ds["test"] = SHREDDataset(win["X"][r["test"]], win["Y"][r["test"]], sensor_idx, **sc)
    return ds, r


def describe(data):
    """Lines describing the loaded record."""
    i = data["info"]
    n = i["samples_per_split"]
    return ["data: %s, %d x %d cells, lat %.3f..%.3f, lon %.3f..%.3f" % (i["file"], *i["grid"], *i["lat"], *i["lon"]),
            "  %s .. %s: %d days, %d missing days filled (longest gap %d days), %d-day means: %d samples"
            % (*i["period"], i["n_days"], i["filled_days"], i["longest_gap_days"], i["step_days"], i["n_samples"]),
            "  training %d, validation %d, test %d samples; %d discarded (across a split boundary)"
            % (n["train"], n["val"], n["test"], n["dropped"]),
            "  split dates %s" % i["split_dates"]]
