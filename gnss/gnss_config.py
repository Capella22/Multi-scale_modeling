"""Settings shared by every GNSS run, and the GNSS paths.

Data: the gridded daily positions and the manifest (step dates) written by download/gnss_download.py.
"""
import repo_common as C

DATA_ROOT = C.DATA / "gnss"
OUT_ROOT = C.OUTPUTS / "gnss"
RESULT_ROOT = OUT_ROOT / "runs"

SHARED = {
    "data": {
        "tag": "cascadia_2006_2025",
        "grid": "grid_2008-01-01_2025-12-31_cov0.90.npz",
        "analysis_start": "2010-01-01",    # 2008-2009: filter pre-roll only
        "min_coverage": 0.90,              # within the analysis period
        "max_gap_days": 30,                # longest gap within the analysis period (filled linearly)
        "train_end": "2018-01-01",         # training 2010-2017
        "val_end": "2020-01-01",           # validation 2018-2019; test 2020 onwards
    },
    "preprocess": {
        "remove_steps": True,              # offsets at the NGL step dates, by a trajectory model fitted per channel
        "outlier_mad": 5.0,                # outliers: residual beyond outlier_mad x 1.4826 MAD of its running median
        "outlier_window_days": 15,
        "n_harmonics": 2,                  # annual harmonics of the training climatology
        "highpass_days": None,             # slow background removed (Butterworth low-pass); None: 1 / f_lo
        "order": 4,
        "trim_days": 120,                  # last days dropped (filter edge)
    },
    "sensors": {"n_stations": 16},                          # random whole stations (3 channels each); seed = run seed
    "lags": 50,                                             # days of sensor history
    "seeds": [42, 43, 44],
    "eval": {
        # Bands: <lo (not scored), seasonal, 30-100 d, 10-30 d, 2-10 d (scored, not in BB-CE).
        "band_periods_days": [100.0, 30.0, 10.0],
        "band_names": ["<lo", "seasonal", "30-100 d", "10-30 d", "2-10 d"],
        "bbce_bands": ["seasonal", "30-100 d", "10-30 d"],
        "n_cycles": 5,                     # f_lo = n_cycles / test record length
        "noise_floor": 1e-3,               # f_hi from the training record (msmetrics.resolved_range)
        "transition_octaves": 0.25,
        "trim_frac": 0.05,
    },
}
