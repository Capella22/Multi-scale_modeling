"""Settings shared by every SST run, and the SST paths.

Each run saves SHARED and its hash in config.json; stage-1 predictions are reused only from a run with the same hash.
"""
import repo_common as C

DATA_ROOT = C.DATA / "sst"
OUT_ROOT = C.OUTPUTS / "sst"
RESULT_ROOT = OUT_ROOT / "runs"

SHARED = {
    "data": {
        "region": "eqpac_140w",            # data/sst/eqpac_140w/oisst_eqpac_140w_*.npz
        "lat_range": [-5.0, 10.0],         # 60 x 40 cells at 0.25 deg
        "lon_range": [-145.0, -135.0],
        "period": ["1999-01-01", "2025-12-31"],
        "max_gap_days": 12,                # longest gap allowed for linear filling
        "step_days": 2,                    # two-day means
        "train_end": "2016-01-01",         # training 1999-2015
        "val_end": "2019-01-01",           # validation 2016-2018
    },                                     # test 2019-2025
    "sensors": {
        "n": 36,                           # random cells; seed = run seed
    },
    "lags": 25,                            # 50 days of sensor history
    "seeds": [42, 43, 44],
    "eval": {
        # Band edges (periods in days); bands: interannual (below f_lo, not scored), seasonal, intraseasonal, TIW, synoptic.
        "band_periods_days": [100.0, 60.0, 15.0],
        "band_names": ["interannual", "seasonal", "intraseasonal", "TIW", "synoptic"],
        "tiw_band": "TIW",
        "n_cycles": 5,                     # f_lo = n_cycles / test record length
        "noise_floor": 1e-3,               # f_hi from the training record (msmetrics.resolved_range)
        "transition_octaves": 0.25,
        "trim_frac": 0.05,                 # samples discarded at both ends (filter edges)
        "ssim_win": 7,
    },
    "plots": {
        "points": [[-2.375, -140.125], [0.125, -140.125], [2.625, -140.125], [6.375, -140.125]],
        "zoom": ["2020-06-01", "2021-01-31"],
    },
}
