"""Run folder and per-seed set-up shared by the SST run_*.py scripts.

A run writes outputs/sst/runs/<name>[_smoke]_<YYYYmmdd-HHMMSS>/ with config.json (runner CONFIG, SHARED and its hash), status.json and, per seed, seed_<s>/predictions.npz.
A smoke run (CONFIG "smoke") is a quick check: first seed only, at most CONFIG "smoke_epochs" epochs per training.
"""
import numpy as np

import repo_common as C
import sst_data as D
from sst_config import RESULT_ROOT, SHARED


class SeedRun:
    pass


class Experiment:
    def __init__(self, name, cfg):
        self.cfg = cfg
        self.smoke = bool(cfg.get("smoke", False))
        self.run = C.RunDir(name + ("_smoke" if self.smoke else ""), RESULT_ROOT)
        self.path = self.run.path

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return self.run.__exit__(*exc)

    def start(self):
        self.shared_hash = C.sha256_json(SHARED)
        C.write_json(self.path / "config.json", {"runner": self.cfg, "shared": SHARED,
                                                 "shared_hash": self.shared_hash})
        self.data = D.load_box(SHARED["data"])
        self.clim = D.climatology(self.data)
        seeds = list(SHARED["seeds"])
        self.seeds = seeds[:1] if self.smoke else seeds
        print("seeds: %s%s" % (self.seeds, "  (smoke run: short epochs, first seed only)" if self.smoke else ""))

    def epochs(self, n):
        return min(int(n), int(self.cfg.get("smoke_epochs", 2))) if self.smoke else int(n)

    def seed_setup(self, seed):
        print("\n# seed %d" % seed, flush=True)
        C.set_seed(seed)
        s = SeedRun()
        s.seed = seed
        s.folder = self.path / ("seed_%d" % seed)
        s.folder.mkdir()
        s.locs, s.idx = D.choose_sensors(self.data, SHARED["sensors"]["n"], seed)
        s.held = np.setdiff1d(np.arange(self.data["H"] * self.data["W"]), s.idx)
        s.win = D.windows(self.data, s.idx, SHARED["lags"])
        s.rows = {nm: D.split_rows(s.win, nm) for nm in D.SPLIT_NAMES}
        s.tid = {nm: s.win["tid"][r] for nm, r in s.rows.items()}
        return s

    def datasets(self, s):
        s.ds, _ = D.datasets(s.win, s.idx)
        return s.ds

    def record(self, s, rows_test, rows_val):
        """Save the rows of one seed; rows_*: OrderedDict name -> (N, H*W) deg C."""
        save = {"stage_names": np.array(list(rows_test)), "sensor_idx": s.idx, "sensor_locs": s.locs,
                "test_tid": s.tid["test"], "val_tid": s.tid["val"],
                "test_dates": self.data["dates"][s.tid["test"]].astype(str)}
        for k, nm in enumerate(rows_test):
            save["test_%d" % k] = rows_test[nm].astype(np.float32)
            save["val_%d" % k] = rows_val[nm].astype(np.float32)
        np.savez_compressed(s.folder / "predictions.npz", **save)
