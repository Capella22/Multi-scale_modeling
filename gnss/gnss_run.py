"""Run folder and per-seed set-up shared by the GNSS run_*.py scripts.

A run writes outputs/gnss/runs/<name>[_smoke]_<YYYYmmdd-HHMMSS>/ with config.json (runner CONFIG and SHARED), status.json and, per seed, seed_<s>/predictions.npz.
A smoke run (CONFIG "smoke") is a quick check: first seed only, at most CONFIG "smoke_epochs" epochs per training.
"""
import numpy as np

import repo_common as C
import gnss_data as D
from gnss_config import RESULT_ROOT, SHARED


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
        C.write_json(self.path / "config.json", {"runner": self.cfg, "shared": SHARED})
        self.data = D.load(SHARED["data"], SHARED["preprocess"], SHARED["eval"])
        seeds = list(SHARED["seeds"])
        self.seeds = seeds[:1] if self.smoke else seeds
        print("seeds: %s%s" % (self.seeds, "  (smoke run: short training, first seed only)" if self.smoke else ""))

    def epochs(self, n):
        return min(int(n), int(self.cfg.get("smoke_epochs", 2))) if self.smoke else int(n)

    def seed_setup(self, seed):
        print("\n# seed %d" % seed, flush=True)
        C.set_seed(seed)
        s = SeedRun()
        s.seed = seed
        s.folder = self.path / ("seed_%d" % seed)
        s.folder.mkdir()
        s.st, s.ch = D.choose_sensor_stations(self.data, SHARED["sensors"]["n_stations"], seed)
        s.held = np.setdiff1d(np.arange(self.data["P"]), s.ch)
        s.test_tids = D.target_ids(self.data, 2, SHARED["lags"])
        return s

    def record(self, data, s, rows_test, rows_val):
        save = {"row_names": np.array(list(rows_test)), "sensor_stations": s.st, "sensor_channels": s.ch,
                "test_tids": s.test_tids, "test_dates": data["dates"][s.test_tids],
                "stations": np.array(data["stations"]), "lat": data["lat"], "lon": data["lon"]}
        for k, nm in enumerate(rows_test):
            save["row_%d" % k] = np.asarray(rows_test[nm], np.float32)
            save["val_%d" % k] = np.asarray(rows_val[nm], np.float32)
        np.savez_compressed(s.folder / "predictions.npz", **save)
