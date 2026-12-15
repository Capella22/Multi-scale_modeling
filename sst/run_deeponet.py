"""DeepONet on the SST data: stage 1 and stage 2 (sst_stage.py), three sensor layouts (seeds).

Stage 1 is read from the newest finished run_stage1.py run with the same settings, sensors and samples, or trained here.
"""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))    # the repository root
import repo_common as C

C.use_reference()
import sst_stage as PS
from sst_config import SHARED

CONFIG = {
    "smoke": False,                    # True: first seed, at most smoke_epochs epochs per training
    "smoke_epochs": 2,
    "sensors": 36,
    "split_year": 2007,                # stage-1 copy trained on <= 2007, stage 2 on 2008-2015
    "stage1_run": "latest",            # "latest" (newest run_stage1.py run) | None (train stage 1 here)
    "n_stages": 2,
    "crossfit_folds": 2,               # used only with n_stages > 2
    "chunk": 128,                      # consecutive samples per chunk (256 days)
    "cells_per_chunk": None,
    "arch": {"branch_hidden": [256, 256], "trunk_hidden": [256, 256], "latent_dim": 128, "trunk_pe_freqs": 16,
             "trunk_pe_max": 8.0, "dropout": 0.1},
    "train": {"epochs": 800, "patience": 50, "lr": 1e-4, "batch_size": 16},
}
def main(cfg=CONFIG):
    SHARED["sensors"]["n"] = int(cfg["sensors"])
    PS.main("deeponet", cfg, "deeponet", "DeepONet", "stage1_deeponet")


if __name__ == "__main__":
    main()
