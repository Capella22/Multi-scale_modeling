"""DeepONet on the GNSS data: stage 1 and stage 2 (gnss_stage.py), three sensor layouts (seeds)."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))    # the repository root
import gnss_stage as S

CONFIG = {
    "smoke": False,                    # True: first seed, at most smoke_epochs epochs per training
    "smoke_epochs": 2,
    "sensor_stations": 16,
    "crossfit_folds": 4,                # contiguous blocks of the training period (stage-1 cross-fit)
    "buffer_days": 50,                 # days next to a left-out block not used to fit its copy
    "skip_alphas": [1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1],    # ridge penalties for A, c (relative to the mean Gram diagonal)
    "arch": {"branch_hidden": [256, 256], "trunk_hidden": [256, 256], "latent_dim": 128, "trunk_pe_freqs": 16,
             "trunk_pe_max": 8.0, "dropout": 0.1},
    "train": {"epochs": 300, "patience": 30, "lr": 1e-3, "batch_size": 64},
}


def main(cfg=CONFIG):
    S.main("deeponet", cfg, "deeponet")


if __name__ == "__main__":
    main()
