"""The Senseiver on the GNSS data: stage 1 and stage 2 (gnss_stage.py), three sensor layouts (seeds)."""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))    # the repository root
import gnss_stage as S

CONFIG = {
    "smoke": False,                    # True: first seed, at most smoke_epochs epochs per training
    "smoke_epochs": 2,
    "sensor_stations": 16,
    "crossfit_folds": 2,                # contiguous blocks of the training period (stage-1 cross-fit)
    "buffer_days": 50,                 # days next to a left-out block not used to fit its copy
    "skip_alphas": [1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1],    # ridge penalties for A, c (relative to the mean Gram diagonal)
    "arch": {"space_bands": 32, "enc_preproc_ch": 64, "num_latents": 64, "latent_ch": 64, "num_layers": 3,
             "num_cross_attention_heads": 4, "enc_num_self_attention_heads": 4,
             "num_self_attention_layers_per_block": 2, "attention_dropout": 0.0, "dec_preproc_ch": 64,
             "dec_num_cross_attention_heads": 4, "senseiver_max_freq": 32},
    "train": {"epochs": 200, "patience": 20, "lr": 5e-4, "batch_size": 64},
}


def main(cfg=CONFIG):
    S.main("senseiver", cfg, "senseiver")


if __name__ == "__main__":
    main()
