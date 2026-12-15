"""The Senseiver on the SST data: stage 1 and stage 2 (sst_stage.py), three sensor layouts (seeds).

Stage 1 is trained here.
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
    "stage1_run": None,                # None: train stage 1 here
    "n_stages": 2,
    "crossfit_folds": 2,               # used only with n_stages > 2
    "chunk": 128,                      # consecutive samples per chunk (256 days)
    "cells_per_chunk": 600,            # cells decoded per training chunk
    "arch": {"space_bands": 32, "enc_preproc_ch": 64, "num_latents": 64, "latent_ch": 64, "num_layers": 3,
             "num_cross_attention_heads": 4, "enc_num_self_attention_heads": 4,
             "num_self_attention_layers_per_block": 6, "attention_dropout": 0.0, "dec_preproc_ch": 64,
             "dec_num_cross_attention_heads": 4},
    "train": {"epochs": 800, "patience": 50, "lr": 1e-4, "batch_size": 16},
}
def main(cfg=CONFIG):
    SHARED["sensors"]["n"] = int(cfg["sensors"])
    PS.main("senseiver", cfg, "senseiver", "Senseiver", "stage1_senseiver")


if __name__ == "__main__":
    main()
