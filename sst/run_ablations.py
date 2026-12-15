"""The design variants (SHRED on the SST data, three sensor layouts).

    python run_ablations.py capacity_loss   SHRED with 2x parameters; SHRED with the band-balanced loss
    python run_ablations.py slow_state      stage 2 with the stage-1 prediction at the sensors in g's input
    python run_ablations.py fast_part       stage 2 with g on the part of the residual faster than 100 days
    python run_ablations.py more_stages     stages 2-4
    python run_ablations.py 8_sensors       stages 1-2 with 8 sensors

Stage 1 is read from the newest finished run_stage1.py run (shred, or shred_8_sensors), or trained here.
"""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))    # the repository root
import repo_common as C

C.use_reference()
import sst_ablation as PA
import sst_stage as PS
from sst_config import SHARED

COMMON = {
    "smoke": False,                    # True: first seed, at most smoke_epochs epochs per training
    "smoke_epochs": 2,
    "sensors": 36,
    "split_year": 2007,                # as run_shred.py
    "stage1_run": "latest",            # "latest" (newest run_stage1.py run) | None (train stage 1 here)
    "chunk": 128,                      # consecutive samples per chunk (256 days)
    "cells_per_chunk": None,
    "arch": {"hidden_size": 32, "decoder_layers": [256, 256], "num_lstm_layers": 2, "dropout": 0.1},
    "train": {"epochs": 800, "patience": 30, "lr": 1e-4, "batch_size": 16},
}
CONFIGS = {
    "capacity_loss": dict(COMMON, arch_capacity={"hidden_size": 32, "decoder_layers": [480, 480],
                                                 "num_lstm_layers": 2, "dropout": 0.1}),
    "slow_state": dict(COMMON, input="state"),
    "fast_part": dict(COMMON, input="fast", cutoff_days=100.0),
    "more_stages": dict(COMMON, n_stages=4, crossfit_folds=2),
    "8_sensors": dict(COMMON, sensors=8, n_stages=2, crossfit_folds=2),
}
RUN_SEED = {"capacity_loss": PA.run_capacity_loss, "slow_state": PA.run_input_variant,
            "fast_part": PA.run_input_variant, "more_stages": PS.run_seed, "8_sensors": PS.run_seed}


def main(name, cfg=None):
    cfg = cfg or CONFIGS[name]
    SHARED["sensors"]["n"] = int(cfg["sensors"])
    prefix = "stage1_shred_8_sensors" if name == "8_sensors" else "stage1_shred"
    PS.main("ablation_" + name, cfg, "shred", "SHRED", prefix, run_seed=RUN_SEED[name])


if __name__ == "__main__":
    main(sys.argv[1])
