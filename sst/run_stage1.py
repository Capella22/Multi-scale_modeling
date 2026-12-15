"""Stage 1 of the SST experiment (the published model and training); its predictions are read by the other runners.

    python run_stage1.py shred             SHRED, 36 sensors (for run_shred.py and run_ablations.py)
    python run_stage1.py deeponet          DeepONet, 36 sensors (for run_deeponet.py)
    python run_stage1.py shred_8_sensors   SHRED, 8 sensors (for run_ablations.py 8_sensors)

The Senseiver's stage 1 is trained within run_senseiver.py.
"""
import sys
from pathlib import Path

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))    # the repository root
import repo_common as C

C.use_reference()
import sst_run as R
import sst_stage as PS
from sst_config import SHARED

SHRED_ARCH = {"hidden_size": 32, "decoder_layers": [256, 256], "num_lstm_layers": 2, "dropout": 0.1}
DEEPONET_ARCH = {"branch_hidden": [256, 256], "trunk_hidden": [256, 256], "latent_dim": 128, "trunk_pe_freqs": 16,
                 "trunk_pe_max": 8.0, "dropout": 0.1}
COMMON = {"smoke": False, "smoke_epochs": 2}
CONFIGS = {
    "shred": dict(COMMON, kind="shred", label="SHRED", sensors=36, arch=SHRED_ARCH,
                  train={"epochs": 800, "patience": 30, "lr": 1e-4, "batch_size": 16}),
    "deeponet": dict(COMMON, kind="deeponet", label="DeepONet", sensors=36, arch=DEEPONET_ARCH,
                     train={"epochs": 800, "patience": 50, "lr": 1e-4, "batch_size": 16}),
    "shred_8_sensors": dict(COMMON, kind="shred", label="SHRED", sensors=8, arch=SHRED_ARCH,
                            train={"epochs": 800, "patience": 30, "lr": 1e-4, "batch_size": 16}),
}


def run_seed(ex, cfg, s, device):
    bb = PS.HistoryBackbone(cfg["kind"], cfg["train"], ex.data, s.idx, device)
    ds = ex.datasets(s)
    norm = (ds["train"].scaler_sensor, ds["train"].scaler_state)
    m = bb.build(cfg["arch"])
    m, _ = bb.train_published(m, ds["train"], ds["val"], ex.epochs(cfg["train"]["epochs"]))
    pred = {k: {cfg["label"]: bb.to_celsius(PS.predict_std(bb, m, bb.tensors(ds[k])[0], batch=256), norm)}
            for k in ("val", "test")}
    ex.record(s, pred["test"], pred["val"])


def main(name, cfg=None):
    from shred import get_device
    cfg = cfg or CONFIGS[name]
    SHARED["sensors"]["n"] = int(cfg["sensors"])
    with R.Experiment("stage1_" + name, cfg) as ex:
        ex.start()
        device = get_device()
        for seed in ex.seeds:
            run_seed(ex, cfg, ex.seed_setup(seed), device)


if __name__ == "__main__":
    main(sys.argv[1])
