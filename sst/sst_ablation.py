"""The design variants of run_ablations.py.

run_capacity_loss: SHRED with about twice the parameters (published training), and SHRED with the band-balanced loss (chunk trainer).
run_input_variant: stage 2 with g's input extended by the stage-1 prediction at the sensors ("state"), or with g trained on the part of the residual faster than CONFIG "cutoff_days" ("fast").
The variants with more stages and with 8 sensors use sst_stage.run_seed.
"""
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn

import repo_common as C

C.use_reference()
import msmetrics as M
import sst_stage as PS
from sst_config import SHARED


def stage2_data(ex, s, bb, r_block, P_block, P1, extra_state=False):
    """Residual windows (sst_stage.residual_windows) of the block, validation and test samples."""
    data, win, rows, idx = ex.data, s.win, s.rows, s.idx
    make_b = PS.residual_windows(data, win, rows, idx, [(r_block, P_block)], SHARED["lags"])
    make_e = PS.residual_windows(data, win, rows, idx, [(rows["val"], P1["val"]), (rows["test"], P1["test"])],
                                 SHARED["lags"])
    Xb, Yb, okb = make_b(r_block)
    Xv, Yv, okv = make_e(rows["val"])
    Xt, Yt, _ = make_e(rows["test"])
    if extra_state:
        # Stage 1's prediction at the sensors = observed sensor value - residual there.
        Xb = np.concatenate([Xb, win["X"][r_block] - Xb], axis=2)
        Xv = np.concatenate([Xv, win["X"][rows["val"]] - Xv], axis=2)
        Xt = np.concatenate([Xt, win["X"][rows["test"]] - Xt], axis=2)
    ds2, norm2 = bb.dataset(Xb[okb], Yb[okb])
    X2, Y2 = bb.tensors(ds2)
    X2ves, Y2ves = bb.tensors(bb.dataset(Xv[okv], Yv[okv], norm2)[0])
    X2v = bb.tensors(bb.dataset(Xv, Yv, norm2)[0])[0]
    X2t = bb.tensors(bb.dataset(Xt, Yt, norm2)[0])[0]
    return {"X": X2, "Y": Y2, "Xves": X2ves, "Yves": Y2ves, "Xv": X2v, "Xt": X2t, "norm": norm2,
            "n_in": Xb.shape[2]}


# Capacity and loss
def run_capacity_loss(ex, cfg, s, kind, label, stage1_prefix, device):
    t = cfg["train"]
    E = ex.epochs
    bb = PS.HistoryBackbone(kind, t, ex.data, s.idx, device)
    P1 = PS.stage1(ex, cfg, s, bb, label, stage1_prefix)
    ds = ex.datasets(s)
    full = {k: ds[k] for k in ("train", "val", "test")}
    norm_full = (ds["train"].scaler_sensor, ds["train"].scaler_state)
    tens = {k: bb.tensors(full[k]) for k in full}
    out_val, out_test = OrderedDict(), OrderedDict()
    out_val[label], out_test[label] = P1["val"], P1["test"]
    filt = PS.loss_bank()

    # The reported runs trained, at this point of the random-number stream, a stage-1 copy and two networks on its residual ("auxiliary") whose results are not reported.
    # They are still trained and discarded, so that the two variants below are reproduced exactly.
    r_block, P_block = PS.stage1_copy(ex, cfg, s, bb)
    d = stage2_data(ex, s, bb, r_block, P_block, P1)
    band2 = PS.BandLoss(filt, cfg["chunk"], d["Y"].numpy(), device)
    for loss in (PS.mse_loss, band2):
        m2 = bb.build(cfg["arch"])
        PS.train_chunks(bb, m2, d["X"], d["Y"], d["Xves"], d["Yves"], loss, cfg["chunk"], E(t["epochs"]),
                        t["patience"], cfg.get("cells_per_chunk"), "auxiliary")
        del m2

    nm = "%s, 2x parameters" % label
    mcap = bb.build(cfg["arch_capacity"])
    mcap, _ = bb.train_published(mcap, full["train"], full["val"], E(t["epochs"]))
    out_val[nm] = bb.to_celsius(PS.predict_std(bb, mcap, tens["val"][0]), norm_full)
    out_test[nm] = bb.to_celsius(PS.predict_std(bb, mcap, tens["test"][0]), norm_full)
    del mcap

    nm = "%s, band-balanced loss" % label
    band1 = PS.BandLoss(filt, cfg["chunk"], tens["train"][1].numpy(), device)
    msb = bb.build(cfg["arch"])
    msb, _ = PS.train_chunks(bb, msb, tens["train"][0], tens["train"][1], tens["val"][0], tens["val"][1], band1,
                             cfg["chunk"], E(t["epochs"]), t["patience"], cfg.get("cells_per_chunk"), nm)
    out_val[nm] = bb.to_celsius(PS.predict_std(bb, msb, tens["val"][0]), norm_full)
    out_test[nm] = bb.to_celsius(PS.predict_std(bb, msb, tens["test"][0]), norm_full)
    ex.record(s, out_test, out_val)


# Input of g
class Cutoff:
    """Slow / fast split of a contiguous record (rows in time order) at one cutoff period."""

    def __init__(self, cutoff_days, dt, width_oct):
        self.filt = M.BandFilter([1.0 / cutoff_days], dt, width_oct=width_oct, names=["slow", "fast"])

    def fast(self, y):
        return self.filt.split(y)[1]


class Stage2Variant(nn.Module):
    """Stage 2 with another input to g: A e(t) + c + g(core_input(x)), with e(t) the first n_sensors channels of the last step of x.
    g is SHRED with its decoder's last layer starting at zero.
    """

    def __init__(self, core, n_sensors, n_cells, variant):
        super().__init__()
        self.core, self.n, self.variant = core, n_sensors, variant
        self.skip = nn.Linear(n_sensors, n_cells)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)

    def core_input(self, x):
        if self.variant == "fast":
            r = x[:, :, :self.n]
            return r - r.mean(dim=1, keepdim=True)
        return x

    def forward(self, x):
        y = self.skip(x[:, -1, :self.n])
        if self.core is not None:
            y = y + self.core(self.core_input(x))[0]
        return y, None


def build_core(cfg, n_in, n_cells, device):
    from shred import SHRED
    a = cfg["arch"]
    m = SHRED(n_in, SHARED["lags"], a["hidden_size"], n_cells, num_layers=a["num_lstm_layers"],
              decoder_layers=a["decoder_layers"], dropout=a["dropout"]).to(device)
    last = [mod for mod in m.decoder.modules() if isinstance(mod, nn.Linear)][-1]
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return m


def fit_stage2_variant(ex, cfg, bb, d, n_sensors, n_cells, variant):
    """Train the stage 2 of a variant as sst_stage.fit_stage2 (A and c first, then g with them fixed).
    For "fast", g's target is the part of the residual left by A e + c that is faster than the cutoff.
    """
    t = cfg["train"]
    args = (PS.mse_loss, cfg["chunk"], ex.epochs(t["epochs"]), t["patience"], cfg.get("cells_per_chunk"))
    m0 = Stage2Variant(None, n_sensors, n_cells, variant).to(bb.device)
    m0, _ = PS.train_chunks(bb, m0, d["X"], d["Y"], d["Xves"], d["Yves"], *args, "stage 2", verbose=False)
    Y2, Y2v = d["Y"], d["Yves"]
    if variant == "fast":
        cut = Cutoff(cfg["cutoff_days"], float(ex.data["dt"]), SHARED["eval"]["transition_octaves"])
        lin_b, lin_v = PS.predict_std(bb, m0, d["X"]), PS.predict_std(bb, m0, d["Xves"])
        Y2 = torch.tensor(lin_b + cut.fast(d["Y"].numpy() - lin_b), dtype=torch.float32)
        Y2v = torch.tensor(lin_v + cut.fast(d["Yves"].numpy() - lin_v), dtype=torch.float32)
    m = Stage2Variant(build_core(cfg, d["n_in"] if variant == "state" else n_sensors, n_cells, bb.device),
                      n_sensors, n_cells, variant).to(bb.device)
    m.skip.load_state_dict(m0.skip.state_dict())
    for q in m.skip.parameters():
        q.requires_grad_(False)
    m, _ = PS.train_chunks(bb, m, d["X"], Y2, d["Xves"], Y2v, *args, "stage 2")
    return m


def run_input_variant(ex, cfg, s, kind, label, stage1_prefix, device):
    P, p = ex.data["H"] * ex.data["W"], len(s.idx)
    variant = cfg["input"]
    bb = PS.HistoryBackbone(kind, cfg["train"], ex.data, s.idx, device)
    P1 = PS.stage1(ex, cfg, s, bb, label, stage1_prefix)
    r_block, P_block = PS.stage1_copy(ex, cfg, s, bb)
    d = stage2_data(ex, s, bb, r_block, P_block, P1, extra_state=(variant == "state"))
    m = fit_stage2_variant(ex, cfg, bb, d, p, P, variant)

    out_val, out_test = OrderedDict(), OrderedDict()
    out_val[label], out_test[label] = P1["val"], P1["test"]
    nm = "%s, stages 1-2" % label
    out_val[nm] = P1["val"] + bb.to_celsius(PS.predict_std(bb, m, d["Xv"]), d["norm"])
    out_test[nm] = P1["test"] + bb.to_celsius(PS.predict_std(bb, m, d["Xt"]), d["norm"])
    ex.record(s, out_test, out_val)
