"""The two-stage reconstruction of the SST experiment (run_stage1.py, run_shred.py, run_deeponet.py, run_senseiver.py; building blocks of sst_ablation.py).

Stage 1 is the published model X with its published training; its predictions are read from the newest finished run_stage1.py run with the same settings, sensors and samples (CONFIG "stage1_run"), or trained here.
Stage 2 is the second X, A e(t) + c + gamma g(E(t)), trained on the residual of a copy of stage 1 trained on the years up to CONFIG "split_year" (fit_stage2).
Further stages (CONFIG "n_stages" > 2) repeat stage 2 on the residual of all stages before them, cross-fitted over CONFIG "crossfit_folds" blocks.
The chunk trainer draws CONFIG "chunk" consecutive samples per optimizer step.
"""
import copy
import math
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import repo_common as C

C.use_reference()
import msmetrics as M
import sst_run as R
from sst_config import RESULT_ROOT, SHARED


# Backbones
class HistoryBackbone:
    """SHRED, DeepONet or the Senseiver on the sensor history (lags, p), with the SHREDDataset normalisation."""

    def __init__(self, kind, tcfg, data, idx, device):
        self.kind, self.t, self.idx, self.device = kind, tcfg, np.asarray(idx), device
        self.H, self.W, self.L = data["H"], data["W"], SHARED["lags"]
        self.idx_t = torch.tensor(self.idx, dtype=torch.long)

    def build(self, a):
        n_s, P = len(self.idx), self.H * self.W
        if self.kind == "shred":
            from shred import SHRED
            m = SHRED(n_s, self.L, a["hidden_size"], P, num_layers=a["num_lstm_layers"],
                      decoder_layers=a["decoder_layers"], dropout=a["dropout"])
        elif self.kind == "deeponet":
            import deeponet as DO
            m = DO.DeepONet(n_sensors=n_s, lags=self.L, H=self.H, W=self.W, branch_hidden=a["branch_hidden"],
                            trunk_hidden=a["trunk_hidden"], latent_dim=a["latent_dim"],
                            pe_num_frequencies=a["trunk_pe_freqs"], pe_max_frequency=a["trunk_pe_max"],
                            dropout=a["dropout"])
        else:
            import senseiver as SV
            m = SV.SenseiverModel(
                n_sensors=n_s, H=self.H, W=self.W, lags=self.L, space_bands=a["space_bands"],
                enc_preproc_ch=a["enc_preproc_ch"], num_latents=a["num_latents"], enc_num_latent_ch=a["latent_ch"],
                num_layers=a["num_layers"], num_cross_attention_heads=a["num_cross_attention_heads"],
                enc_num_self_attention_heads=a["enc_num_self_attention_heads"],
                num_self_attention_layers_per_block=a["num_self_attention_layers_per_block"],
                dropout=a["attention_dropout"], dec_preproc_ch=a["dec_preproc_ch"], dec_num_latent_ch=a["latent_ch"],
                dec_num_cross_attention_heads=a["dec_num_cross_attention_heads"])
            m.set_sensor_indices(self.idx)
        return m.to(self.device)

    def dataset(self, X, Y, norm=None):
        from shred import SHREDDataset
        if norm is None:
            ds = SHREDDataset(X, Y, self.idx, fit_scaler=True)
        else:
            ds = SHREDDataset(X, Y, self.idx, scaler_sensor=norm[0], scaler_state=norm[1])
        return ds, (ds.scaler_sensor, ds.scaler_state)

    def tensors(self, ds):
        return (torch.tensor(ds.sensors_scaled, dtype=torch.float32),
                torch.tensor(ds.states_scaled, dtype=torch.float32))

    def to_celsius(self, std, norm):
        return norm[1].inverse_transform(std)

    def train_published(self, model, ds_tr, ds_va, epochs):
        t = self.t
        tl = DataLoader(ds_tr, batch_size=t["batch_size"], shuffle=True)
        vl = DataLoader(ds_va, batch_size=t["batch_size"])
        if self.kind == "shred":
            from shred import train_shred
            model = train_shred(model, tl, vl, epochs=epochs, lr=t["lr"], patience=t["patience"])
        elif self.kind == "deeponet":
            import deeponet as DO
            model = DO.train_deeponet_sim(model, tl, vl, self.device, epochs=epochs, lr=t["lr"], patience=t["patience"])
        else:
            import senseiver as SV
            model = SV.train_senseiver_sim(model, self.idx, tl, vl, self.device, epochs=epochs, lr=t["lr"],
                                           patience=t["patience"])
        return model.to(self.device), None

    def forward(self, model, x, cells=None):
        if self.kind == "senseiver":
            it = self.idx_t.to(x.device)
            if cells is None:
                return model(x, it)[0]
            z = model.encode_to_latent_matrix(x, it)
            coords = model.pos_encodings[cells].unsqueeze(0).expand(x.shape[0], -1, -1)
            return model.decoder(z, coords).squeeze(-1)
        out = model(x)[0]
        return out if cells is None else out[:, cells]


def predict_std(bb, model, X, batch=64):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(bb.forward(model, X[i:i + batch].to(bb.device)).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


# Losses and the chunk trainer
def loss_bank():
    """Bands a chunk resolves: the evaluation bank's edges (> 100 d | 60-100 d | 15-60 d | < 15 d)."""
    ecfg = SHARED["eval"]
    edges = [1.0 / p for p in ecfg["band_periods_days"]]
    names = ["> %g d" % ecfg["band_periods_days"][0]] + ecfg["band_names"][2:]
    return M.BandFilter(edges, float(SHARED["data"]["step_days"]), width_oct=ecfg["transition_octaves"], names=names)


class BandLoss:
    def __init__(self, filt, chunk, Ytrain_std, device):
        self.filt, self.chunk = filt, chunk
        self.pad = chunk // 4
        self.trim = chunk // 8
        f = np.fft.rfftfreq(chunk + 2 * self.pad, filt.dt)
        self.W = torch.tensor(filt.weights(f), dtype=torch.float32, device=device)
        yb = M.trim(filt.split(np.asarray(Ytrain_std, np.float64)))
        self.var = torch.tensor((yb - yb.mean(1, keepdims=True)).var(1).mean(1), dtype=torch.float32, device=device)

    def split(self, x):
        p, n = self.pad, x.shape[0]
        xp = torch.cat([x[1:p + 1].flip(0), x, x[-p - 1:-1].flip(0)], 0)
        X = torch.fft.rfft(xp, dim=0)
        xb = torch.fft.irfft(X.unsqueeze(0) * self.W.unsqueeze(-1), n=xp.shape[0], dim=1)[:, p:p + n]
        return xb[:, self.trim:n - self.trim]

    def __call__(self, pred, y):
        mse_b = ((self.split(pred) - self.split(y)) ** 2).mean(dim=(1, 2))
        return (mse_b / self.var).mean()


def mse_loss(pred, y):
    return ((pred - y) ** 2).mean()


def train_chunks(bb, model, Xtr, Ytr, Xva, Yva, loss_fn, chunk, epochs, patience, cells_per_chunk=None, label="",
                 verbose=True):
    t = bb.t
    dev = bb.device
    N, Nv, P = len(Xtr), len(Xva), Ytr.shape[1]
    if N < chunk or Nv < chunk:
        raise ValueError("chunk %d longer than the training (%d) or validation (%d) record" % (chunk, N, Nv))
    lr = t["lr"] * math.sqrt(chunk / float(t["batch_size"]))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=t.get("weight_decay", 1e-5))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    steps = max(1, N // chunk)
    starts_va = list(range(0, Nv - chunk + 1, chunk))
    if starts_va[-1] + chunk < Nv:
        starts_va.append(Nv - chunk)
    log = print if verbose else (lambda *a: None)
    log("  chunk trainer %s: %d training samples (%d chunk draws per epoch), %d validation chunks, lr %.2e, "
        "epochs <= %d, patience %d%s" % (label, N, steps, len(starts_va), lr, epochs, patience,
                                         ", %d cells per chunk" % cells_per_chunk if cells_per_chunk else ""))
    best, best_state, wait = float("inf"), None, 0
    hist = {"train_loss": [], "val_loss": []}
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for _ in range(steps):
            st = int(torch.randint(0, N - chunk + 1, (1,)).item())
            x, y = Xtr[st:st + chunk].to(dev), Ytr[st:st + chunk].to(dev)
            cells = torch.randperm(P)[:cells_per_chunk].to(dev) if cells_per_chunk else None
            pred = bb.forward(model, x, cells)
            loss = loss_fn(pred, y if cells is None else y[:, cells])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([loss_fn(bb.forward(model, Xva[s:s + chunk].to(dev)), Yva[s:s + chunk].to(dev)).item()
                                for s in starts_va]))
        hist["train_loss"].append(tot / steps)
        hist["val_loss"].append(vl)
        if vl < best:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        if (ep + 1) % 50 == 0 or ep == 0:
            log("    epoch %d/%d  train %.5f  val %.5f  (best %.5f)" % (ep + 1, epochs, tot / steps, vl, best))
        if wait >= patience:
            log("    early stopping at epoch %d (best val %.5f)" % (ep + 1, best))
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, hist


# Stage 1: read saved predictions, or train
def find_run(spec, prefix, seed):
    """Newest finished non-smoke run of `prefix` with this seed if spec is "latest"; None if spec is None."""
    if spec is None:
        return None
    cands = [f for f in C.finished_runs(RESULT_ROOT, prefix) if (f / ("seed_%d" % seed) / "predictions.npz").exists()]
    return cands[-1] if cands else None


def reuse_stage1(run, stage, s, shared_hash):
    cj = C.read_json(run / "config.json")
    if cj.get("shared_hash") != shared_hash:
        return None, "shared settings differ"
    z = np.load(run / ("seed_%d" % s.seed) / "predictions.npz")
    names = [str(x) for x in z["stage_names"]]
    if stage not in names:
        return None, "stage %r not in %s" % (stage, names)
    if not (np.array_equal(z["sensor_idx"], s.idx) and np.array_equal(z["val_tid"], s.tid["val"])
            and np.array_equal(z["test_tid"], s.tid["test"])):
        return None, "sensors or samples differ"
    k = names.index(stage)
    return {"val": z["val_%d" % k].astype(np.float64), "test": z["test_%d" % k].astype(np.float64)}, "ok"


def stage1(ex, cfg, s, bb, label, stage1_prefix):
    """Stage-1 predictions (deg C) on the validation and test samples."""
    run = find_run(cfg["stage1_run"], stage1_prefix, s.seed)
    if run is not None:
        P1, why = reuse_stage1(run, label, s, ex.shared_hash)
        print("stage 1 from %s: %s" % (run.name, why))
        if P1 is not None:
            return P1
    print("stage 1: trained here")
    ds = ex.datasets(s)
    norm = (ds["train"].scaler_sensor, ds["train"].scaler_state)
    m1 = bb.build(cfg["arch"])
    m1, _ = bb.train_published(m1, ds["train"], ds["val"], ex.epochs(cfg["train"]["epochs"]))
    P1 = {k: bb.to_celsius(predict_std(bb, m1, bb.tensors(ds[k])[0]), norm) for k in ("val", "test")}
    return P1


# Stage-2 training data
def block_rows(data, win, rows, split_year):
    """Training rows of the stage-1 copy (target date <= split_year) and of the stage-2 block (later)."""
    end = np.datetime64("%d-01-01" % (split_year + 1))
    d = data["dates"][win["tid"][rows["train"]]]
    return rows["train"][d < end], rows["train"][d >= end]


def residual_windows(data, win, rows, idx, pred_rows, lags):
    """Residual history at the sensors X (n, lags, p), residual field Y (n, P) and `ok` (history entirely from real residuals), per set.
    pred_rows: dict row-array -> stage-1 prediction (n, P) deg C for those rows.
    One isolated missing residual is interpolated; other missing history is set to 0 and the window marked not ok.
    """
    N = data["field"].shape[0]
    flat = data["field"].reshape(N, -1)
    pred_all = np.full_like(flat, np.nan)
    for r, p in pred_rows:
        pred_all[win["tid"][r]] = p
    res = flat - pred_all
    rs = res[:, idx]
    miss = np.isnan(rs[:, 0])
    rs_f = rs.copy()
    iso = np.nonzero(miss[1:-1] & ~miss[:-2] & ~miss[2:])[0] + 1
    rs_f[iso] = 0.5 * (rs[iso - 1] + rs[iso + 1])
    zero = np.isnan(rs_f[:, 0])
    rs_f[zero] = 0.0

    def make(r):
        t = win["tid"][r]
        X = np.stack([rs_f[i - lags + 1:i + 1] for i in t])
        ok = np.array([not zero[i - lags + 1:i + 1].any() for i in t])
        return X, res[t], ok

    return make


def stage1_copy(ex, cfg, s, bb):
    """The stage-1 copy trained on the years <= split_year; returns the block rows and its predictions there (deg C)."""
    win, rows = s.win, s.rows
    r_copy, r_block = block_rows(ex.data, win, rows, cfg["split_year"])
    ds_c, norm_c = bb.dataset(win["X"][r_copy], win["Y"][r_copy])
    ds_cv, _ = bb.dataset(win["X"][rows["val"]], win["Y"][rows["val"]], norm_c)
    ds_cb, _ = bb.dataset(win["X"][r_block], win["Y"][r_block], norm_c)
    mc = bb.build(cfg["arch"])
    mc, _ = bb.train_published(mc, ds_c, ds_cv, ex.epochs(cfg["train"]["epochs"]))
    P_block = bb.to_celsius(predict_std(bb, mc, bb.tensors(ds_cb)[0]), norm_c)
    return r_block, P_block


# Stage 2
class Stage2(nn.Module):
    """Stage 2, A e(t) + c + gamma g(E(t)) with g = core.
    gated: gamma is a parameter learned from 0 (DeepONet, Senseiver, evaluated through Stage2Backbone); otherwise gamma = 1 (SHRED).
    """

    def __init__(self, core, n_sensors, n_cells, gated):
        super().__init__()
        self.core = core
        self.skip = nn.Linear(n_sensors, n_cells)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)
        if gated:
            self.gate = nn.Parameter(torch.full((1,), 0.0))

    def forward(self, x):
        y = self.skip(x[:, -1, :])
        if self.core is not None:
            y = y + self.core(x)[0]
        return y, None


class Stage2Backbone:
    """The backbone interface (t, device, forward) of a gated Stage2."""

    def __init__(self, bb):
        self.bb, self.t, self.device = bb, bb.t, bb.device

    def forward(self, model, x, cells=None):
        y = model.skip(x[:, -1, :])
        if cells is not None:
            y = y[:, cells]
        if model.core is not None:
            y = y + model.gate * self.bb.forward(model.core, x, cells)
        return y


def stage2_backbone(bb):
    return bb if bb.kind == "shred" else Stage2Backbone(bb)


def fit_stage2(bb, cfg, Xtr, Ytr, Xva, Yva, n_sensors, n_cells, epochs, label):
    """Train stage 2 on standardised (residual history, residual field) pairs and return it.
    A and c are fitted first and g (with gamma) then with A and c fixed.
    """
    gated = bb.kind != "shred"
    tb = stage2_backbone(bb)
    args = (Xtr, Ytr, Xva, Yva, mse_loss, cfg["chunk"], epochs, cfg["train"]["patience"], cfg.get("cells_per_chunk"))
    m0 = Stage2(None, n_sensors, n_cells, gated).to(bb.device)
    m0, _ = train_chunks(tb, m0, *args, label, verbose=False)
    m = Stage2(bb.build(cfg["arch"]), n_sensors, n_cells, gated).to(bb.device)
    m.skip.load_state_dict(m0.skip.state_dict())
    for p in m.skip.parameters():
        p.requires_grad_(False)
    if not gated:
        last = [mod for mod in m.core.decoder.modules() if isinstance(mod, nn.Linear)][-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
    m, _ = train_chunks(tb, m, *args, label)
    return m


def run_seed(ex, cfg, s, kind, label, stage1_prefix, device):
    data, win, rows, idx = ex.data, s.win, s.rows, s.idx
    P = data["H"] * data["W"]
    bb = HistoryBackbone(kind, cfg["train"], data, idx, device)
    tb = stage2_backbone(bb)
    t = cfg["train"]
    n_stages, K = int(cfg["n_stages"]), int(cfg["crossfit_folds"])

    P1 = stage1(ex, cfg, s, bb, label, stage1_prefix)
    r_block, P_block = stage1_copy(ex, cfg, s, bb)

    cum = {"block": P_block.copy(), "val": P1["val"].copy(), "test": P1["test"].copy()}
    out_val, out_test = OrderedDict(), OrderedDict()
    out_val[label], out_test[label] = cum["val"].copy(), cum["test"].copy()
    for k in range(2, n_stages + 1):
        make_b = residual_windows(data, win, rows, idx, [(r_block, cum["block"])], SHARED["lags"])
        make_e = residual_windows(data, win, rows, idx, [(rows["val"], cum["val"]), (rows["test"], cum["test"])],
                                  SHARED["lags"])
        Xb, Yb, okb = make_b(r_block)
        Xv, Yv, okv = make_e(rows["val"])
        Xt, Yt, _ = make_e(rows["test"])
        ds2, norm2 = bb.dataset(Xb[okb], Yb[okb])
        X2, Y2 = bb.tensors(ds2)
        X2ves, Y2ves = bb.tensors(bb.dataset(Xv[okv], Yv[okv], norm2)[0])
        X2v = bb.tensors(bb.dataset(Xv, Yv, norm2)[0])[0]
        X2t = bb.tensors(bb.dataset(Xt, Yt, norm2)[0])[0]
        X2b = bb.tensors(bb.dataset(Xb, Yb, norm2)[0])[0]
        m = fit_stage2(bb, cfg, X2, Y2, X2ves, Y2ves, len(idx), P, ex.epochs(t["epochs"]), "stage %d" % k)
        cum["val"] = cum["val"] + bb.to_celsius(predict_std(tb, m, X2v), norm2)
        cum["test"] = cum["test"] + bb.to_celsius(predict_std(tb, m, X2t), norm2)
        del m
        if k < n_stages:
            # Out-of-sample block predictions of stage k, for stage k+1's training data.
            pos = np.arange(len(r_block))
            Pb = np.zeros_like(cum["block"])
            for f, fold in enumerate(np.array_split(pos, K)):
                tr = okb & ~np.isin(pos, fold)
                Xf, Yf = bb.tensors(bb.dataset(Xb[tr], Yb[tr], norm2)[0])
                mf = fit_stage2(bb, cfg, Xf, Yf, X2ves, Y2ves, len(idx), P, ex.epochs(t["epochs"]),
                                "stage %d, fold %d/%d" % (k, f + 1, K))
                Pb[fold] = bb.to_celsius(predict_std(tb, mf, X2b[fold]), norm2)
                del mf
            cum["block"] = cum["block"] + Pb
    nm = "%s, stages 1-%d" % (label, n_stages)
    out_val[nm], out_test[nm] = cum["val"], cum["test"]
    ex.record(s, out_test, out_val)


def main(name, cfg, kind, label, stage1_prefix, run_seed=run_seed):
    from shred import get_device
    with R.Experiment(name, cfg) as ex:
        ex.start()
        device = get_device()
        print("device: %s" % device)
        for seed in ex.seeds:
            run_seed(ex, cfg, ex.seed_setup(seed), kind, label, stage1_prefix, device)
