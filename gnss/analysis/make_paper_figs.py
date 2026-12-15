"""Scores and figures of the GNSS experiment from the saved test predictions.

The ridge regression on the 50-day sensor history is fitted here (penalty selected per sensor layout on the validation period).
Paired differences: circular block bootstrap of the test record (Politis and Romano 1992); robust = interval excludes zero at both block lengths and the three layouts agree in sign.
"""
import sys
from collections import OrderedDict
from pathlib import Path

_GEO = Path(__file__).resolve().parents[1]    # gnss/: the GNSS code
sys.path.insert(1, str(_GEO))
sys.path.insert(2, str(_GEO.parent))          # the repository root

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np

import repo_common as C

C.use_reference()
import gnss_data as D
import gnss_metrics as PM
from gnss_config import OUT_ROOT, RESULT_ROOT, SHARED

CONFIG = {
    # Newest finished run of each name in outputs/<experiment>/runs/.
    "runs": {"SHRED": "shred", "DeepONet": "deeponet", "Senseiver": "senseiver"},
    "seeds": [42, 43, 44],
    "block_days": {"seasonal": 366, "30-100 d": 200, "10-30 d": 60, "2-10 d": 20},
    "composite_block_days": 366,
    "length_factors": [1.0, 2.0],
    "n_boot": 2000,
    "rng_seed": 0,
    "points": [[47.6, -122.3], [44.6, -123.3]],     # nearest stations that are a sensor in no layout
    "data_point": [47.6, -122.3],
    "zoom": ["2020-08-01", "2021-01-31"],
    "ridge_alphas": [m * 10.0 ** k for k in range(-6, 2) for m in (1, 3)],   # relative to the mean squared singular value
    "appendix_seed": 42,
    "appendix_points": [[48.0, -122.46], [44.59, -123.30]],                  # P437 and CORV
}

NETS = ["SHRED", "DeepONet", "Senseiver"]
CLIM = "Climatology (no sensors)"
REF_KW = dict(color="0.25", lw=1.1, ls=(0, (1, 1.3)), label="ridge (reference)")
STAGES = (("stage 1", "--", "stage 1"), ("correction", "-", "stages 1-2"))
METHOD_COLORS = {"SHRED": "#1f77b4", "DeepONet": "#2ca02c", "Senseiver": "#9467bd"}
REF_COLOR = "0.45"
BANDS = ["seasonal", "30-100 d", "10-30 d", "2-10 d"]
BUDGET_CONTRASTS = ["DeepONet - ridge"]    # error budget: every row but the climatology, and these contrasts
BBCE_BANDS = ["seasonal", "30-100 d", "10-30 d"]
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6, "pdf.fonttype": 42})


def rows_of(m):
    return {"stage 1": m, "correction": "%s, stages 1-2" % m}


def run_folder(root, name):
    return C.latest_run(name, root)


def load(cfg):
    """Per seed: the Evaluator, the test predictions (climatology and each model's stage 1 and stages 1-2) and the sensor layout."""
    root = RESULT_ROOT
    data = D.load(SHARED["data"], SHARED["preprocess"], SHARED["eval"])
    folders = {m: run_folder(root, r) for m, r in cfg["runs"].items()}
    S = OrderedDict()
    for seed in cfg["seeds"]:
        z = {m: np.load(f / ("seed_%d" % seed) / "predictions.npz") for m, f in folders.items()}
        z0 = z[NETS[0]]
        ch = z0["sensor_channels"]
        for m in z:
            assert np.array_equal(z[m]["sensor_channels"], ch) and np.array_equal(z[m]["test_tids"], z0["test_tids"])
        ev = PM.Evaluator(data, SHARED["eval"], ch, z0["test_tids"])
        pred = OrderedDict()
        rn = [str(x) for x in z0["row_names"]]
        pred["climatology"] = z0["row_%d" % rn.index(CLIM)].astype(np.float64)
        for m in NETS:
            rn = [str(x) for x in z[m]["row_names"]]
            for key, nm in rows_of(m).items():
                pred["%s|%s" % (m, key)] = z[m]["row_%d" % rn.index(nm)].astype(np.float64)
        S[seed] = {"ev": ev, "pred": pred, "sensor_st": z0["sensor_stations"], "ch": ch}
    return data, S


# Per-sample sums and scores
def sums(ev, pred):
    """Per band: per-sample sums over the held-out channels of yy, hh, yh (standardized, centred); per sample: squared error over the held-out channels (mm)."""
    yb = ev._yb["all"]
    pb = ev.trim(ev.phys.split(ev._g(pred, "all")))
    yc = yb - yb.mean(1, keepdims=True)
    pc = pb - pb.mean(1, keepdims=True)
    out = {}
    for b, nm in enumerate(ev.phys.names):
        if nm in BANDS:
            out[nm] = np.stack([(yc[b] ** 2).sum(1), (pc[b] ** 2).sum(1), (yc[b] * pc[b]).sum(1)])
    out["se"] = ((pred - ev.y)[:, ev.held] ** 2).sum(1)
    out["n_held"] = len(ev.held)
    return out


def band_scores(s3):
    yy, hh, yh = s3
    r = np.sqrt(hh / yy)
    rho = yh / np.sqrt(yy * hh)
    nmse = (hh - 2 * yh + yy) / yy
    return {"r": r, "rho": rho, "nmse": nmse, "E": nmse / (1 + r ** 2)}


def scores_from(sm, idx_band=None, idx_comp=None, idx_se=None):
    """Scores of one row and seed; idx_* resample the samples (None: all)."""
    out = {}
    for nm in BANDS:
        s3 = sm[nm] if idx_band is None else sm[nm][:, idx_band[nm]]
        s3 = s3.sum(-1)
        out.update({"%s_%s" % (k, nm): v for k, v in band_scores(s3).items()})
    comp = {nm: (sm[nm] if idx_comp is None else sm[nm][:, idx_comp]).sum(-1) for nm in BBCE_BANDS}
    out["bbce"] = float(np.mean([band_scores(comp[nm])["E"] for nm in BBCE_BANDS]))
    se = sm["se"] if idx_se is None else sm["se"][idx_se]
    out["rmse"] = float(np.sqrt(se.sum() / (len(se) * sm["n_held"])))
    return out


def circular_blocks(rng, n, L, nb):
    k = int(np.ceil(n / L))
    starts = rng.integers(0, n, size=(nb, k))
    return ((starts[:, :, None] + np.arange(L)[None, None, :]) % n).reshape(nb, -1)[:, :n]




# Figures
def shade(ax, ev, labels=True, y=0.97):
    names = ev.phys.names
    bd = [np.inf] + [1 / e for e in ev.phys.edges] + [2.0]
    for e in ev.phys.edges:
        ax.axvline(e, color="0.7", lw=0.5, ls="--", zorder=0)
    if labels:
        for b, nm in enumerate(names):
            if nm == "<lo":
                continue
            lo_f, hi_f = 1 / bd[b], 1 / bd[b + 1]
            ax.text(np.sqrt(lo_f * hi_f), y, {"seasonal": "S", "30-100 d": "30-100", "10-30 d": "10-30",
                                               "2-10 d": "2-10"}[nm], transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=5.8, color="0.35")


def held_station(data, S, pt):
    sens = set()
    for s in S.values():
        sens |= set(int(i) for i in s["sensor_st"])
    d = (data["lat"] - pt[0]) ** 2 + ((data["lon"] - pt[1]) * np.cos(np.radians(pt[0]))) ** 2
    for k in np.argsort(d):
        if int(k) not in sens:
            return int(k)


def fig_data(cfg, data, S, out):
    ev0 = next(iter(S.values()))["ev"]
    s0 = next(iter(S.values()))
    fig = plt.figure(figsize=(6.75, 2.35))
    gs = fig.add_gridspec(2, 3, width_ratios=[0.85, 1.25, 1.6], hspace=0.55, wspace=0.42)
    ax = fig.add_subplot(gs[:, 0])
    ax.scatter(data["lon"], data["lat"], s=7, c="0.55", lw=0, label="held-out stations")
    st = s0["sensor_st"]
    ax.scatter(data["lon"][st], data["lat"][st], marker="^", s=16, c="k", lw=0, label="sensor stations")
    k = held_station(data, S, cfg["data_point"])
    ax.scatter([data["lon"][k]], [data["lat"][k]], marker="o", s=22, facecolors="none", edgecolors="#d62728", lw=0.9)
    ax.annotate(data["stations"][k], (data["lon"][k], data["lat"][k]), xytext=(4, -6), textcoords="offset points",
                fontsize=5.8, color="#d62728")
    ax.set_aspect(1 / np.cos(np.radians(45)))
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=5.4, frameon=False, handletextpad=0.2)
    ax.set_title("(a) stations, one layout", loc="left")
    ax = fig.add_subplot(gs[:, 1])
    sp = ev0.spectra(ev0.y, "all")
    ax.semilogx(sp["f"], sp["fP_truth"], color="k", lw=1)
    shade(ax, ev0, labels=False)
    sh = ev0.energy_share["all"]
    bd = [np.inf] + [1 / e for e in ev0.phys.edges] + [2.0]
    for b, nm in enumerate(ev0.phys.names):
        lo_f = 1 / bd[b] if np.isfinite(bd[b]) else sp["f"][0]
        hi_f = 1 / bd[b + 1]
        lab = {"<lo": "<lo", "seasonal": "S", "30-100 d": "30-100", "10-30 d": "10-30", "2-10 d": "2-10"}[nm]
        if nm == "<lo":
            ax.text(lo_f * 1.08, 0.40, "%s\n%.1f%%" % (lab, 100 * sh[b]), transform=ax.get_xaxis_transform(),
                    ha="left", va="top", fontsize=5.3, color="0.3")
        else:
            ax.text(np.sqrt(lo_f * hi_f), 0.97, "%s\n%.1f%%" % (lab, 100 * sh[b]),
                    transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.3, color="0.3")
    ax.set_xlim(sp["f"][0], sp["f"][-1])
    ax.set_ylim(0, 1.3 * np.max(sp["fP_truth"]))
    ax.set_xlabel("frequency (cycles per day)")
    ax.set_ylabel("f P(f), standardized")
    ax.set_title("(b) spectrum, test period", loc="left")
    dates = np.asarray(data["dates"][ev0.tids], dtype="datetime64[D]")
    z = (dates >= np.datetime64(cfg["zoom"][0])) & (dates <= np.datetime64(cfg["zoom"][1]))
    comp = 2
    p = 3 * k + comp
    x = ev0.y[:, [p]]
    parts = ev0.phys.split(x)
    names = ev0.phys.names
    slow = parts[names.index("<lo")][:, 0] + parts[names.index("seasonal")][:, 0]
    ax1 = fig.add_subplot(gs[0, 2])
    ax1.plot(dates, x[:, 0], color="k", lw=0.5, label="record")
    ax1.plot(dates, slow, color="#1f77b4", lw=0.9, label="slow part (>100 d)")
    ax1.axvspan(dates[z][0], dates[z][-1], color="0.9", zorder=0)
    ax1.set_ylabel("U (mm)")
    lo, hi = ax1.get_ylim()
    ax1.set_ylim(lo, hi + 0.35 * (hi - lo))
    ax1.legend(loc="upper left", fontsize=5.2, frameon=False, ncol=2)
    ax1.set_title("(c) %s, vertical: test period (top), 30-100 and 10-30 d bands (bottom)" % data["stations"][k], loc="left", fontsize=6.5)
    ax2 = fig.add_subplot(gs[1, 2])
    ax2.plot(dates[z], parts[names.index("30-100 d")][z, 0], color="#d62728", lw=0.9, label="30-100 d")
    ax2.plot(dates[z], parts[names.index("10-30 d")][z, 0], color="#8c564b", lw=0.8, label="10-30 d")
    ax2.set_ylabel("mm")
    lo, hi = ax2.get_ylim()
    ax2.set_ylim(lo, hi + 0.3 * (hi - lo))
    ax2.legend(loc="upper left", fontsize=5.2, frameon=False, ncol=2)
    for a in (ax1, ax2):
        a.xaxis.set_major_formatter(mdates.ConciseDateFormatter(a.xaxis.get_major_locator()))
    fig.savefig(out / "gnss_data.pdf", bbox_inches="tight")
    plt.close(fig)
    return data["stations"][k]


def spectra_stats(S, key):
    lr, coh, f = [], [], None
    for s in S.values():
        sp = s["ev"].spectra(s["pred"][key], "all")
        f = sp["f"]
        lr.append(np.log10(np.maximum(sp["fP_pred"], 1e-30) / np.maximum(sp["fP_truth"], 1e-30)))
        coh.append(sp["coherence"])
    return f, (np.mean(lr, 0), np.std(lr, 0)), (np.mean(coh, 0), np.std(coh, 0))




# Ridge on the sensor history
def fit_ridge_history(cfg, data, S):
    y = data["y"]
    L = int(SHARED["lags"])
    tr, va = D.target_ids(data, 0, L), D.target_ids(data, 1, L)
    trdays = np.nonzero(data["split"] == 0)[0]
    out, info = {}, {}
    for sd, s in S.items():
        ev = s["ev"]
        ch = s["ch"]
        mu, sg = y[trdays][:, ch].mean(0), y[trdays][:, ch].std(0)

        def X(ids):
            return ((D.windows(y, ch, ids, L) - mu) / sg).reshape(len(ids), -1)

        Xtr, Xva, Xte = X(tr), X(va), X(ev.tids)
        mx, my = Xtr.mean(0), y[tr].mean(0)
        Fc = Xtr - mx
        G = Fc.T @ Fc
        w, V = np.linalg.eigh(G)
        RV = V.T @ (Fc.T @ (y[tr] - my))
        scale = np.trace(G) / G.shape[0]
        best = None
        for a in cfg["ridge_alphas"]:
            W = V @ (RV / (w + a * scale)[:, None])
            e = float(np.sqrt(np.mean((((Xva - mx) @ W + my) - y[va])[:, ev.held] ** 2)))
            if best is None or e < best[0]:
                best = (e, a, W)
        out[sd] = (Xte - mx) @ best[2] + my
        info[sd] = {"alpha": best[1], "inputs": int(Xtr.shape[1]), "n_train": int(len(tr))}
    return out, info


def load_all(cfg):
    data, S = load(cfg)
    ridge, info = fit_ridge_history(cfg, data, S)
    for sd, s in S.items():
        pred = OrderedDict(climatology=s["pred"].pop("climatology"), ridge=ridge[sd])
        pred.update(s["pred"])
        s["pred"] = pred
    return data, S, info


# Numbers
def numbers(cfg, S, log=print):
    seeds = list(S)
    rows = list(next(iter(S.values()))["pred"])
    full = {k: [S[sd]["ev"].score(S[sd]["pred"][k])[0] for sd in seeds] for k in rows}
    table = OrderedDict()
    for k in rows:
        e = OrderedDict()
        for key in ["rmse_mm", "rmse_sensor_mm", "bb_ce_all"] + ["%s_%s_all" % (a, PM.band_key(b))
                                                                  for b in BANDS for a in ("r", "rho")]:
            v = np.array([f[key] for f in full[k]])
            e[key] = [float(v.mean()), float(v.std())]
        table[k] = e
    rel = OrderedDict()
    for m in NETS:
        for key, nm in (("rmse_mm", "RMSE"), ("bb_ce_all", "BB-CE"), ("rmse_sensor_mm", "sensor error")):
            a = np.array([f[key] for f in full["%s|correction" % m]])
            b = np.array([f[key] for f in full["%s|stage 1" % m]])
            rel["%s %s" % (m, nm)] = float(np.mean(a / b - 1))
    contrasts = OrderedDict()
    for m in NETS:
        contrasts["%s - ridge" % m] = ("%s|stage 1" % m, "ridge")
    for m in NETS:
        contrasts["%s + correction - %s" % (m, m)] = ("%s|correction" % m, "%s|stage 1" % m)
    for m in NETS:
        contrasts["%s + correction - ridge" % m] = ("%s|correction" % m, "ridge")
    keys = ["rmse", "bbce"] + ["%s_%s" % (a, b) for b in BANDS for a in ("r", "rho")] + ["E_%s" % b for b in BANDS]
    need = sorted(set(x for ab in contrasts.values() for x in ab))
    SM = {sd: {k: sums(S[sd]["ev"], S[sd]["pred"][k]) for k in need} for sd in seeds}
    pt = {k: [scores_from(SM[sd][k]) for sd in seeds] for k in need}
    n_b = len(SM[seeds[0]]["ridge"]["seasonal"][0])
    n_se = len(SM[seeds[0]]["ridge"]["se"])
    res = OrderedDict()
    for fac in cfg["length_factors"]:
        rng = np.random.default_rng(cfg["rng_seed"])
        nb = cfg["n_boot"]
        idx_band = {nm: circular_blocks(rng, n_b, int(cfg["block_days"][nm] * fac), nb) for nm in BANDS}
        idx_comp = circular_blocks(rng, n_b, int(cfg["composite_block_days"] * fac), nb)
        idx_se = circular_blocks(rng, n_se, int(cfg["composite_block_days"] * fac), nb)
        boot = {k: {key: np.zeros((nb, len(seeds))) for key in keys} for k in need}
        for i in range(nb):
            for j, sd in enumerate(seeds):
                for k in need:
                    sc = scores_from(SM[sd][k], {nm: idx_band[nm][i] for nm in BANDS}, idx_comp[i], idx_se[i])
                    for key in keys:
                        boot[k][key][i, j] = sc[key]
        for cn, (a, b) in contrasts.items():
            for key in keys:
                d_pt = np.array([pt[a][j][key] - pt[b][j][key] for j in range(len(seeds))])
                d_bt = (boot[a][key] - boot[b][key]).mean(1)
                lo, hi = np.percentile(d_bt, [2.5, 97.5])
                e = res.setdefault(cn, OrderedDict()).setdefault(key, OrderedDict(
                    mean=float(d_pt.mean()), per_seed=[float(x) for x in d_pt],
                    same_sign=bool(np.all(d_pt > 0) or np.all(d_pt < 0))))
                e["ci_x%g" % fac] = [float(lo), float(hi)]
        log("bootstrap, block lengths x%g: done" % fac)
    for cn in res:
        for key, e in res[cn].items():
            e["robust"] = bool(e["same_sign"] and all(not (e["ci_x%g" % f][0] <= 0 <= e["ci_x%g" % f][1])
                                                      for f in cfg["length_factors"]))

    def bud(k):
        v = []
        for sd in seeds:
            bd = S[sd]["ev"]._bands("all", S[sd]["pred"][k])
            v.append(np.array(bd["energy_share"]) * np.array(bd["nmse"]))
        return np.mean(v, 0), list(bd["names"])
    budget = OrderedDict()
    for k in rows:
        if k == "climatology":
            continue
        v, names = bud(k)
        budget[k] = OrderedDict([("total", float(v.sum()))] + [(n, float(x / v.sum())) for n, x in zip(names, v)])
    for cn, (a, b) in contrasts.items():
        if cn not in BUDGET_CONTRASTS:
            continue
        va_, names = bud(a)
        vb_, _ = bud(b)
        dv = va_ - vb_
        budget[cn] = OrderedDict([("total", float(dv.sum()))] + [(n, float(x / dv.sum())) for n, x in zip(names, dv)])
    shares = OrderedDict((b, float(np.mean([S[sd]["ev"].energy_share["all"][S[sd]["ev"].phys.names.index(b)]
                                             for sd in seeds]))) for b in ["<lo"] + BANDS)
    return OrderedDict(shares=shares, table=table, relative_change_correction=rel, budget=budget, paired=res)


def write_numbers(out, info, data, S, folder):
    ev = next(iter(S.values()))["ev"]
    L = D.describe(data)
    L += ["evaluation: %d held-out channels (%d stations), %d test days; filter bank from f_lo = 1/%.0f d to "
          "f_hi = 1/%.1f d" % (len(ev.held), len(ev.held) // 3, len(ev.tids), 1 / ev.f_lo, 1 / ev.f_hi), ""]
    L += ["fraction of each band's variance explained by white noise with the formal daily uncertainties (bands %s): "
         % ", ".join(["<lo"] + BANDS) + "; ".join("%s %s" % (c, ", ".join("%.2f" % x for x in v))
                                                            for c, v in out["formal_white_noise_fraction"].items()),
         "ridge (sensor history): " + "; ".join("seed %s: penalty %g, %d inputs, %d training samples"
                                                % (k, v["alpha"], v["inputs"], v["n_train"]) for k, v in info.items()),
         "energy shares (test, held-out channels, standardized): " + ", ".join("%s %.3f" % kv for kv in out["shares"].items()),
         ""]
    hdr = ["RMSE", "sensor err", "BB-CE"] + ["%s %s" % (a, b) for b in BANDS for a in ("r", "rho")]
    L.append("%-22s " % "row" + " ".join("%15s" % h for h in hdr[:3]) + " " + " ".join("%11s" % h for h in hdr[3:]))
    for k, e in out["table"].items():
        L.append("%-22s " % k + " ".join("%7.3f+-%5.3f" % tuple(e[x]) for x in ("rmse_mm", "rmse_sensor_mm", "bb_ce_all"))
                 + " " + " ".join("%11.3f" % e["%s_%s_all" % (a, PM.band_key(b))][0] for b in BANDS for a in ("r", "rho")))
    L += ["", "relative change with the correction: " + ", ".join("%s %+.1f%%" % (k, 100 * v)
                                                                   for k, v in out["relative_change_correction"].items()), ""]
    L.append("error budget: share of each band in sum_b pi_b NMSE_b (rows) or in its change (contrasts); mean over layouts")
    for k, e in out["budget"].items():
        L.append("   %-36s total %+.4f  " % (k, e["total"]) + ", ".join("%s %.0f%%" % (n, 100 * v) for n, v in e.items() if n != "total"))
    L += ["", "paired differences (first minus second): mean [95% interval, blocks x1] [x2] per-layout; * robust"]
    for cn, d in out["paired"].items():
        L.append(cn)
        for key, e in d.items():
            L.append("   %-15s %+.4f [%+.4f, %+.4f] [%+.4f, %+.4f] %s %s" % (
                key, e["mean"], *e["ci_x1"], *e["ci_x2"], " ".join("%+.4f" % x for x in e["per_seed"]),
                "*" if e["robust"] else ""))
    (folder / "gnss_scores.txt").write_text("\n".join(L) + "\n")




# Figures
def fig_spectra(S, out):
    ev0 = next(iter(S.values()))["ev"]
    fig, axes = plt.subplots(2, 3, figsize=(6.75, 3.0), sharex=True, sharey="row", squeeze=False)
    fr, lref, cref = spectra_stats(S, "ridge")
    for j, m in enumerate(NETS):
        c = METHOD_COLORS[m]
        for st, ls, lab in STAGES:
            f, (lm, lsd), (cm, cs) = spectra_stats(S, "%s|%s" % (m, st))
            axes[0, j].loglog(f, 10 ** lm, color=c, ls=ls, lw=0.9, label=lab)
            axes[0, j].fill_between(f, 10 ** (lm - lsd), 10 ** (lm + lsd), color=c, alpha=0.18, lw=0)
            axes[1, j].semilogx(f, cm, color=c, ls=ls, lw=0.9, label=lab)
            axes[1, j].fill_between(f, cm - cs, cm + cs, color=c, alpha=0.18, lw=0)
        axes[0, j].loglog(fr, 10 ** lref[0], **REF_KW)
        axes[1, j].semilogx(fr, cref[0], **REF_KW)
        axes[0, j].axhline(1, color="k", lw=0.5)
        axes[0, j].set_title(m, color=c, fontweight="bold")
        for i in range(2):
            shade(axes[i, j], ev0, labels=(i == 0), y=0.08 if i == 0 else 0.97)
            axes[i, j].set_xlim(fr[0], fr[-1])
        axes[1, j].set_xlabel("frequency (cycles per day)")
    axes[0, 0].set_ylim(0.1, 2.0)
    axes[0, 0].set_yticks([0.1, 0.2, 0.5, 1.0, 2.0])
    axes[0, 0].yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    axes[0, 0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[1, 0].set_ylim(0, 1.02)
    axes[0, 0].set_ylabel("(a) power ratio pred./truth")
    axes[1, 0].set_ylabel("(b) squared coherence")
    axes[1, 0].legend(loc="lower left", fontsize=5.6, frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "gnss_spectra.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_timeseries(cfg, data, S, out):
    ev0 = next(iter(S.values()))["ev"]
    dates = np.asarray(data["dates"][ev0.tids], dtype="datetime64[D]")
    z = (dates >= np.datetime64(cfg["zoom"][0])) & (dates <= np.datetime64(cfg["zoom"][1]))
    pts = [held_station(data, S, p) for p in cfg["points"]]
    bands = ["30-100 d", "10-30 d"]
    comp = 2
    fig, axes = plt.subplots(len(pts), 3, figsize=(6.75, 1.45 * len(pts) + 0.35), sharex=True, sharey="row",
                             squeeze=False)

    def mean_sd(key, p):
        v = np.stack([s["ev"].band_series(s["pred"][key][:, [p]], bands)[:, 0] for s in S.values()])
        return v.mean(0), v.std(0)

    for i, k in enumerate(pts):
        p = 3 * k + comp
        tr = ev0.band_series(ev0.y[:, [p]], bands)[:, 0]
        rmu, _ = mean_sd("ridge", p)
        for j, m in enumerate(NETS):
            ax = axes[i, j]
            c = METHOD_COLORS[m]
            ax.plot(dates[z], tr[z], color="k", lw=1.1, label="truth")
            for st, ls, lab in STAGES:
                mu, sd = mean_sd("%s|%s" % (m, st), p)
                ax.plot(dates[z], mu[z], color=c, ls=ls, lw=0.9, label=lab)
                ax.fill_between(dates[z], (mu - sd)[z], (mu + sd)[z], color=c, alpha=0.18, lw=0)
            ax.plot(dates[z], rmu[z], **REF_KW)
            if i == 0:
                ax.set_title(m, color=c, fontweight="bold")
            if j == 0:
                ax.set_ylabel("%s, U (mm)\n%.2f$^\\circ$N, %.2f$^\\circ$W" % (data["stations"][k], data["lat"][k],
                                                                             -data["lon"][k]), fontsize=6.3)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, -0.07), fontsize=6, frameon=False, ncol=4)
    fig.tight_layout(pad=0.3)
    fig.savefig(out / "gnss_band_timeseries.pdf", bbox_inches="tight")
    plt.close(fig)
    return [data["stations"][k] for k in pts]


def fig_appendix(cfg, data, S, out):
    """One page per model: rows = held-out station x component; columns = whole test period, the zoom window, and the window's 30-100 + 10-30 d bands."""
    sd = cfg["appendix_seed"]
    s = S[sd]
    ev = s["ev"]
    dates = np.asarray(data["dates"][ev.tids], dtype="datetime64[D]")
    z = (dates >= np.datetime64(cfg["zoom"][0])) & (dates <= np.datetime64(cfg["zoom"][1]))
    pts = [held_station(data, S, p) for p in cfg["appendix_points"]]
    bands = ["30-100 d", "10-30 d"]
    files = []
    for m in NETS:
        rows = [(k, c) for k in pts for c in range(3)]
        fig, axes = plt.subplots(len(rows), 3, figsize=(16, 1.9 * len(rows)), squeeze=False, constrained_layout=True)
        curves = (("truth", None, "black", 1.4), (m, "%s|stage 1" % m, "#1f77b4", 0.8),
                  ("%s, stages 1-2" % m, "%s|correction" % m, "#ff7f0e", 0.8))
        for r, (k, c) in enumerate(rows):
            p = 3 * k + c
            for j, (sl, band) in enumerate(((slice(None), False), (z, False), (z, True))):
                ax = axes[r, j]
                if j == 0:
                    ax.axvspan(dates[z][0], dates[z][-1], color="0.9", zorder=0)
                for lab, key, col, lw in curves:
                    x = ev.y[:, [p]] if key is None else s["pred"][key][:, [p]]
                    v = ev.band_series(x, bands)[:, 0] if band else x[:, 0]
                    ax.plot(dates[sl], v[sl], color=col, lw=lw, label=lab)
                ax.tick_params(labelsize=7)
                if j == 0:
                    ax.set_ylabel("%s %s (mm)\n%.2fN %.2fW" % (data["stations"][k], D.COMPONENTS[c], data["lat"][k],
                                                              -data["lon"][k]), fontsize=8)
                if r == 0:
                    ax.set_title(["test period", "zoom", "zoom, 10-100 d bands"][j], fontsize=10)
                if j > 0:
                    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
        axes[0, 0].legend(fontsize=7, ncol=3, loc="lower left")
        fig.suptitle("%s, seed %d\nheld-out stations" % (m, sd), fontsize=11)
        fn = "gnss_timeseries_%s.png" % m.lower()
        fig.savefig(out / fn, dpi=140, bbox_inches="tight")
        plt.close(fig)
        files.append(fn)
    return files, [data["stations"][k] for k in pts]




def noise_fractions(S):
    """Per band and component: the fraction of the band's variance that white noise with the formal daily uncertainties would explain (mean over layouts)."""
    nc = [s["ev"].noise_check() for s in S.values()]
    return OrderedDict((c, [float(x) for x in np.mean([n[c] for n in nc], 0)]) for c in D.COMPONENTS)


def main(cfg=CONFIG):
    folder = OUT_ROOT
    here = folder / "figures"
    here.mkdir(parents=True, exist_ok=True)
    data, S, info = load_all(cfg)
    out = numbers(cfg, S)
    out["formal_white_noise_fraction"] = noise_fractions(S)
    write_numbers(out, info, data, S, folder)
    fig_data(cfg, data, S, here)
    fig_spectra(S, here)
    fig_timeseries(cfg, data, S, here)
    fig_appendix(cfg, data, S, here)
    print((folder / "gnss_scores.txt").read_text())


if __name__ == "__main__":
    main()
