"""Scores and figures of the SST experiment from the saved test predictions."""
import sys
from collections import OrderedDict
from pathlib import Path

_SST = Path(__file__).resolve().parents[1]    # sst/: the shared code
sys.path.insert(1, str(_SST))
sys.path.insert(2, str(_SST.parent))          # the repository root

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

import repo_common as C

C.use_reference()
import sst_data as D
import sst_metrics as PM
from sst_config import OUT_ROOT, RESULT_ROOT, SHARED

CONFIG = {
    # Newest finished run of each name in outputs/<experiment>/runs/.
    "runs": {"SHRED": "shred", "DeepONet": "deeponet", "Senseiver": "senseiver"},
    "kinds": {"SHRED": "shred", "DeepONet": "deeponet", "Senseiver": "senseiver"},
    "reference_run": "references",
    "reference_stage": "ridge (25-sample history)",
    "climatology_stage": "climatology (no sensors)",
    # Ablation rows: (row label, run, row in that run)
    "ablation_rows": [
        ("SHRED (stage 1)", "shred", "SHRED"),
        ("SHRED, 2x parameters", "ablation_capacity_loss", "SHRED, 2x parameters"),
        ("SHRED, band-balanced loss", "ablation_capacity_loss", "SHRED, band-balanced loss"),
        ("+ Second SHRED", "shred", "SHRED, stages 1-2"),
        ("  with slow state", "ablation_slow_state", "SHRED, stages 1-2"),
        ("  on fast part only", "ablation_fast_part", "SHRED, stages 1-2"),
        ("+ more stages 2-4", "ablation_more_stages", "SHRED, stages 1-4"),
        ("SHRED, 8 sensors", "ablation_8_sensors", "SHRED"),
        ("  + Second SHRED", "ablation_8_sensors", "SHRED, stages 1-2"),
    ],
    "snapshot_date": "2020-11-15",
    "points": [[0.125, -140.125], [2.625, -140.125]],
    "data_point": [2.625, -140.125],
    "appendix_seed": 42,
}

APPENDIX = {"SHRED": "sst_timeseries_shred.png", "DeepONet": "sst_timeseries_deeponet.png",
            "Senseiver": "sst_timeseries_senseiver.png"}
METHOD_COLORS = {"SHRED": "#1f77b4", "DeepONet": "#2ca02c", "Senseiver": "#9467bd"}
REF_COLOR = "0.45"
REF_KW = dict(color="0.25", lw=1.1, ls=(0, (1, 1.3)), label="ridge (reference)")
SHORT = {"interannual": "IA", "seasonal": "S", "intraseasonal": "IS", "TIW": "TIW", "synoptic": "Syn"}
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6, "lines.linewidth": 1.0})



def month_axis(ax, step=2):
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=step))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))


def panel(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, fontweight="bold")


def shade(ax, ev, labels=True, y=0.97):
    for e in ev.phys.edges:
        ax.axvline(e, color="0.7", lw=0.5, ls="--", zorder=0)
    if labels:
        bd = ev.band_bounds_days()
        for b, nm in enumerate(ev.phys.names):
            if not np.isfinite(bd[b]):
                continue
            ax.text(np.sqrt((1 / bd[b]) * (1 / bd[b + 1])), y, SHORT.get(nm, nm), transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=5.8, color="0.35")



def nearest_index(dates, d):
    return int(np.argmin(np.abs((dates - np.datetime64(d)).astype(float))))


# Loading
def run_folder(root, name):
    return C.latest_run(name, root)


_EV = {}


def evaluator(data, sensor_idx, test_tid):
    """One Evaluator per (sensors, test samples), shared by every run loaded in this process."""
    key = (tuple(int(i) for i in sensor_idx), int(test_tid[0]), len(test_tid))
    if key not in _EV:
        _EV[key] = PM.Evaluator(data, SHARED["eval"], sensor_idx, test_tid)
    return _EV[key]


def load_run(run, data):
    """Per seed: row names, test predictions (deg C), sensors, test samples and the Evaluator."""
    out = OrderedDict()
    for f in sorted(run.glob("seed_*"), key=lambda p: int(p.name.split("_")[1])):
        z = np.load(f / "predictions.npz")
        names = [str(x) for x in z["stage_names"]]
        out[int(f.name.split("_")[1])] = {
            "names": names, "pred": {nm: z["test_%d" % k].astype(np.float64) for k, nm in enumerate(names)},
            "sensor_idx": z["sensor_idx"], "test_tid": z["test_tid"],
            "ev": evaluator(data, z["sensor_idx"], z["test_tid"])}
    return out


def stage_list(seeds):
    names = None
    for s in seeds.values():
        names = s["names"] if names is None else [n for n in names if n in s["names"]]
    return names


def common_points(data, seeds, points):
    """Nearest cell to each plot point that is a sensor in none of the seeds."""
    lat, lon, W = data["lat"], data["lon"], data["W"]
    sens = set()
    for s in seeds.values():
        sens |= set(int(i) for i in s["sensor_idx"])
    out = []
    for la, lo in points:
        d = (lat[:, None] - la) ** 2 + (lon[None, :] - lo) ** 2
        for k in np.argsort(d.ravel()):
            if int(k) not in sens:
                out.append((int(k), float(lat[k // W]), float(lon[k % W])))
                break
    return out


def spectra_stats(seeds, names):
    """Mean and sd over seeds of the log10 power ratio and the coherence."""
    per = {nm: {"lr": [], "coh": []} for nm in names}
    f = None
    for s in seeds.values():
        for nm in names:
            sp = s["ev"].spectra(s["pred"][nm])
            f = sp["f"]
            per[nm]["lr"].append(np.log10(np.maximum(sp["fP_pred"], 1e-30) / np.maximum(sp["fP_truth"], 1e-30)))
            per[nm]["coh"].append(sp["coherence"])
    return f, {nm: {k: (np.mean(v, 0), np.std(v, 0)) for k, v in d.items()} for nm, d in per.items()}


def tiw_stats(seeds, names, pts):
    """Per row and point: mean and sd over seeds of the TIW band of the prediction."""
    cells = [k for k, _, _ in pts]
    st = {}
    for nm in names:
        tiw = [s["ev"].band_series(s["pred"][nm][:, cells], s["ev"].tiw) for s in seeds.values()]
        st[nm] = (np.mean(tiw, 0), np.std(tiw, 0))
    return st


# Numbers
def scores(S, nm):
    """Mean and sd over seeds of the scores of row nm."""
    rows = []
    for s in S.values():
        sc, bd = s["ev"].score(s["pred"][nm])
        rows.append({"rmse": sc["rmse_C"], "ssim": sc["ssim"], "bbce": sc["bb_ce_phys"], "bbce_oct": sc["bb_ce_oct"],
                     "sensor_err": sc["rmse_sensor_C"], "r": list(bd["r"]), "rho": list(bd["rho"]),
                     "nmse": list(bd["nmse"]), "ce": list(bd["ce"]), "pi": list(bd["energy_share"])})
    agg = {}
    for k in rows[0]:
        v = np.array([x[k] for x in rows], float)
        agg[k] = {"mean": v.mean(0).tolist(), "sd": v.std(0).tolist()}
    return {"per_seed": rows, "agg": agg}


def param_counts(cfg, root, data):
    """Parameters of each model X (stage 1), built from its run's configuration."""
    import torch
    import sst_stage as PS
    out = OrderedDict()
    for m, r in cfg["runs"].items():
        rc = C.read_json(run_folder(root, r) / "config.json")["runner"]
        bb = PS.HistoryBackbone(cfg["kinds"][m], rc["train"], data, np.arange(rc["sensors"]), torch.device("cpu"))
        out[m] = sum(p.numel() for p in bb.build(rc["arch"]).parameters())
    return out


def scores_table(runs, ref, cfg, names, out, data, ev0, params):
    rows = OrderedDict()
    rows["Climatology (no sensors)"] = scores(ref, cfg["climatology_stage"])
    rows["Ridge"] = scores(ref, cfg["reference_stage"])
    for m, S in runs.items():
        st = stage_list(S)
        rows[m] = scores(S, st[0])
        rows["%s + correction" % m] = scores(S, st[-1])
    sc = list(range(1, len(names)))
    pi = rows["Ridge"]["agg"]["pi"]["mean"]
    bd = ev0.band_bounds_days()
    L = D.describe(data)
    L += ["evaluation: %d held-out cells, %d test samples; f_lo = 1/%.0f d, f_hi = 1/%.1f d" % (
              len(ev0.held), ev0.y.shape[0], 1 / ev0.f_lo, 1 / ev0.f_hi),
          "  physical bands (energy share of the test record, held-out cells): " + ", ".join(
              "%s %.0f-%.0f d %.1f%%" % (nm, bd[b + 1], bd[b], 100 * pi[b]) for b, nm in enumerate(names)),
          "  octave bank: %d scored octaves, periods %s d" % (len(ev0.oct.scored), ", ".join(
              "%.0f" % (1 / e) for e in ev0.oct.edges)),
          "parameters (stage 1): " + ", ".join("%s %d (%.2f M)" % (m, n, n / 1e6) for m, n in params.items()), ""]
    L += ["%-28s %-15s %-15s %-15s %-11s " % ("model", "RMSE", "SSIM", "BB-CE", "sensor err")
         + " ".join("%-11s" % ("%s (%.1f%%)" % (names[b][:9], 100 * pi[b])) for b in sc) + "   (r / rho per band)"]
    for nm, d in rows.items():
        a = d["agg"]
        L.append("%-28s %.3f +- %.3f  %.3f +- %.3f  %.3f +- %.3f  %-11.3f " % (
            nm, a["rmse"]["mean"], a["rmse"]["sd"], a["ssim"]["mean"], a["ssim"]["sd"], a["bbce"]["mean"],
            a["bbce"]["sd"], a["sensor_err"]["mean"])
            + " ".join("%.2f / %.2f  " % (a["r"]["mean"][b], a["rho"]["mean"][b]) for b in sc))
        if nm.endswith("+ correction"):
            # Relative change: mean over seeds of the per-seed change.
            base = rows[nm[:-len(" + correction")]]["per_seed"]
            rel = {k: np.mean([x[k] / y[k] - 1 for x, y in zip(d["per_seed"], base)]) for k in ("rmse", "bbce")}
            L.append("%-28s %+.0f%%%33s%+.0f%%" % ("  Delta", 100 * rel["rmse"], "", 100 * rel["bbce"]))
    L += ["", "interannual band (not scored), concordance error: " + ", ".join(
              "%s %.3f" % (nm, d["agg"]["ce"]["mean"][0]) for nm, d in rows.items()),
          "BB-CE on the octave bank: " + ", ".join("%s %.3f" % (nm, d["agg"]["bbce_oct"]["mean"]) for nm, d in rows.items())]
    (out / "sst_scores.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def ablation_table(cfg, root, data, names, out):
    loaded, rows = {}, OrderedDict()
    for label, run, row in cfg["ablation_rows"]:
        if run not in loaded:
            loaded[run] = load_run(run_folder(root, run), data)
        rows[label] = scores(loaded[run], row)
    tiw, syn = names.index("TIW"), names.index("synoptic")
    L = ["%-28s %-15s %-15s %-11s %-11s" % ("variant", "RMSE", "BB-CE", "TIW r/rho", "synoptic r/rho")]
    for nm, d in rows.items():
        a = d["agg"]
        L.append("%-28s %.3f +- %.3f  %.3f +- %.3f  %.2f / %.2f  %.2f / %.2f" % (
            nm, a["rmse"]["mean"], a["rmse"]["sd"], a["bbce"]["mean"], a["bbce"]["sd"], a["r"]["mean"][tiw],
            a["rho"]["mean"][tiw], a["r"]["mean"][syn], a["rho"]["mean"][syn]))
    (out / "sst_ablation.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# Time series at held-out cells
def nearest_heldout_cell(lat, lon, la, lo, sensor_idx):
    W = len(lon)
    d = (lat[:, None] - la) ** 2 + (lon[None, :] - lo) ** 2
    sens = set(int(s) for s in sensor_idx)
    for k in np.argsort(d.ravel()):
        if int(k) not in sens:
            return int(k), (float(lat[k // W]), float(lon[k % W]))
    raise ValueError("no held-out cell")


def fig_appendix(data, m, seed, s, path):
    """Held-out cells (SHARED plots points): whole test record, a window, and the window's TIW band."""
    ev = s["ev"]
    dates = data["dates"][s["test_tid"]]
    lat, lon = data["lat"], data["lon"]
    pts = [nearest_heldout_cell(lat, lon, la, lo, s["sensor_idx"]) for la, lo in SHARED["plots"]["points"]]
    rows = stage_list({0: s})
    col = dict(zip(rows, ["#1f77b4", "#ff7f0e"]))
    tw = {"truth": ev.band_series(ev.y, ev.tiw)}
    for nm in rows:
        tw[nm] = ev.band_series(s["pred"][nm], ev.tiw)
    z0, z1 = (nearest_index(dates, d) for d in SHARED["plots"]["zoom"])
    z = slice(z0, z1 + 1)
    bd = ev.band_bounds_days()
    band = "%.0f-%.0f d" % (bd[ev.tiw + 1], bd[ev.tiw])
    with plt.style.context("default"):
        fig, axes = plt.subplots(len(pts), 3, figsize=(17, 2.6 * len(pts)), squeeze=False,
                                 gridspec_kw={"width_ratios": [2.2, 1.3, 1.3]}, constrained_layout=True)
    for i, (k, (la, lo)) in enumerate(pts):
        for j, (rng, src) in enumerate(((slice(None), "raw"), (z, "raw"), (z, "tiw"))):
            ax = axes[i, j]
            d = dates[rng]
            ax.plot(d, (ev.y if src == "raw" else tw["truth"])[rng, k], color="black", lw=1.3, label="truth")
            for nm in rows:
                ax.plot(d, (s["pred"][nm] if src == "raw" else tw[nm])[rng, k], color=col[nm], lw=0.9, alpha=0.9,
                        label=nm)
            ax.tick_params(labelsize=7)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
            if j == 0:
                ax.set_ylabel("%.3fN %.3fE\nSST (deg C)" % (la, lo), fontsize=8)
                ax.axvspan(dates[z][0], dates[z][-1], color="0.9", zorder=0)
            if j == 2:
                ax.set_ylabel("TIW band (deg C)", fontsize=8)
            if i == 0:
                ax.set_title(["test record", "zoom", "zoom, TIW band (%s)" % band][j], fontsize=9)
    axes[0, 0].legend(fontsize=7, ncol=3, loc="lower left")
    fig.suptitle("%s, seed %d\nTime series at held-out cells (no sensor)" % (m, seed), fontsize=10)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# Main
def main(cfg=CONFIG):
    root = RESULT_ROOT
    folder = OUT_ROOT
    out = folder / "figures"
    out.mkdir(parents=True, exist_ok=True)
    data = D.load_box(SHARED["data"])
    lat, lon, W = data["lat"], data["lon"], data["W"]

    runs = OrderedDict((m, load_run(run_folder(root, r), data)) for m, r in cfg["runs"].items())
    ref = load_run(run_folder(root, cfg["reference_run"]), data)
    rs = cfg["reference_stage"]
    first = next(iter(runs.values()))
    seed0 = next(iter(first))
    ev0 = first[seed0]["ev"]
    names = ev0.phys.names
    dates = data["dates"][first[seed0]["test_tid"]]
    for sd in first:
        assert np.array_equal(ref[sd]["sensor_idx"], first[sd]["sensor_idx"]), "reference layout differs"

    def stages(m):
        return stage_list(runs[m])

    # Scores
    scores_table(runs, ref, cfg, names, folder, data, ev0, param_counts(cfg, root, data))
    ablation_table(cfg, root, data, names, folder)

    # Data
    s0 = first[seed0]
    di = nearest_index(dates, cfg["snapshot_date"])
    tiw_all = ev0.band_series(ev0.y, ev0.tiw)
    fig = plt.figure(figsize=(6.75, 2.3))
    gs = GridSpec(2, 4, figure=fig, width_ratios=[1, 1, 1.25, 1.55], height_ratios=[1, 1], wspace=0.45, hspace=0.3,
                  left=0.075, right=0.99, top=0.88, bottom=0.12)
    ext = [lon[0] - 0.125, lon[-1] + 0.125, lat[0] - 0.125, lat[-1] + 0.125]
    sl, sc_ = lat[s0["sensor_idx"] // W], lon[s0["sensor_idx"] % W]
    ax = fig.add_subplot(gs[:, 0])
    im = ax.imshow(ev0.y[di].reshape(data["H"], W), origin="lower", extent=ext, cmap="RdYlBu_r", aspect="auto")
    ax.plot(sc_, sl, "kx", ms=3, mew=0.7)
    ax.set_title("SST, %s" % cfg["snapshot_date"])
    ax.set_xlabel("longitude (°E)")
    ax.set_ylabel("latitude (°N)")
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.06, pad=0.3)
    cb.set_label("°C", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    panel(ax, "(a)", x=-0.25)
    ax = fig.add_subplot(gs[:, 1])
    v = np.abs(tiw_all[di]).max()
    im = ax.imshow(tiw_all[di].reshape(data["H"], W), origin="lower", extent=ext, cmap="RdBu_r", vmin=-v, vmax=v,
                   aspect="auto")
    ax.plot(sc_, sl, "kx", ms=3, mew=0.7)
    ax.set_title("TIW band (15-60 d)")
    ax.set_xlabel("longitude (°E)")
    ax.set_yticklabels([])
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.06, pad=0.3)
    cb.set_label("°C", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    panel(ax, "(b)", x=-0.05)
    ax = fig.add_subplot(gs[:, 2])
    sp = ev0.spectra(ev0.y)
    ax.semilogx(sp["f"], sp["fP_truth"], color="k", lw=1)
    ax.set_xlim(sp["f"][0], sp["f"][-1])
    shade(ax, ev0, labels=False)
    bd = ev0.band_bounds_days()
    share = ev0.energy_share
    for b, nm in enumerate(names):
        lo = 1 / bd[b] if np.isfinite(bd[b]) else sp["f"][0]
        ax.text(np.sqrt(lo * (1 / bd[b + 1])), 0.97 - 0.13 * (b % 2), "%s\n%.1f%%" % (SHORT[nm], 100 * share[b]),
                transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=5.5, color="0.3")
    ax.set_xlabel("frequency (cycles per day)")
    ax.set_ylabel(r"$f\,P(f)$ (°C$^2$)")
    ax.set_title("spectrum, held-out cells (test)")
    panel(ax, "(c)", x=-0.2)
    k, la, lo_ = common_points(data, first, [cfg["data_point"]])[0]
    z0, z1 = (nearest_index(dates, d) for d in SHARED["plots"]["zoom"])
    z = slice(z0, z1 + 1)
    bands_pt = ev0.phys.split(ev0.y[:, [k]])[:, :, 0]
    ax1 = fig.add_subplot(gs[0, 3])
    ax1.plot(dates[z], ev0.y[z, k], color="k", lw=0.9)
    ax1.plot(dates[z], (bands_pt[0] + bands_pt[1])[z], color="#1f77b4", lw=0.9, label="interannual + seasonal")
    ax1.set_ylabel("SST (°C)")
    ax1.set_title("held-out cell %.3f°N %.3f°E" % (la, lo_))
    ax1.legend(loc="upper right", frameon=False, fontsize=5.5)
    ax1.set_xticklabels([])
    panel(ax1, "(d)", x=-0.17)
    ax2 = fig.add_subplot(gs[1, 3], sharex=ax1)
    ax2.plot(dates[z], bands_pt[3][z], color="#d62728", lw=0.9, label="TIW")
    ax2.plot(dates[z], bands_pt[4][z], color="#9467bd", lw=0.8, label="synoptic")
    ax2.plot(dates[z], bands_pt[2][z], color="#8c564b", lw=0.8, label="intraseasonal")
    ax2.set_ylabel("band (°C)")
    ax2.legend(loc="upper left", frameon=False, ncol=3, fontsize=5.5, bbox_to_anchor=(0, 1.12))
    month_axis(ax2)
    ax2.set_xlabel("Jun 2020 - Jan 2021")
    fig.savefig(out / "sst_data.pdf")
    plt.close(fig)

    # Spectra
    nm_ = len(runs)
    fig, axes = plt.subplots(2, nm_, figsize=(6.75, 3.0), sharex=True, sharey="row", squeeze=False)
    fr, stref = spectra_stats(ref, [rs])
    for j, (m, S) in enumerate(runs.items()):
        f, st = spectra_stats(S, stages(m))
        c = METHOD_COLORS[m]
        for nm, ls, lab in zip(stages(m), ["--", "-"], ["stage 1", "stages 1-2"]):
            lm, lsd = st[nm]["lr"]
            axes[0, j].loglog(f, 10 ** lm, color=c, ls=ls, lw=0.9, label=lab)
            axes[0, j].fill_between(f, 10 ** (lm - lsd), 10 ** (lm + lsd), color=c, alpha=0.18, lw=0)
            cm, cs = st[nm]["coh"]
            axes[1, j].semilogx(f, cm, color=c, ls=ls, lw=0.9, label=lab)
            axes[1, j].fill_between(f, cm - cs, cm + cs, color=c, alpha=0.18, lw=0)
        axes[0, j].loglog(fr, 10 ** stref[rs]["lr"][0], **REF_KW)
        axes[1, j].semilogx(fr, stref[rs]["coh"][0], **REF_KW)
        axes[0, j].axhline(1, color="k", lw=0.5)
        axes[0, j].set_title(m, color=c, fontweight="bold")
        for i in range(2):
            axes[i, j].set_xlim(f[0], f[-1])
            shade(axes[i, j], ev0, labels=(i == 0), y=0.08 if i == 0 else 0.97)
        axes[1, j].set_xlabel("frequency (cycles per day)")
    axes[0, 0].set_ylim(0.15, 1.6)
    axes[0, 0].set_yticks([0.25, 0.5, 1.0])
    axes[0, 0].set_yticklabels(["0.25", "0.5", "1"])
    axes[0, 0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[1, 0].set_ylim(0, 1.02)
    axes[0, 0].set_ylabel("power ratio\nprediction / truth")
    axes[1, 0].set_ylabel("squared coherence")
    axes[1, 0].legend(loc="lower left", frameon=False)
    panel(axes[0, 0], "(a)", x=-0.25)
    panel(axes[1, 0], "(b)", x=-0.25)
    fig.tight_layout(w_pad=0.4, h_pad=0.5)
    fig.savefig(out / "sst_spectra.pdf")
    plt.close(fig)

    # TIW band time series
    allS = OrderedDict()
    for m, S in runs.items():
        for sd, v in S.items():
            allS["%s_%d" % (m, sd)] = v
    pts = common_points(data, allS, cfg["points"])
    tsref = tiw_stats(ref, [rs], pts)
    truth_tiw = ev0.band_series(ev0.y[:, [k for k, _, _ in pts]], ev0.tiw)
    fig, axes = plt.subplots(len(pts), len(runs), figsize=(6.75, 1.45 * len(pts) + 0.55), sharex=True, sharey="row",
                             squeeze=False)
    z0, z1 = (nearest_index(dates, d) for d in SHARED["plots"]["zoom"])
    z = slice(z0, z1 + 1)
    for j, (m, S) in enumerate(runs.items()):
        ts = tiw_stats(S, stages(m), pts)
        c = METHOD_COLORS[m]
        for i, (k, la, lo_) in enumerate(pts):
            ax = axes[i, j]
            ax.plot(dates[z], truth_tiw[z, i], color="k", lw=1.1, label="truth")
            for nm, ls, lab in zip(stages(m), ["--", "-"], ["stage 1", "stages 1-2"]):
                mu, sd = ts[nm]
                ax.plot(dates[z], mu[z, i], color=c, ls=ls, lw=0.9, label=lab)
                ax.fill_between(dates[z], (mu - sd)[z, i], (mu + sd)[z, i], color=c, alpha=0.18, lw=0)
            ax.plot(dates[z], tsref[rs][0][z, i], **REF_KW)
            if i == 0:
                ax.set_title(m, color=c, fontweight="bold")
            if j == 0:
                ax.set_ylabel("%.3f°N\nTIW band (°C)" % la)
            month_axis(ax)
        axes[-1, j].set_xlabel("Jun 2020 - Jan 2021")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=len(lab), frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(w_pad=0.3, h_pad=0.4, rect=(0, 0.06, 1, 1))
    fig.savefig(out / "sst_tiw_timeseries.pdf")
    plt.close(fig)

    # TIW band snapshot (first seed)
    s0 = first[seed0]
    tiw_all = ev0.band_series(ev0.y, ev0.tiw)
    di = nearest_index(dates, cfg["snapshot_date"])
    ext = [lon[0] - 0.125, lon[-1] + 0.125, lat[0] - 0.125, lat[-1] + 0.125]
    sl, sc_ = lat[s0["sensor_idx"] // W], lon[s0["sensor_idx"] % W]
    ncol = len(runs) + 2
    fig, axes = plt.subplots(2, ncol, figsize=(6.75, 2.75), sharex=True, sharey=True)
    v = np.abs(tiw_all[di]).max()
    kw = dict(origin="lower", extent=ext, cmap="RdBu_r", vmin=-v, vmax=v, aspect="equal")

    def draw(ax, x, ev=None):
        ax.imshow(x.reshape(data["H"], W), **kw)
        ax.plot(sc_, sl, "kx", ms=2.5, mew=0.6)
        if ev is not None:
            e = x[ev.held] - tiw_all[di][ev.held]
            ax.text(0.04, 0.03, "RMS err %.2f °C" % np.sqrt(np.mean(e ** 2)), transform=ax.transAxes, fontsize=5.5,
                    bbox=dict(fc="white", ec="none", alpha=0.75, pad=0.8))

    xr = ref[seed0]["ev"].band_series(ref[seed0]["pred"][rs], ref[seed0]["ev"].tiw)[di]
    for i in range(2):
        draw(axes[i, 0], tiw_all[di])
        axes[i, 0].set_ylabel("%s\nlatitude (°N)" % ["stage 1", "stages 1-2"][i])
        draw(axes[i, -1], xr, ref[seed0]["ev"])
    axes[0, 0].set_title("truth")
    axes[0, -1].set_title("ridge (reference)", color=REF_COLOR, fontweight="bold")
    for j, (m, S) in enumerate(runs.items()):
        s = S[seed0]
        for i, nm in enumerate(stages(m)):
            draw(axes[i, j + 1], s["ev"].band_series(s["pred"][nm], s["ev"].tiw)[di], s["ev"])
            if i == 0:
                axes[i, j + 1].set_title(m, color=METHOD_COLORS[m], fontweight="bold")
    for ax in axes[-1]:
        ax.set_xlabel("longitude (°E)")
    fig.subplots_adjust(left=0.08, right=0.9, top=0.9, bottom=0.13, wspace=0.08, hspace=0.12)
    cax = fig.add_axes([0.91, 0.13, 0.012, 0.77])
    cb = fig.colorbar(axes[0, 0].images[0], cax=cax)
    cb.set_label("TIW band (°C)")
    fig.savefig(out / "sst_tiw_snapshot.pdf")
    plt.close(fig)

    # Time series at held-out cells
    sd = cfg["appendix_seed"]
    for m, S in runs.items():
        fig_appendix(data, m, sd, S[sd], out / APPENDIX[m])
    print("figures -> %s" % out)


if __name__ == "__main__":
    main()
