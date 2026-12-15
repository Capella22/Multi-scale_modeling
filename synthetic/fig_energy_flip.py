"""The scale weighting of NRMSE and SSIM follows the energy partition; BB-CE does not.

(a) Lorenz-96 with the fast component rescaled (three trajectories): the fast or the slow band removed, scored against the fast band's share of the variance.
(b)-(d) Duffing-FHN and Lorenz-96 with the slow or the fast band scaled by 0.5, scored at the held-out sensors.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import common as C
import datasets as D
import msmetrics as M

SHARES = [0.03, 0.06, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9]
SEEDS = [0, 1, 2]


def sweep(case):
    Sl, Fa = case.slow, case.fast
    VS, VF = Sl.var(0).sum(), Fa.var(0).sum()
    rows = []
    for share in SHARES:
        lam = np.sqrt(share / (1 - share) * VS / VF)
        x = Sl + lam * Fa
        xb = case.filt.split(x)
        E = M.trim(xb).var(1).sum(1)
        row = dict(share=share, band_share_fast=float(E[1] / E.sum()))
        for side, b in [("fast", 1), ("slow", 0)]:
            p = x - (xb[b] - xb[b].mean(0))
            row[side] = dict(rel=C.rel_err(x, p), ssim=1 - C.ssim_space(x, p),
                             bb_ce=C.bb_ce(M.skill(x, p, case.filt_oct), case.filt_oct.scored))
        rows.append(row)
    return rows


def damped(case, b, a=0.5):
    xb = case.filt.split(case.x)
    return case.x - (1 - a) * (xb[b] - xb[b].mean(0))


def defect_scores(case):
    s = case.sensors
    out = {}
    for nm, b in [("slow x0.5", 0), ("fast x0.5", 1)]:
        p = damped(case, b)
        out[nm] = dict(rel=C.rel_err(case.x[:, s], p[:, s]),
                       bb_ce=C.bb_ce(M.skill(case.x[:, s], p[:, s], case.filt_oct), case.filt_oct.scored),
                       ssim_t=M.ssim_temporal(M.trim(case.x[:, s], axis=0), M.trim(p[:, s], axis=0)))
    E = M.skill(case.x[:, s], case.x[:, s], case.filt)["energy_share"]
    out["fast_band_share"] = float(E[1])
    return out


def main():
    C.out_dirs()
    l96 = {sd: D.build_l96(seed=sd) for sd in SEEDS}
    dfhn = D.build_dfhn()
    res = dict(sweep={sd: sweep(c) for sd, c in l96.items()},
               defects=dict(dfhn=defect_scores(dfhn), l96=defect_scores(l96[0])))
    write_numbers(res, l96[0], dfhn)
    draw(res, l96, dfhn)


def write_numbers(res, l96, dfhn):
    sw = res["sweep"]
    xs = np.array([[r["band_share_fast"] for r in (sw[str(sd)] if str(sd) in sw else sw[sd])] for sd in SEEDS]).mean(0)
    mean = {(k, side): _sweep_arrays(sw, k, side).mean(0) for k in ("rel", "ssim", "bb_ce") for side in ("fast", "slow")}
    d = mean[("ssim", "slow")] - mean[("ssim", "fast")]          # stored as 1 - SSIM
    i = int(np.nonzero(np.sign(d[:-1]) != np.sign(d[1:]))[0][0])
    cross = xs[i] + (xs[i + 1] - xs[i]) * d[i] / (d[i] - d[i + 1])
    bb = np.concatenate([_sweep_arrays(sw, "bb_ce", side).ravel() for side in ("fast", "slow")])
    L = ["Duffing-FHN: T_slow %.1f, T_fast %.1f, %d scored octaves; Lorenz-96: T_slow %.3f, T_fast %.3f, %d scored octaves"
         % (dfhn.T_slow, dfhn.T_fast, len(dfhn.filt_oct.scored), l96.T_slow, l96.T_fast, len(l96.filt_oct.scored)),
         "",
         "(a) Lorenz-96 sweep (mean over trajectories %s): fast-band share %.0f%% to %.0f%%" % (SEEDS, 100 * xs[0], 100 * xs[-1]),
         "    NRMSE, fast band removed: %.2f to %.2f; slow band removed: %.2f to %.2f"
         % (mean[("rel", "fast")][0], mean[("rel", "fast")][-1], mean[("rel", "slow")][0], mean[("rel", "slow")][-1]),
         "    SSIM curves cross at a fast-band share of %.0f%%" % (100 * cross),
         "    BB-CE, both defects, all shares and trajectories: %.2f to %.2f" % (bb.min(), bb.max()),
         "",
         "(b)-(d) one band x0.5, held-out sensors:      NRMSE   temporal SSIM   BB-CE"]
    for key, nm in (("dfhn", "Duffing-FHN"), ("l96", "Lorenz-96")):
        dd = res["defects"][key]
        L.append("  %s (fast-band share %.0f%%)" % (nm, 100 * dd["fast_band_share"]))
        for df in ("slow x0.5", "fast x0.5"):
            e = dd[df]
            L.append("    %-40s %6.2f %13.2f %9.2f" % (df, e["rel"], e.get("ssim_t", np.nan), e["bb_ce"]))
    (C.OUT / "synthetic_energy_flip.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def _sweep_arrays(sw, key, side):
    """(seeds, shares) array of a metric for one side."""
    rows = [sw[str(sd)] if str(sd) in sw else sw[sd] for sd in SEEDS]
    return np.array([[r[side][key] for r in rr] for rr in rows])


def _share_axis(ax, label=True):
    ax.set_xscale("logit")
    ax.set_xticks([0.05, 0.2, 0.5, 0.8]); ax.set_xticklabels(["5%", "20%", "50%", "80%"] if label else [""] * 4)
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    if label:
        ax.set_xlabel("fast-band share of variance")


def draw(res, l96, dfhn):
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    fig = plt.figure(figsize=(6.9, 3.0))
    gs = GridSpec(2, 4, figure=fig, width_ratios=[1.1, 1.0, 1.0, 0.72], height_ratios=[1.2, 1.0],
                  wspace=0.5, hspace=0.32, top=0.86)
    sw = res["sweep"]
    xs = np.array([[r["band_share_fast"] for r in (sw[str(sd)] if str(sd) in sw else sw[sd])] for sd in SEEDS]).mean(0)
    # (a)
    sub = GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[:, 0], hspace=0.18)
    for i, (k, lab) in enumerate([("rel", "NRMSE ↓"), ("ssim", "SSIM ↑"), ("bb_ce", "BB-CE ↓")]):
        ax = fig.add_subplot(sub[i])
        for side, col, mk, slab in [("fast", C.C_FAST, "o", "fast band removed"),
                                    ("slow", C.C_SLOW, "s", "slow band removed")]:
            V = _sweep_arrays(sw, k, side)
            if k == "ssim":
                V = 1 - V                                  # stored as 1 - SSIM
            ax.fill_between(xs, V.min(0), V.max(0), color=col, alpha=0.18, lw=0)
            ax.plot(xs, V.mean(0), color=col, marker=mk, ms=2.2, lw=1.0, label=slab)
        _share_axis(ax, label=(i == 2))
        ax.set_ylabel(lab, fontsize=6.4)
        ax.set_ylim(0, 1.05)                              # same range for every metric
        if i == 0:
            C.panel_label(ax, "(a)")
        if i == 2:
            ax.legend(loc="upper right", fontsize=5.2, handlelength=1.4, ncol=1, borderaxespad=0.1)
    # (b), (c) truth and the two predictions
    cols = {"slow x0.5": C.C_SLOW, "fast x0.5": C.C_FAST}
    lab = {"slow x0.5": "prediction = truth with slow band ×0.5", "fast x0.5": "prediction = truth with fast band ×0.5"}
    for ci, (case, key, band, ttl) in enumerate([
            (dfhn, "dfhn", 0, "Duffing–FHN (fast band {:.0%})"),
            (l96[0], "l96", 1, "Lorenz-96 (fast band {:.0%})")]):
        dt = case.dt
        ch = int(case.sensors[0]) if key == "dfhn" else int(case.sensors[3])
        i0 = int(0.3 * len(case.x))
        nwin = int(2.2 * case.T_slow / dt)
        tt = np.arange(nwin) * dt
        P = {nm: damped(case, b) for nm, b in [("slow x0.5", 0), ("fast x0.5", 1)]}
        d = res["defects"][key]
        ax = fig.add_subplot(gs[0, 1 + ci])
        ax.plot(tt, case.x[i0:i0 + nwin, ch], color=C.C_TRUTH, lw=1.1, label="truth")
        for nm in ["slow x0.5", "fast x0.5"]:
            ax.plot(tt, P[nm][i0:i0 + nwin, ch], color=cols[nm], lw=0.7, label=lab[nm])
        ax.set_title(ttl.format(d["fast_band_share"]), loc="left", fontsize=6.0, pad=2)
        if ci == 0:
            h, l = ax.get_legend_handles_labels()
            fig.legend(h, l, loc="lower center", ncol=3, fontsize=5.6, handlelength=1.6, columnspacing=1.2,
                       bbox_to_anchor=(0.47, 0.885))
        C.panel_label(ax, "(b)" if key == "dfhn" else "(c)", y=1.0)
        ax.tick_params(labelbottom=False)
        ax.set_ylabel("sensor $u$")
        lo, hi = np.percentile(case.x[i0:i0 + nwin, ch], [0, 100]); pad = 0.15 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax = fig.add_subplot(gs[1, 1 + ci])
        tb = case.filt.split(case.x[:, [ch]])[band, :, 0]
        sl = slice(i0, i0 + nwin)
        if band == 1:                                          # zoom on a few fast periods
            nz = int(6 * case.T_fast / dt); sl = slice(i0 + nwin // 2, i0 + nwin // 2 + nz); tz = np.arange(nz) * dt
        else:
            tz = tt
        ax.plot(tz, tb[sl], color=C.C_TRUTH, lw=1.1)
        for nm in ["slow x0.5", "fast x0.5"]:
            pb = case.filt.split(P[nm][:, [ch]])[band, :, 0]
            ax.plot(tz, pb[sl], color=cols[nm], lw=0.7)
        ax.set_ylabel("slow band" if band == 0 else "fast band (zoom)", color=C.C_SLOW if band == 0 else C.C_FAST)
        ax.set_xlabel("time")
    # (d) one axis per metric
    for row, (m, mlab) in enumerate([("rel", "NRMSE"), ("bb_ce", "BB-CE")]):
        ax = fig.add_subplot(gs[row, 3])
        w = 0.36
        for si, key in enumerate(["dfhn", "l96"]):
            d = res["defects"][key]
            for di, nm in enumerate(["slow x0.5", "fast x0.5"]):
                v = d[nm][m]
                ax.bar(si + (di - 0.5) * w, v, width=w, color=cols[nm], lw=0)
                ax.text(si + (di - 0.5) * w, v, f"{v:.2f}", ha="center", va="bottom", fontsize=4.4)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Duffing–\nFHN", "Lorenz-\n96"] if row == 1 else ["", ""], fontsize=5.4)
        ax.set_ylabel(f"{mlab} ↓", fontsize=6.4)
        ax.set_ylim(0, 1.3 * max(res["defects"][k][n][m] for k in ["dfhn", "l96"] for n in ["slow x0.5", "fast x0.5"]))
        ax.set_xlim(-0.6, 1.6)
        if row == 0:                                      # colours = the two predictions in the top legend
            C.panel_label(ax, "(d)", x=-0.2, y=1.04)
    C.save(fig, "synthetic_energy_flip")

if __name__ == "__main__":
    main()
