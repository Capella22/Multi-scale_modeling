"""Four reconstructions of the two-scale Lorenz-96 field with the same NRMSE.

(a) fast band missing, (b) slow band scaled by a, (c) fast band phase-rotated by phi, (d) white noise of std sigma.
a, phi and sigma are calibrated on trajectory 0 so that (b)-(d) match the NRMSE of (a), and applied to four further trajectories.
"""
import numpy as np
from scipy.optimize import brentq
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import common as C
import datasets as D
import msmetrics as M

SEEDS = [0, 1, 2, 3, 4]
NAMES = ["Fast band missing", "Slow band damped", "Fast band mistimed", "Noise added"]
SHORT = ["(a)", "(b)", "(c)", "(d)"]


def make_preds(u, filt2, a, phi, sigma, noise):
    xb = filt2.split(u)
    sl, fa = xb[0], xb[1]
    ms, mf = sl.mean(0), fa.mean(0)
    return {
        NAMES[0]: sl + mf,
        NAMES[1]: ms + a * (sl - ms) + fa,
        NAMES[2]: sl + mf + C.hilbert_phase_shift(fa - mf, phi, axis=0),
        NAMES[3]: u + sigma * noise,
    }


def calibrate(u, filt2, noise):
    xb = filt2.split(u)
    target = C.rel_err(u, xb[0] + xb[1].mean(0))
    f_a = lambda a: C.rel_err(u, make_preds(u, filt2, a, 0, 0, noise)[NAMES[1]]) - target
    f_p = lambda p: C.rel_err(u, make_preds(u, filt2, 1, p, 0, noise)[NAMES[2]]) - target
    f_s = lambda s: C.rel_err(u, u + s * noise) - target
    a = brentq(f_a, 0.0, 1.0, xtol=1e-5)
    phi = brentq(f_p, 1e-3, np.pi, xtol=1e-5)
    sig = brentq(f_s, 1e-4, 10 * u.std(), xtol=1e-6)
    return target, a, phi, sig


def score_all(case, preds, filt2, filt_oct):
    u = case.x
    s = case.sensors
    out = {}
    for nm, p in preds.items():
        ut, pt = M.trim(u, axis=0), M.trim(p, axis=0)
        d = dict(rel=C.rel_err(u, p), rmse=float(np.sqrt(((pt - ut) ** 2).mean())),
                 sigma_y=float(np.sqrt(((ut - ut.mean(0)) ** 2).mean())), ssim_space=C.ssim_space(u, p), ssim_st=C.ssim_spacetime(u, p),
                 **C.band_scores(u, p, filt2, filt_oct))
        sb = C.band_scores(u[:, s], p[:, s], filt2, filt_oct)
        d.update(sens_rel=C.rel_err(u[:, s], p[:, s]), sens_bb_ce=sb["bb_ce"], sens_r_fast=sb["r_fast"], sens_rho_fast=sb["rho_fast"],
                 sens_r_slow=sb["r_slow"], sens_rho_slow=sb["rho_slow"])
        out[nm] = d
    return out


def main():
    C.out_dirs()
    c0 = D.build_l96(seed=0)
    filt2, filt_oct = c0.filt, c0.filt_oct          # evaluation filters fixed on seed 0
    noise0 = np.random.default_rng(100).standard_normal(c0.x.shape)
    target, a, phi, sig = calibrate(c0.x, filt2, noise0)
    res = dict(target=target, a=a, phi_deg=float(np.degrees(phi)), sigma=sig, T_slow=c0.T_slow,
               T_fast=c0.T_fast, f_cut=c0.f_cut, oct_edges=filt_oct.edges.tolist(), seeds={})
    for sd in SEEDS:
        cs = c0 if sd == 0 else D.build_l96(seed=sd)
        noise = np.random.default_rng(100 + sd).standard_normal(cs.x.shape)
        P = make_preds(cs.x, filt2, a, phi, sig, noise)
        res["seeds"][sd] = score_all(cs, P, filt2, filt_oct)

    # Scores
    u = c0.x
    noise = np.random.default_rng(100).standard_normal(u.shape)
    P = make_preds(u, filt2, a, phi, sig, noise)
    sk = M.skill(u, P[NAMES[3]], filt_oct)
    nm_oct = np.asarray(sk["nmse"])[filt_oct.scored]
    L = ["Lorenz-96 field: T_slow %.3f, T_fast %.3f; sigma_y %.2f (mean over trajectories); %d scored octaves"
         % (res["T_slow"], res["T_fast"], np.mean([res["seeds"][sd][NAMES[0]]["sigma_y"] for sd in SEEDS]),
            len(filt_oct.scored)),
         "calibration (seed 0): NRMSE %.3f; (b) slow band x %.3f; (c) fast band rotated by %.1f deg; (d) noise std %.3f"
         % (res["target"], a, res["phi_deg"], sig),
         "(d), seed 0: the highest octave holds %.1f%% of the variance and %.0f%% of the band-balanced NMSE average"
         % (100 * np.asarray(sk["energy_share"])[filt_oct.scored][-1], 100 * nm_oct[-1] / nm_oct.sum()),
         "", "mean (sd) over trajectories %s, full ring" % SEEDS]
    keys = ["rmse", "rel", "ssim_space", "ssim_st", "bb_ce", "r_slow", "rho_slow", "r_fast", "rho_fast"]
    L.append("%-20s" % "reconstruction" + "".join("%16s" % k for k in keys))
    for nm in NAMES:
        vals = {k: np.array([res["seeds"][sd][nm][k] for sd in SEEDS]) for k in keys}
        L.append("%-20s" % nm + "".join("%9.3f (%.3f)" % (vals[k].mean(), vals[k].std(ddof=1)) for k in keys))
    # Held-out sensors vs the full ring: largest difference over reconstructions and trajectories.
    L.append("")
    for full, sens in (("rel", "sens_rel"), ("bb_ce", "sens_bb_ce"), ("r_slow", "sens_r_slow"),
                       ("rho_slow", "sens_rho_slow"), ("r_fast", "sens_r_fast"), ("rho_fast", "sens_rho_fast")):
        dmax = max(abs(res["seeds"][sd][nm][full] - res["seeds"][sd][nm][sens]) for sd in SEEDS for nm in NAMES)
        L.append("held-out sensors vs full ring, %-8s max |difference| %.4f" % (full, dmax))
    (C.OUT / "synthetic_equal_rmse.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # Plot (trajectory 0)
    sc = res["seeds"][0]
    dt = c0.dt
    t0 = 20.0                                         # window start (time units)
    i0, nwin = int(t0 / dt), int(2.2 * c0.T_slow / dt)
    tt = np.arange(nwin) * dt
    zoom = (1.30, 1.30 + 5 * c0.T_fast)               # fast-band zoom inside the window
    zi = (tt >= zoom[0]) & (tt <= zoom[1])
    ch = int(c0.sensors[3])                           # one held-out sensor
    nsite = 64                                        # two slow sectors in the Hovmoller
    ub = filt2.split(u)
    vmax = np.percentile(np.abs(u[i0:i0 + nwin, :nsite] - u.mean()), 99)

    fig = plt.figure(figsize=(6.9, 5.2))
    gs = GridSpec(5, 5, figure=fig, height_ratios=[1.25, 0.8, 0.62, 0.62, 0.95], hspace=0.42, wspace=0.12)
    cols = ["Truth"] + NAMES
    for j, nm in enumerate(cols):
        p = u if nm == "Truth" else P[nm]
        pb = ub if nm == "Truth" else filt2.split(p[:, [ch]])
        colr = C.C_TRUTH if nm == "Truth" else C.C_PRED[j - 1]
        # Row 0: Hovmoller
        ax = fig.add_subplot(gs[0, j])
        ax.imshow((p[i0:i0 + nwin, :nsite] - u.mean()).T, aspect="auto", origin="lower", cmap="RdBu_r",
                  vmin=-vmax, vmax=vmax, extent=[0, tt[-1], 0, nsite], interpolation="nearest")
        ax.set_xticks([0, 2, 4]); ax.set_yticks([0, 32, 64])
        if j == 0:
            ax.set_ylabel("site")
        else:
            ax.set_yticklabels([])
        ax.tick_params(labelbottom=False)
        if nm == "Truth":
            ttl = "Truth\n\n "
        else:
            d = sc[nm]
            ttl = (f"{SHORT[j - 1]} {nm}\nRMSE {d['rmse']:.2f}   SSIM {d['ssim_space']:.2f}\n"
                   f"BB-CE {d['bb_ce']:.2f}")
        ax.set_title(ttl, fontsize=6.0, loc="left", pad=3)
        # Row 1: sensor trace
        ax = fig.add_subplot(gs[1, j])
        ax.plot(tt, u[i0:i0 + nwin, ch], color=C.C_TRUTH, lw=0.8)
        if nm != "Truth":
            ax.plot(tt, p[i0:i0 + nwin, ch], color=colr, lw=0.8)
        ax.axvspan(*zoom, color="#f0f0f0", lw=0, zorder=0)
        ax.set_ylim(-9, 17); ax.set_xticks([0, 2, 4]); ax.tick_params(labelbottom=False)
        if j == 0:
            ax.set_ylabel("sensor $u$")
        else:
            ax.set_yticklabels([])
        # Row 2: slow band
        ax = fig.add_subplot(gs[2, j])
        ax.plot(tt, ub[0, i0:i0 + nwin, ch], color=C.C_TRUTH, lw=0.8)
        if nm != "Truth":
            ax.plot(tt, pb[0, i0:i0 + nwin, 0], color=colr, lw=0.8)
        ax.set_ylim(-8, 14); ax.set_xticks([0, 2, 4])
        ax.set_xlabel("time", labelpad=0) if j == 0 else None
        if j == 0:
            ax.set_ylabel("slow band", color=C.C_SLOW)
        else:
            ax.set_yticklabels([])
        if nm != "Truth":
            d = sc[nm]
            ax.text(0.98, 0.04, f"$r$={d['r_slow']:.2f} $\\rho$={d['rho_slow']:.2f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=5.8, color=C.C_SLOW)
        # Row 3: fast band (zoom)
        ax = fig.add_subplot(gs[3, j])
        ax.plot(tt[zi], ub[1, i0:i0 + nwin, ch][zi], color=C.C_TRUTH, lw=0.8)
        if nm != "Truth":
            ax.plot(tt[zi], pb[1, i0:i0 + nwin, 0][zi], color=colr, lw=0.8)
        ax.set_ylim(-6.5, 6.5); ax.set_xlim(*zoom)
        ax.set_xticks([zoom[0], zoom[1]]); ax.set_xticklabels(["", ""])
        if j == 0:
            ax.text(0.02, -0.04, "zoom: 5 fast periods", transform=ax.transAxes, fontsize=5.6, color=C.MUTED, va="top")
        if j == 0:
            ax.set_ylabel("fast band", color=C.C_FAST)
        else:
            ax.set_yticklabels([])
        if nm != "Truth":
            d = sc[nm]
            ax.text(0.98, 0.04, f"$r$={d['r_fast']:.2f} $\\rho$={d['rho_fast']:.2f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=5.8, color=C.C_FAST)
        # Row 4: power spectrum (mean over sites)
        ax = fig.add_subplot(gs[4, j])
        f, Pt = C.psd(M.trim(u, axis=0), dt)
        ax.axvspan(f[0], c0.f_cut, color=C.SLOW_FILL, lw=0, zorder=0)
        ax.axvspan(c0.f_cut, f[-1], color=C.FAST_FILL, lw=0, zorder=0)
        ax.loglog(f, Pt, color=C.C_TRUTH, lw=0.9)
        if nm != "Truth":
            _, Pp = C.psd(M.trim(p, axis=0), dt)
            ax.loglog(f, Pp, color=colr, lw=0.9)
        else:
            ax.text(0.06, 0.06, "slow", transform=ax.transAxes, color=C.C_SLOW, fontsize=6.2)
            ax.text(0.70, 0.06, "fast", transform=ax.transAxes, color=C.C_FAST, fontsize=6.2)
        ax.set_ylim(1e-6, 2e2); ax.set_xlim(f[0], f[-1])
        ax.set_xlabel("frequency", labelpad=0)
        if j == 0:
            ax.set_ylabel("PSD")
        else:
            ax.set_yticklabels([])
        ax.minorticks_off()
    C.save(fig, "synthetic_equal_rmse")


if __name__ == "__main__":
    main()
