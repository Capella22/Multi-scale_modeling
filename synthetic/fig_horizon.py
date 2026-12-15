"""Forecasts of the two-scale Lorenz-96 system by five models with known defects, scored per lead, with the fast-band skill horizon and the free-run fast-band energy error.

1500 consecutive initial states, 16 held-out sensors, 5-member ensemble, 40-time-unit free runs.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import common as C
import datasets as D
import msmetrics as M
import systems as S

LEADS = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)
N, MEM_ENS, T_FREE = 1500, 5, 40.0
SHOW_LEAD = 0.4
MODELS = ["Perfect twin", "Ensemble mean", "Closure (slow only)", "No downscale", "Hallucinated fast"]
SHORT = {"Perfect twin": "perfect twin", "Ensemble mean": "ensemble mean", "Closure (slow only)": "closure",
         "No downscale": "no downscale", "Hallucinated fast": "hallucinated fast"}
COL = {"Perfect twin": "#2a78d6", "Ensemble mean": "#eb6834", "Closure (slow only)": "#1baf7a",
       "No downscale": "#e0a100", "Hallucinated fast": "#c2569a"}


def run_forecasts(case):
    """Forecasts and free runs of the five models, scored per lead; returns the scores and the lead-0.4 forecasts."""
    hs1, hf1 = np.array([[1.0]]), np.array([[1.0]])
    X0, Y0 = S.l96_spinup(1, hs1, hf1, T=10.0, seed=2)
    Xtr, Ytr = S.l96_integrate(X0, Y0, int(30.0 / S.L96_DT), hs=hs1, hf=hf1)
    U, coef = S.fit_l96_closure(Xtr[:, 0], Ytr[:, 0], 1.0)
    Xbar = float(Xtr.mean())
    lead_steps = [int(round(L / S.L96_DT)) for L in LEADS]
    T_seg = N * 0.01 + max(LEADS) + 0.1
    Xt, Yt = S.l96_integrate(Xtr[-1], Ytr[-1], int(T_seg / S.L96_DT), hs=hs1, hf=hf1)
    Xt, Yt = Xt[:, 0], Yt[:, 0]
    sdX, sdY = Xt.std(), Yt.std()
    s = case.sensors
    truth = {L: S.l96_field(Xt[np.arange(N) + ls // S.L96_REC], Yt[np.arange(N) + ls // S.L96_REC])[0][:, s]
             for L, ls in zip(LEADS, lead_steps)}
    f_lo, f_hi = M.resolved_range(truth[LEADS[0]], 0.01)
    fo = M.octave_filter(f_lo, f_hi, 0.01)
    Ymean = np.full(S.L96_NSITE, float(Ytr.mean()))
    g = S.L96["gamma"]
    halluc_off = 537
    specs = {
        "Perfect twin": dict(kw={}, eps=1e-3, mem=1),
        "Ensemble mean": dict(kw={}, eps=1e-2, mem=MEM_ENS),
        "Closure (slow only)": dict(kw=dict(upscale=U, hf=0.0), eps=1e-3, mem=1, slow_only=True),
        "No downscale": dict(kw=dict(Xconst=Xbar), eps=1e-3, mem=1),
        "Hallucinated fast": dict(kw={}, eps=1e-3, mem=1, halluc=True),
    }

    def rhs_kw(kw, nb):
        kw = dict(kw)
        hsv = np.full((nb, 1), kw.pop("hs", 1.0)); hfv = np.full((nb, 1), kw.pop("hf", 1.0))
        if "Xconst" in kw:
            kw["Xforce"] = np.full((nb, S.L96["K"]), kw.pop("Xconst"))
        return dict(hs=hsv, hf=hfv, **kw)

    rng = np.random.default_rng(12)
    res = dict(leads=list(LEADS), T_slow=case.T_slow, T_fast=case.T_fast, models={})
    traces = dict(truth=truth[SHOW_LEAD])
    for name in MODELS:
        sp = specs[name]; mem = sp["mem"]; nb = N * mem
        Xi = np.repeat(Xt[:N], mem, 0) + sp["eps"] * sdX * rng.standard_normal((nb, S.L96["K"]))
        Yi = np.repeat(Yt[:N], mem, 0) + sp["eps"] * sdY * rng.standard_normal((nb, S.L96_NSITE))
        Xr, Yr = S.l96_integrate(Xi, Yi, max(lead_steps), record_at=lead_steps, **rhs_kw(sp["kw"], nb))
        per = {}
        for li, L in enumerate(LEADS):
            Xl = Xr[li].reshape(N, mem, -1); Yl = Yr[li].reshape(N, mem, -1)
            if sp.get("slow_only"):
                Yl = np.broadcast_to(Ymean, Yl.shape)
            u = np.mean([S.l96_field(Xl[:, j], Yl[:, j])[0][:, s] for j in range(mem)], 0)
            if sp.get("halluc"):
                idx = (np.arange(N) + lead_steps[li] // S.L96_REC + halluc_off) % len(Yt)
                u = (S.l96_interp_slow(Xl[:, 0]) + g * Yt[idx])[:, s]
            sc = M.scorecard(truth[L], u, case.filt, fo)
            sc["rel_centred"] = C.rel_err(truth[L], u)
            per[str(L)] = sc
            if L == SHOW_LEAD:
                traces[name] = u
        Xi = np.repeat(Xt[-1][None], mem, 0) + sp["eps"] * sdX * rng.standard_normal((mem, S.L96["K"]))
        Yi = np.repeat(Yt[-1][None], mem, 0) + sp["eps"] * sdY * rng.standard_normal((mem, S.L96_NSITE))
        Xf, Yf = S.l96_integrate(Xi, Yi, int(T_FREE / S.L96_DT), **rhs_kw(sp["kw"], mem))
        if sp.get("slow_only"):
            Yf = np.broadcast_to(Ymean, Yf.shape)
        uf = np.mean([S.l96_field(Xf[:, j], Yf[:, j])[0][:, s] for j in range(mem)], 0)
        if name == "Perfect twin":
            Xft, Yft = S.l96_integrate(Xt[-1][None], Yt[-1][None], int(T_FREE / S.L96_DT), hs=hs1, hf=hf1)
            uft = S.l96_field(Xft[:, 0], Yft[:, 0])[0][:, s]
        if sp.get("halluc"):
            uf = S.l96_interp_slow(Xf[:, 0])[:, s] + g * np.roll(Yft[:, 0], halluc_off, 0)[:, s]
        fs = M.skill(uft, uf, case.filt)
        res["models"][name] = dict(per_lead=per, free=dict(log_energy=[float(abs(np.log(r ** 2))) for r in fs["r"]]))
        print("ran", name, flush=True)
    return res, traces


def main():
    C.out_dirs()
    case = D.build_l96()
    res, traces = run_forecasts(case)
    P = lambda nm, L, k: res["models"][nm]["per_lead"][str(L)][k]
    # BB-CE per model and lead, from the per-octave scores.
    bbce = {nm: {str(L): float(np.mean(C.ce_from_scores(P(nm, L, "nmse_oct"), P(nm, L, "r_oct"), P(nm, L, "rho_oct"))))
                 for L in LEADS} for nm in MODELS}
    T_fast = res["T_fast"]
    Lt = ["Lorenz-96: T_slow %.3f, T_fast %.3f; leads %s" % (res["T_slow"], T_fast, list(LEADS)), ""]
    for key, lab in (("rel_centred", "NRMSE"), ("bbce", "BB-CE"), ("bb_nmse", "band-balanced mean of NMSE_b (octaves)")):
        Lt.append(lab)
        for nm in MODELS:
            v = [bbce[nm][str(l)] if key == "bbce" else np.mean(P(nm, l, "nmse_oct")) if key == "bb_nmse"
                 else P(nm, l, key) for l in LEADS]
            Lt.append("  %-22s" % nm + " ".join("%6.2f" % x for x in v))
    Lt += ["", "fast-band skill horizon (first lead with rho_fast < 0.5) and free-run fast-band energy error |log r^2|"]
    for nm in MODELS:
        h, _ = M.horizon(LEADS, [P(nm, l, "rho_fast") for l in LEADS])
        Lt.append("  %-22s horizon %.3f = %.2f T_fast   |log r^2| %.2f"
                  % (nm, h, h / T_fast, res["models"][nm]["free"]["log_energy"][1]))
    (C.OUT / "synthetic_horizon.txt").write_text("\n".join(Lt) + "\n")
    print("\n".join(Lt))

    fig = plt.figure(figsize=(6.9, 4.1))
    gs = GridSpec(2, 4, figure=fig, wspace=0.62, hspace=0.5, width_ratios=[1, 1, 0.82, 0.82],
                  height_ratios=[1.3, 0.8])
    # (a) forecasts at lead 0.4
    sub = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0:2], hspace=0.28, height_ratios=[1.2, 1.0])
    filt, dt, ch = case.filt, 0.01, 3
    i0, nwin = 300, 300
    z0, nz = 100, int(round(5 * T_fast / dt))
    show = ["Perfect twin", "Ensemble mean", "Closure (slow only)"]
    ax = fig.add_subplot(sub[0])
    t = np.arange(nwin) * dt
    ax.axvspan(z0 * dt, (z0 + nz) * dt, color="#efefef", lw=0, zorder=0)
    ax.plot(t, traces["truth"][i0:i0 + nwin, ch], color=C.C_TRUTH, lw=1.2, label="truth")
    for nm in show:
        ax.plot(t, traces[nm][i0:i0 + nwin, ch], color=COL[nm], lw=0.75,
                label=f"{SHORT[nm]} (NRMSE {P(nm, SHOW_LEAD, 'rel_centred'):.2f})")
    site = int(case.sensors[ch])
    ax.set_ylabel(f"$u$ at sensor {site}\n(lead-{SHOW_LEAD} forecasts)", fontsize=6.2)
    ax_top = ax
    ax.legend(loc="lower center", ncol=2, fontsize=5.4, handlelength=1.4, columnspacing=1.0,
              bbox_to_anchor=(0.5, 1.0), borderaxespad=0.2)
    C.panel_label(ax, "(a)", x=-0.1, y=1.18)
    ax = fig.add_subplot(sub[1])
    tz = np.arange(nz) * dt + z0 * dt
    fb = lambda u: filt.split(u[:, [ch]])[1, :, 0][i0 + z0:i0 + z0 + nz]
    ax.plot(tz, fb(traces["truth"]), color=C.C_TRUTH, lw=1.2)
    for nm in show:
        ax.plot(tz, fb(traces[nm]), color=COL[nm], lw=0.75)
    ax.set_ylabel("fast-band\npart of $u$", color=C.C_FAST, fontsize=6.2)
    fig.align_ylabels([ax_top, ax])
    ax.set_xlabel(f"initial time  (forecasts at lead {SHOW_LEAD} = {SHOW_LEAD / T_fast:.1f} $T_\\mathrm{{fast}}$)")
    # (b), (c) NRMSE and BB-CE vs lead
    L = np.array(LEADS)
    h_twin, _ = M.horizon(LEADS, [P("Perfect twin", l, "rho_fast") for l in LEADS])   # in time units
    for k, (key, ylab) in enumerate([("nrmse", "NRMSE ↓"), ("bbce", "BB-CE ↓")]):
        ax = fig.add_subplot(gs[0, 2 + k])
        ax.axvspan(h_twin, L[-1] * 1.3, color="#efefef", lw=0, zorder=0)
        ax.axvline(h_twin, color="#9a9a9a", lw=0.7, ls="--")
        for nm in MODELS:
            vals = [P(nm, l, "rel_centred") if key == "nrmse" else bbce[nm][str(l)] for l in LEADS]
            ax.plot(L, vals, color=COL[nm], marker="o", ms=2.0, lw=0.9, label=SHORT[nm])
        ax.set_xscale("log"); ax.set_xlim(L[0] * 0.8, L[-1] * 1.3)
        ax.set_xlabel("lead time"); ax.set_ylabel(ylab)
        ax.set_ylim(0, 1.55 if key == "nrmse" else 1.05)
        C.panel_label(ax, "(b)" if k == 0 else "(c)", x=-0.25)
        if k == 0:
            ax.legend(loc="upper left", fontsize=5.0, handlelength=1.2, borderaxespad=0.1, labelspacing=0.2)
    # (d), (e) horizon and free-run energy error
    hor, eng = [], []
    for nm in MODELS:
        h, _ = M.horizon(LEADS, [P(nm, l, "rho_fast") for l in LEADS])
        hor.append(h / T_fast); eng.append(res["models"][nm]["free"]["log_energy"][1])
    for k, (vals, ylab, lab) in enumerate([(hor, "fast-band skill\nhorizon (periods) ↑", "(d)"),
                                           (eng, "fast-band energy\nerror $|\\log r^2|$ ↓", "(e)")]):
        ax = fig.add_subplot(gs[1, 2 * k:2 * k + 2])
        ax.bar(range(len(MODELS)), vals, color=[COL[n] for n in MODELS], width=0.62, lw=0)
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=5.2)
        ax.set_xticks(range(len(MODELS)))
        ax.set_xticklabels([SHORT[n].replace(" ", "\n", 1) for n in MODELS], fontsize=5.8)
        ax.set_ylabel(ylab)
        ax.set_ylim(0, max(vals) * 1.15)
        ax.set_ylabel(ylab, fontsize=6.2)
        C.panel_label(ax, lab, x=-0.1 if k == 0 else -0.25)
    C.save(fig, "synthetic_horizon")


if __name__ == "__main__":
    main()
