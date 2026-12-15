"""Band-score differences between the SST models with their intervals, and the error budgets.

Intervals: circular block bootstrap of the test record (Politis and Romano 1992), with the same resampled blocks for every method and sensor layout.
A difference is robust when its 95% interval excludes zero at the stated block lengths and at twice those lengths, and all three layouts agree in sign.
"""
import sys
from collections import OrderedDict
from pathlib import Path

_SST = Path(__file__).resolve().parents[1]    # sst/: the shared code
sys.path.insert(1, str(_SST))
sys.path.insert(2, str(_SST.parent))          # the repository root

import numpy as np

import repo_common as C

C.use_reference()
import sst_data as D
import sst_metrics as PM
from sst_config import OUT_ROOT, RESULT_ROOT, SHARED

CONFIG = {
    # Newest finished run of each name in outputs/<experiment>/runs/.
    "runs": {"SHRED": "shred", "DeepONet": "deeponet", "Senseiver": "senseiver", "reference": "references"},
    "seeds": [42, 43, 44],
    "block_days": {"interannual": 366, "seasonal": 366, "intraseasonal": 200, "TIW": 120, "synoptic": 30},
    "composite_block_days": 366,
    "length_factors": [1.0, 2.0],
    "n_boot": 2000,
    "rng_seed": 0,
}

RIDGE = "ridge (25-sample history)"
NETS = ["SHRED", "DeepONet", "Senseiver"]
BUDGET_ROWS = NETS + [RIDGE]                  # stage 1 and the ridge regression
BUDGET_CONTRASTS = ["DeepONet - SHRED (stage 1)", "SHRED stages 1-2 - stage 1", "DeepONet stages 1-2 - stage 1",
                    "Senseiver stages 1-2 - stage 1"]


def run_folder(root, name):
    return C.latest_run(name, root)


def per_sample_sums(cfg, root):
    """Per row and seed: per-sample sums over the held-out cells of the centred band signals (yy, hh, yh), the bias term per band, and the per-sample squared errors."""
    data = D.load_box(SHARED["data"])
    out = {}
    folders = {m: run_folder(root, r) for m, r in cfg["runs"].items()}
    for si, seed in enumerate(cfg["seeds"]):
        zs = {m: np.load(f / ("seed_%d" % seed) / "predictions.npz") for m, f in folders.items()}
        z0 = zs["reference"]
        ev = PM.Evaluator(data, SHARED["eval"], z0["sensor_idx"], z0["test_tid"])
        yb = ev._yb                                    # (B, T', C) trimmed truth bands
        ym = yb.mean(1, keepdims=True)
        yc = yb - ym
        yy = (yc ** 2).sum(2)
        yh_all = ev.y[:, ev.held]
        yt = ev.trim(yh_all)
        ytc2 = ((yt - yt.mean(0)) ** 2).sum(1)
        for m, z in zs.items():
            for k, nm in enumerate(str(x) for x in z["stage_names"]):
                if m == "reference" and nm != RIDGE:
                    continue
                p = z["test_%d" % k].astype(np.float64)[:, ev.held]
                hb = ev.trim(ev.phys.split(p))
                hm = hb.mean(1, keepdims=True)
                hc = hb - hm
                rec = out.setdefault(nm, {"method": m, "seeds": []})
                rec["seeds"].append({
                    "yy": yy, "hh": (hc ** 2).sum(2), "yh": (yc * hc).sum(2),
                    "bias2": (((hm - ym) ** 2).sum((1, 2)) / yy.sum(1)),
                    "e2": ((p - yh_all) ** 2).sum(1), "e2t": ((ev.trim(p) - yt) ** 2).sum(1), "ytc2": ytc2,
                    "n_cells": len(ev.held)})
                del p, hb, hc
        names, pi = list(ev.phys.names), ev.energy_share
        scored = list(ev.phys.scored)
        del ev, yb, yc
    return out, names, scored, pi


def block_index(T, L, n_boot, rng):
    """Circular block bootstrap: n_boot index arrays of length T built from blocks of length L."""
    nb = int(np.ceil(T / L))
    starts = rng.integers(0, T, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]) % T
    return idx.reshape(n_boot, -1)[:, :T]


def band_scores(yy, hh, yh, bias2):
    """r, rho, NMSE, E from summed yy, hh, yh (any leading shape)."""
    r = np.sqrt(hh / yy)
    rho = yh / np.sqrt(yy * hh)
    nmse = bias2 + (yy + hh - 2 * yh) / yy
    return {"r": r, "rho": rho, "nmse": nmse, "E": nmse / (1 + r ** 2 + bias2), "r-rho": r - rho}


def stats_for(sums, rows, b, idx):
    """Per row: dict of score -> (n_seeds, n_boot + 1) for band b; column 0 is the full record."""
    out = {}
    for nm in rows:
        acc = {}
        for s in sums[nm]["seeds"]:
            q = {k: s[k][b] for k in ("yy", "hh", "yh")}
            full = {k: v.sum() for k, v in q.items()}
            boot = {k: v[idx].sum(1) for k, v in q.items()}
            sc = band_scores(*(np.concatenate([[full[k]], boot[k]]) for k in ("yy", "hh", "yh")), s["bias2"][b])
            for k, v in sc.items():
                acc.setdefault(k, []).append(v)
        out[nm] = {k: np.array(v) for k, v in acc.items()}
    return out


def composite_for(sums, rows, scored, idx_c, idx_t):
    """Per row: RMSE (all samples, idx_c), NRMSE^2 and BB-CE (trimmed samples, idx_t), each (n_seeds, n_boot + 1)."""
    out = {}
    for nm in rows:
        acc = {"RMSE": [], "NRMSE2": [], "BB-CE": []}
        for s in sums[nm]["seeds"]:
            e2 = s["e2"]
            n = float(s["n_cells"])
            acc["RMSE"].append(np.sqrt(np.concatenate([[e2.mean()], e2[idx_c].mean(1)]) / n))
            acc["NRMSE2"].append(np.concatenate([[s["e2t"].sum() / s["ytc2"].sum()],
                                                 s["e2t"][idx_t].sum(1) / s["ytc2"][idx_t].sum(1)]))
            E = []
            for b in scored:
                q = {k: np.concatenate([[s[k][b].sum()], s[k][b][idx_t].sum(1)]) for k in ("yy", "hh", "yh")}
                E.append(band_scores(q["yy"], q["hh"], q["yh"], s["bias2"][b])["E"])
            acc["BB-CE"].append(np.mean(E, 0))
        out[nm] = {k: np.array(v) for k, v in acc.items()}
    return out


def budget_for(sums, rows, n_bands, pi, idx):
    """Per row: pi_b NMSE_b per band, (n_bands, n_seeds, n_boot + 1), all bands resampled with the same blocks."""
    out = {}
    for b in range(n_bands):
        st = stats_for(sums, rows, b, idx)
        for nm in rows:
            out.setdefault(nm, []).append(pi[b] * st[nm]["nmse"])
    return {nm: np.array(v) for nm, v in out.items()}


def share_summary(w):
    """w: (n_bands, n_seeds, n_boot + 1) band terms; share of each band in their sum, after the seed mean."""
    m = w.mean(1)
    sh = m / m.sum(0, keepdims=True)
    res = []
    for b in range(sh.shape[0]):
        lo, hi = np.percentile(sh[b, 1:], [2.5, 97.5])
        res.append({"value": float(sh[b, 0]), "ci": [float(lo), float(hi)]})
    return res


def summarize(a, b=None, rel=False):
    """Difference a - b (or relative change a / b - 1) of the seed means: full-record value, 95% interval, per-seed values."""
    if b is None:
        d = a
    elif rel:
        d = a / b - 1
    else:
        d = a - b
    m = d.mean(0)
    lo, hi = np.percentile(m[1:], [2.5, 97.5])
    per = d[:, 0]
    return {"value": float(m[0]), "ci": [float(lo), float(hi)], "per_seed": [float(x) for x in per],
            "sign_agree": bool(np.all(per > 0) or np.all(per < 0))}


def contrasts(rows_by_method):
    """(label, row a, row b) of each difference."""
    c = []
    st1 = {m: rows_by_method[m][0] for m in NETS}
    st2 = {m: rows_by_method[m][-1] for m in NETS}
    for m in NETS:
        c.append(("%s stage 1 - ridge" % m, st1[m], RIDGE))
    for m in NETS:
        c.append(("%s stages 1-2 - ridge" % m, st2[m], RIDGE))
    for m in NETS:
        c.append(("%s stages 1-2 - stage 1" % m, st2[m], st1[m]))
    c.append(("Senseiver - SHRED (stage 1)", st1["Senseiver"], st1["SHRED"]))
    c.append(("DeepONet - SHRED (stage 1)", st1["DeepONet"], st1["SHRED"]))
    return c


def fmt(s, nd=3):
    f = "%%+.%df" % nd
    flag = "*" if s.get("robust") else " "
    return ("%s [%s, %s] seeds %s %s" % (f % s["value"], f % s["ci"][0], f % s["ci"][1],
                                         "/".join(f % x for x in s["per_seed"]), flag))


def main(cfg=CONFIG):
    root = RESULT_ROOT
    out = OUT_ROOT
    out.mkdir(parents=True, exist_ok=True)
    sums, names, scored, pi = per_sample_sums(cfg, root)
    rows = list(sums)
    rows_by_method = OrderedDict()
    for nm in rows:
        rows_by_method.setdefault(sums[nm]["method"], []).append(nm)
    dt = float(SHARED["data"]["step_days"])
    s0 = sums[rows[0]]["seeds"][0]
    Tt, Ta = s0["yy"].shape[1], s0["e2"].shape[0]
    rng = np.random.default_rng(cfg["rng_seed"])
    con = contrasts(rows_by_method)

    per_factor = []
    for fac in cfg["length_factors"]:
        R = {"levels": {}, "contrasts": {}}
        for b, bn in enumerate(names):
            L = max(1, int(round(fac * cfg["block_days"][bn] / dt)))
            st = stats_for(sums, rows, b, block_index(Tt, L, cfg["n_boot"], rng))
            for nm in rows:
                for k in ("r", "rho", "E", "nmse", "r-rho"):
                    R["levels"].setdefault(nm, {}).setdefault(bn, {})[k] = summarize(st[nm][k])
            for lab, a, bb in con:
                for k in ("r", "rho", "E", "nmse"):
                    R["contrasts"].setdefault(lab, {}).setdefault(bn, {})[k] = summarize(st[a][k], st[bb][k])
        Lc = max(1, int(round(fac * cfg["composite_block_days"] / dt)))
        cp = composite_for(sums, rows, scored, block_index(Ta, Lc, cfg["n_boot"], rng),
                           block_index(Tt, Lc, cfg["n_boot"], rng))
        for nm in rows:
            for k in ("RMSE", "NRMSE2", "BB-CE"):
                R["levels"].setdefault(nm, {}).setdefault("composite", {})[k] = summarize(cp[nm][k])
        for lab, a, bb in con:
            for k in ("RMSE", "NRMSE2", "BB-CE"):
                R["contrasts"].setdefault(lab, {}).setdefault("composite", {})[k] = summarize(cp[a][k], cp[bb][k])
                R["contrasts"][lab]["composite"][k + " rel"] = summarize(cp[a][k], cp[bb][k], rel=True)
        idx_b = block_index(Tt, Lc, cfg["n_boot"], rng)
        bud = budget_for(sums, rows, len(names), np.asarray(pi), idx_b)
        R["budget"] = {"rows": {nm: share_summary(bud[nm]) for nm in rows if nm in BUDGET_ROWS},
                       "contrasts": {lab: share_summary(bud[a] - bud[bb]) for lab, a, bb in con
                                     if lab in BUDGET_CONTRASTS}}
        per_factor.append(R)

    # Robust: the interval excludes zero at every block-length factor, and all layouts agree in sign.
    def mark(path_get):
        ss = [path_get(R) for R in per_factor]
        ok = all(s["ci"][0] > 0 or s["ci"][1] < 0 for s in ss) and ss[0]["sign_agree"]
        ss[0]["robust"] = bool(ok)
        ss[0]["ci_long_blocks"] = ss[-1]["ci"]
        return ss[0]

    base = per_factor[0]
    for nm in rows:
        for bn in base["levels"][nm]:
            for k in base["levels"][nm][bn]:
                mark(lambda R, nm=nm, bn=bn, k=k: R["levels"][nm][bn][k])
    for lab in base["contrasts"]:
        for bn in base["contrasts"][lab]:
            for k in base["contrasts"][lab][bn]:
                mark(lambda R, lab=lab, bn=bn, k=k: R["contrasts"][lab][bn][k])

    lines = ["value [95%% interval, block bootstrap over the test record] per-layout values; * robust "
             "(interval excludes 0 at block lengths x%s, and all layouts agree in sign)" % "/".join(
                 str(f) for f in cfg["length_factors"]),
             "block lengths (days): %s; composite %d" % (cfg["block_days"], cfg["composite_block_days"]), ""]
    lines.append("LEVELS (r - rho is the amplitude excess over the correlation; 0 for a conditional-mean estimator)")
    for nm in rows:
        lines.append(nm)
        for bn in names:
            L = base["levels"][nm][bn]
            lines.append("   %-13s r %s | rho %s | r-rho %s" % (bn, fmt(L["r"], 2), fmt(L["rho"], 2),
                                                                  fmt(L["r-rho"], 2)))
        L = base["levels"][nm]["composite"]
        lines.append("   composite     RMSE %s | NRMSE2 %s | BB-CE %s" % (fmt(L["RMSE"]), fmt(L["NRMSE2"], 4),
                                                                          fmt(L["BB-CE"])))
    lines.append("")
    lines.append("CONTRASTS (a - b)")
    for lab in base["contrasts"]:
        lines.append(lab)
        for bn in names:
            Cb = base["contrasts"][lab][bn]
            lines.append("   %-13s dr %s | drho %s | dE %s | dNMSE %s" % (bn, fmt(Cb["r"]), fmt(Cb["rho"]),
                                                                          fmt(Cb["E"]), fmt(Cb["nmse"])))
        Cc = base["contrasts"][lab]["composite"]
        lines.append("   composite     dRMSE %s | rel %s" % (fmt(Cc["RMSE"]), fmt(Cc["RMSE rel"])))
        lines.append("                 dNRMSE2 %s | rel %s" % (fmt(Cc["NRMSE2"], 4), fmt(Cc["NRMSE2 rel"])))
        lines.append("                 dBB-CE %s | rel %s" % (fmt(Cc["BB-CE"]), fmt(Cc["BB-CE rel"])))
    lines.append("")
    lines.append("ERROR BUDGET: share of each band in sum_b pi_b NMSE_b (rows) or in its change (contrasts); "
                 "value [95%% interval] at block-length factors %s" % "/".join(str(f) for f in cfg["length_factors"]))
    for kind in ("rows", "contrasts"):
        for lab in per_factor[0]["budget"][kind]:
            parts = []
            for b, bn in enumerate(names):
                v = [R["budget"][kind][lab][b] for R in per_factor]
                parts.append("%s %.2f %s" % (bn[:5], v[0]["value"],
                                             " ".join("[%.2f, %.2f]" % tuple(x["ci"]) for x in v)))
            lines.append("  %-32s %s" % (lab, " | ".join(parts)))
    (out / "sst_band_significance.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
