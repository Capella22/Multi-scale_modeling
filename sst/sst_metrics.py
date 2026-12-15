"""Scores of the SST reconstructions on the test record: per-band scores, BB-CE (physical and octave banks), RMSE and SSIM.

Band and aggregate scores use the held-out cells; the error at the sensor cells is reported separately.
"""
import numpy as np
from scipy.signal import csd, welch

import repo_common as C

C.use_reference()
import msmetrics as M


def concordance_error(sk):
    return np.asarray(sk["nmse"]) / (1.0 + np.asarray(sk["r"]) ** 2 + np.asarray(sk["bias2"]))


class Evaluator:
    """Evaluation set-up of one sensor layout; `score` is applied to every model."""

    def __init__(self, data, ecfg, sensor_idx, test_tid):
        self.cfg = ecfg
        self.H, self.W, self.dt = data["H"], data["W"], data["dt"]
        P = self.H * self.W
        self.sens = np.asarray(sensor_idx)
        self.held = np.setdiff1d(np.arange(P), self.sens)
        flat = data["field"].reshape(data["field"].shape[0], -1)
        self.y = flat[test_tid]
        self.f_lo = ecfg["n_cycles"] / (self.y.shape[0] * self.dt)
        periods = list(ecfg["band_periods_days"])
        if 1.0 / periods[0] <= self.f_lo:
            raise ValueError("longest band period %.0f d is not resolved by the test record (1/f_lo = %.0f d)"
                             % (periods[0], 1 / self.f_lo))
        edges = [self.f_lo] + [1.0 / p for p in periods]
        names = list(ecfg["band_names"])
        self.phys = M.BandFilter(edges, self.dt, width_oct=ecfg["transition_octaves"], names=names,
                                 scored=list(range(1, len(names))))
        _, self.f_hi = M.resolved_range(flat[data["split"] == 0], self.dt, ecfg["n_cycles"], ecfg["noise_floor"])
        self.oct = M.octave_filter(self.f_lo, self.f_hi, self.dt, width_oct=ecfg["transition_octaves"])
        self.tiw = names.index(ecfg["tiw_band"])
        self.trim = lambda a: M.trim(a, frac=ecfg["trim_frac"], axis=-2)
        self._yb = self.trim(self.phys.split(self.y[:, self.held]))
        self._yb_oct = self.trim(self.oct.split(self.y[:, self.held]))
        self.energy_share = self._yb.var(1).sum(1) / self._yb.var(1).sum(1).sum()

    def band_bounds_days(self):
        return [np.inf] + [1 / e for e in self.phys.edges] + [2 * self.dt]

    def band_series(self, x, b):
        """Band b of x (N, P) over the whole record (untrimmed)."""
        x = np.asarray(x, float)
        T = x.shape[0]
        pad = min(T - 1, T // 4)
        xp = np.concatenate([x[pad:0:-1], x, x[-2:-pad - 2:-1]], axis=0)
        f = np.fft.rfftfreq(xp.shape[0], self.phys.dt)
        w = self.phys.weights(f)[b]
        return np.fft.irfft(np.fft.rfft(xp, axis=0) * w[:, None], n=xp.shape[0], axis=0)[pad:pad + T]

    def score(self, pred):
        """pred: (N_test, P) deg C; returns the scalar scores and the per-band arrays."""
        y, p = self.y, np.asarray(pred, float)
        e = p[:, self.held] - y[:, self.held]
        sk = M.band_skill(self._yb, self.trim(self.phys.split(p[:, self.held])))
        ce = concordance_error(sk)
        sc = self.phys.scored
        bands = {"names": list(self.phys.names), "scored": list(sc), "r": sk["r"], "rho": sk["rho"],
                 "nmse": sk["nmse"], "bias2": sk["bias2"], "ce": ce, "energy_share": self.energy_share}
        out = {"rmse_C": float(np.sqrt(np.mean(e ** 2))),
               "rmse_sensor_C": float(np.sqrt(np.mean((p[:, self.sens] - y[:, self.sens]) ** 2))),
               "ssim": self.ssim(p), "bb_ce_phys": float(np.mean(ce[sc]))}
        ce_oct = concordance_error(M.band_skill(self._yb_oct, self.trim(self.oct.split(p[:, self.held]))))
        out["bb_ce_oct"] = float(np.mean(ce_oct[self.oct.scored]))
        for b, nm in enumerate(self.phys.names):
            for k in ("r", "rho", "nmse", "ce"):
                out["%s_%s" % (k, nm)] = float(bands[k][b])
        return out, bands

    def ssim(self, p):
        from skimage.metrics import structural_similarity as ssim
        vals = []
        for i in range(self.y.shape[0]):
            t2, p2 = self.y[i].reshape(self.H, self.W), p[i].reshape(self.H, self.W)
            vals.append(ssim(t2, p2, data_range=max(t2.max() - t2.min(), 1e-8), win_size=self.cfg["ssim_win"]))
        return float(np.mean(vals))

    # Spectra
    def spectra(self, pred, nperseg=384):
        """Channel-pooled spectra over the held-out cells: f*P(f) of truth and prediction, and the squared coherence."""
        y = self.y[:, self.held] - self.y[:, self.held].mean(0)
        p = np.asarray(pred, float)[:, self.held]
        p = p - p.mean(0)
        nps = min(nperseg, y.shape[0] // 2)
        f, Pyy = welch(y, fs=1 / self.dt, nperseg=nps, axis=0)
        _, Ppp = welch(p, fs=1 / self.dt, nperseg=nps, axis=0)
        _, Pyp = csd(y, p, fs=1 / self.dt, nperseg=nps, axis=0)
        Syy, Spp, Syp = Pyy.sum(1), Ppp.sum(1), Pyp.sum(1)
        coh = np.abs(Syp) ** 2 / np.maximum(Syy * Spp, 1e-30)
        k = f > 0
        return {"f": f[k], "fP_truth": (f * Syy)[k] / len(self.held), "fP_pred": (f * Spp)[k] / len(self.held),
                "coherence": coh[k]}
