"""Scores of the GNSS reconstructions on the test record: per-band scores, BB-CE, RMSE, spectra and the formal-noise check.

Band and aggregate scores use the held-out stations, each channel divided by its training standard deviation ("all"); "N", "E", "U" pool one component in mm.
"""
import numpy as np
from scipy.signal import csd, welch

import repo_common as C
import gnss_data as D

C.use_reference()
import msmetrics as M

GROUPS = ("all", "N", "E", "U")


def concordance_error(sk):
    return np.asarray(sk["nmse"]) / (1.0 + np.asarray(sk["r"]) ** 2 + np.asarray(sk["bias2"]))


def band_key(name):
    return name.replace(" ", "").replace("<", "lt")


class Evaluator:
    def __init__(self, data, ecfg, sensor_ch, test_tids):
        self.cfg, self.data, self.dt = ecfg, data, data["dt"]
        P = data["P"]
        self.sens = np.asarray(sensor_ch)
        self.held = np.setdiff1d(np.arange(P), self.sens)
        self.tids = np.asarray(test_tids)
        self.y = data["y"][self.tids]
        tr = data["split"] == 0
        self.std = data["y"][tr].std(0)
        n_test = len(self.tids)
        self.f_lo = ecfg["n_cycles"] / (n_test * self.dt)
        _, self.f_hi = M.resolved_range(data["y"][tr] / self.std, self.dt, ecfg["n_cycles"], ecfg["noise_floor"])
        periods = list(ecfg["band_periods_days"])
        if 1.0 / periods[0] <= self.f_lo:
            raise ValueError("longest band period %.0f d is not resolved by the test record (1/f_lo = %.0f d)"
                             % (periods[0], 1 / self.f_lo))
        names = list(ecfg["band_names"])
        self.phys = M.BandFilter([self.f_lo] + [1.0 / p for p in periods], self.dt,
                                 width_oct=ecfg["transition_octaves"], names=names, scored=list(range(1, len(names))))
        self.bb = [names.index(b) for b in ecfg["bbce_bands"]]
        self.trim = lambda a: M.trim(a, frac=ecfg["trim_frac"], axis=-2)
        self.cols = {"all": self.held}
        for c, nm in enumerate(D.COMPONENTS):
            self.cols[nm] = self.held[data["comp"][self.held] == c]
        self._yb = {g: self.trim(self.phys.split(self._g(self.y, g))) for g in GROUPS}
        self.energy_share = {g: v.var(1).sum(1) / v.var(1).sum(1).sum() for g, v in self._yb.items()}

    def _g(self, x, g):
        """Group g of a (N, P) array: standardized for "all", mm otherwise."""
        x = np.asarray(x, float)[:, self.cols[g]]
        return x / self.std[self.cols[g]] if g == "all" else x

    def noise_check(self):
        """Per component and band: variance of white noise with the formal daily uncertainties, as a fraction of the band's variance."""
        f = np.linspace(0, 0.5 / self.dt, 4001)
        W = self.phys.weights(f)
        frac = (0.5 * (W[:, 1:] + W[:, :-1]) * np.diff(f)).sum(1) / (0.5 / self.dt)        # share of white noise in each band
        out = {}
        for c, nm in enumerate(D.COMPONENTS):
            cols = self.cols[nm]
            s2 = np.nanmean(np.where(self.data["observed"][self.tids][:, cols], self.data["sigma"][self.tids][:, cols],
                                     np.nan) ** 2, 0)
            var = self._yb[nm].var(1)                            # (B, C) band variance per channel (mm^2)
            out[nm] = (frac[:, None] * s2[None, :]).sum(1) / np.maximum(var.sum(1), 1e-30)
        return out

    def _bands(self, g, pred):
        sk = M.band_skill(self._yb[g], self.trim(self.phys.split(self._g(pred, g))))
        ce = concordance_error(sk)
        return {"names": list(self.phys.names), "r": sk["r"], "rho": sk["rho"], "nmse": sk["nmse"],
                "bias2": sk["bias2"], "ce": ce, "energy_share": self.energy_share[g],
                "bb_ce": float(np.mean(ce[self.bb]))}

    def score(self, pred):
        p = np.asarray(pred, float)
        e = p - self.y
        out = {"rmse_mm": float(np.sqrt(np.mean(e[:, self.held] ** 2))),
               "rmse_sensor_mm": float(np.sqrt(np.mean(e[:, self.sens] ** 2)))}
        bands = self._bands("all", p)
        out["bb_ce_all"] = bands["bb_ce"]
        for b in self.phys.scored:
            for k in ("r", "rho", "ce"):
                out["%s_%s_all" % (k, band_key(self.phys.names[b]))] = float(bands[k][b])
        return out, {"all": bands}

    def spectra(self, pred, g="all", nperseg=512):
        y = self._g(self.y, g)
        p = self._g(pred, g)
        y, p = y - y.mean(0), p - p.mean(0)
        nps = min(nperseg, y.shape[0] // 2)
        f, Pyy = welch(y, fs=1 / self.dt, nperseg=nps, axis=0)
        _, Ppp = welch(p, fs=1 / self.dt, nperseg=nps, axis=0)
        _, Pyp = csd(y, p, fs=1 / self.dt, nperseg=nps, axis=0)
        Syy, Spp, Syp = Pyy.sum(1), Ppp.sum(1), Pyp.sum(1)
        k = f > 0
        n = y.shape[1]
        return {"f": f[k], "fP_truth": (f * Syy)[k] / n, "fP_pred": (f * Spp)[k] / n,
                "coherence": (np.abs(Syp) ** 2 / np.maximum(Syy * Spp, 1e-30))[k]}

    def band_series(self, x, bands):
        """Sum of the listed physical bands of x (N, C) over the whole test record (untrimmed)."""
        parts = self.phys.split(np.asarray(x, float))
        return sum(parts[self.phys.names.index(b)] for b in bands)
