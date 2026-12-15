"""The two synthetic test cases: records, their slow and fast components (used only to construct the stand-in predictions and the band cut), sensors and the evaluation filter banks."""
import numpy as np
from scipy.signal import welch
import systems as S
import msmetrics as M


def dominant_period(x, dt):
    """Period at the peak of f*P(f) (variance per log-frequency)."""
    f, P = welch(x - x.mean(0), fs=1 / dt, nperseg=min(1024, x.shape[0] // 2), axis=0)
    P = P.sum(1); P[0] = 0
    return float(1 / f[np.argmax(f * P)])


class Case:
    def __init__(self, key, name, x, slow, fast, dt, sensors):
        self.key, self.name, self.x, self.slow, self.fast, self.dt = key, name, x, slow, fast, dt
        self.sensors = np.asarray(sensors)
        self.T_slow = dominant_period(slow, dt)
        self.T_fast = dominant_period(fast, dt)
        self.f_cut = float(np.sqrt(1 / (self.T_slow * self.T_fast)))
        # Two-band filter: cut between the two dominant periods.
        self.filt = M.BandFilter([self.f_cut], dt, names=["slow", "fast"])
        # Octave bank over the range the record resolves.
        f_lo, f_hi = M.resolved_range(x[:, self.sensors], dt)
        self.f_lo, self.f_hi = f_lo, f_hi
        self.filt_oct = M.octave_filter(f_lo, f_hi, dt)


def dfhn_heldout_sensors(n=5, seed=0):
    """Five held-out channels, drawn (seeded) from the channels not in DF_SENSORS."""
    pool = np.setdiff1d(np.arange(40), S.DF_SENSORS)
    return np.sort(np.random.default_rng(seed).choice(pool, n, replace=False))


def build_dfhn():
    d = S.dfhn_dataset()
    k0 = int(50 / d["dt"])                        # drop the first 50 time units
    return Case("dfhn", "Duffing–FHN", d["x"][k0:], d["fm"][k0:], d["sm"][k0:], d["dt"], dfhn_heldout_sensors())


def l96_sensors(n=16, seed=0):
    return np.sort(np.random.default_rng(seed).choice(S.L96_NSITE, n, replace=False))


def l96_run(hs=1.0, hf=1.0, T=60.0, seed=0, spin=10.0):
    hsA, hfA = np.array([[hs]]), np.array([[hf]])
    X0, Y0 = S.l96_spinup(1, hsA, hfA, T=spin, seed=seed)
    Xr, Yr = S.l96_integrate(X0, Y0, int(T / S.L96_DT), hs=hsA, hf=hfA)
    return Xr[:, 0], Yr[:, 0]


def build_l96(hs=1.0, hf=1.0, T=60.0, seed=0):
    X, Y = l96_run(hs, hf, T, seed)
    u, sl, fa = S.l96_field(X, Y)
    return Case("l96", "Two-scale Lorenz-96", u, sl, fa, S.L96_DT * S.L96_REC, l96_sensors())
