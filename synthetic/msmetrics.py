"""Scale-resolved scores, used by the synthetic, SST and GNSS experiments; signals are arrays (time, channels).

BandFilter, octave_filter: zero-phase filter banks whose band signals sum to the input.
resolved_range: f_lo (n_cycles per record) and f_hi (noise floor).
band_skill, skill: per-band r, rho, NMSE and bias^2, pooled over channels.
horizon, ssim_temporal, scorecard: skill horizon, SSIM along time, and the per-band scores of one forecast.
"""
import numpy as np
from scipy.signal import welch


# Filter banks
class BandFilter:
    """Zero-phase FFT filter bank with raised-cosine transitions in log2-frequency.

    edges: ascending cut frequencies e_1 < ... < e_N; bands B_0 = [0, e_1], B_i = [e_i, e_{i+1}], B_N = [e_N, Nyquist].
    The weights sum to 1 at every frequency; transition half-width `width_oct` octaves around each edge.
    scored: indices of the bands in band-balanced averages (default: all).
    """

    def __init__(self, edges, dt, width_oct=0.25, names=None, scored=None):
        self.edges = np.atleast_1d(np.asarray(edges, float))
        self.dt = dt
        self.w = width_oct
        self.B = len(self.edges) + 1
        self.names = names or [f"b{i}" for i in range(self.B)]
        self.scored = list(range(self.B)) if scored is None else list(scored)

    def weights(self, f):
        lf = np.log2(np.maximum(f, 1e-300))
        below = []
        for e in self.edges:
            x = np.clip((lf - np.log2(e)) / self.w, -1, 1)
            lo = 0.5 * (1 - np.sin(np.pi / 2 * x))
            lo[f == 0] = 1.0
            below.append(lo)
        W, prev = [], np.zeros_like(f)
        for lo in below:
            W.append(lo - prev); prev = lo
        W.append(1.0 - prev)
        return np.array(W)

    def split(self, x):
        """x: (T,) or (T, C) -> (B, T, C), with reflect padding."""
        x = np.asarray(x, float)
        x = x[:, None] if x.ndim == 1 else x
        T = x.shape[0]
        pad = min(T - 1, T // 4)
        xp = np.concatenate([x[pad:0:-1], x, x[-2:-pad - 2:-1]], axis=0)
        f = np.fft.rfftfreq(xp.shape[0], self.dt)
        X = np.fft.rfft(xp, axis=0)
        W = self.weights(f)
        return np.array([np.fft.irfft(X * W[b][:, None], n=xp.shape[0], axis=0)[pad:pad + T]
                         for b in range(self.B)])


def resolved_range(y, dt, n_cycles=5, floor=1e-3):
    """Frequency range a record supports: f_lo = n_cycles / record length; f_hi = highest frequency at which the channel-summed f*P(f) exceeds `floor` x its maximum, capped at Nyquist."""
    T = y.shape[0] * dt
    f, P = welch(y - y.mean(0), fs=1 / dt, nperseg=min(1024, y.shape[0] // 4), axis=0)
    fp = f * P.sum(1)
    ok = np.where(fp > floor * fp.max())[0]
    return n_cycles / T, float(min(f[ok[-1]], 0.5 / dt))


def octave_filter(f_lo, f_hi, dt, width_oct=0.25):
    """Octave bank between f_lo and f_hi; the bands below f_lo and above f_hi are kept but not scored."""
    n = max(1, int(np.floor(np.log2(f_hi / f_lo))))
    edges = f_lo * 2.0 ** np.arange(n + 1)
    names = ["<lo"] + [f"oct{i + 1}" for i in range(n)] + [">hi"]
    return BandFilter(edges, dt, width_oct=width_oct, names=names, scored=list(range(1, n + 1)))


def trim(a, frac=0.05, axis=-2):
    """Discard a fraction of samples at both ends (filter edge effects)."""
    n = a.shape[axis]; k = int(frac * n)
    sl = [slice(None)] * a.ndim; sl[axis] = slice(k, n - k)
    return a[tuple(sl)]


# Scores
def band_skill(yb, yhb):
    """Per-band scores of a prediction, pooled over channels; yb, yhb: (B, T, C) band signals of truth and prediction.
    r_b = sqrt(var^_b / var_b), rho_b = cov_b / sqrt(var_b var^_b), bias2_b = sum_c (mean y^_bc - mean y_bc)^2 / var_b, NMSE_b = sum_c mean_t (y^_bc - y_bc)^2 / var_b.
    """
    mu, muh = yb.mean(1), yhb.mean(1)
    var, varh = yb.var(1).sum(1), yhb.var(1).sum(1)
    cov = ((yb - mu[:, None]) * (yhb - muh[:, None])).mean(1).sum(1)
    r = np.sqrt(varh / np.maximum(var, 1e-30))
    rho = np.where(varh > 1e-24 * np.maximum(var, 1e-30), cov / np.sqrt(np.maximum(var * varh, 1e-60)), 0.0)
    bias2 = ((muh - mu) ** 2).sum(1) / np.maximum(var, 1e-30)
    nmse = ((yhb - yb) ** 2).mean(1).sum(1) / np.maximum(var, 1e-30)
    ident = float(np.abs(nmse - (bias2 + (1 - r) ** 2 + 2 * r * (1 - rho))).max())
    return dict(r=r, rho=rho, bias2=bias2, nmse=nmse, var=var, identity_err=ident)


def skill(y, yhat, filt):
    """Filter, trim and score; returns the band_skill dict and the energy shares."""
    sk = band_skill(trim(filt.split(y)), trim(filt.split(yhat)))
    sk["energy_share"] = sk["var"] / sk["var"].sum()
    return sk


def horizon(leads, rho_curve, thresh=0.5):
    """Skill horizon: first lead at which rho falls below `thresh` (log-linear interpolation); returns (horizon, censored)."""
    L = np.asarray(leads, float); r = np.asarray(rho_curve, float)
    if r[0] < thresh:
        return float(L[0] * max(r[0], 0) / thresh), False
    for i in range(1, len(L)):
        if r[i] < thresh:
            fr = (r[i - 1] - thresh) / max(r[i - 1] - r[i], 1e-12)
            return float(np.exp(np.log(L[i - 1]) + fr * (np.log(L[i]) - np.log(L[i - 1])))), False
    return float(L[-1]), True


def ssim_temporal(y, yhat, win=7):
    """Mean over channels of the 1-D SSIM along time."""
    from skimage.metrics import structural_similarity
    return float(np.mean([structural_similarity(y[:, c], yhat[:, c], win_size=win,
                                                data_range=float(np.ptp(y[:, c])) or 1.0)
                          for c in range(y.shape[1])]))


def scorecard(y, yhat, filt_phys, filt_oct):
    """Per-band r, rho and NMSE of one prediction (physical bands and scored octaves)."""
    sp, so = skill(y, yhat, filt_phys), skill(y, yhat, filt_oct)
    out = {}
    for b, nm in enumerate(filt_phys.names):
        out[f"r_{nm}"], out[f"rho_{nm}"], out[f"nmse_{nm}"] = float(sp["r"][b]), float(sp["rho"][b]), float(sp["nmse"][b])
    out["nmse_oct"] = so["nmse"][filt_oct.scored].tolist()
    out["r_oct"] = so["r"][filt_oct.scored].tolist()
    out["rho_oct"] = so["rho"][filt_oct.scored].tolist()
    return out
