"""Helpers of the synthetic figure scripts: output folders, plot style, NRMSE, SSIM, per-band scores and BB-CE."""
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import welch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import msmetrics as M

# Style
INK2, MUTED = "#444444", "#8a8a8a"
C_SLOW, C_FAST = "#2a78d6", "#eb6834"                     # band colours
C_PRED = ["#2a78d6", "#1baf7a", "#eb6834", "#7a5fd6", "#e0a100"]   # predictions
C_TRUTH = "#111111"
SLOW_FILL, FAST_FILL = "#dbe8f8", "#fbe3d6"
plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.6, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": False, "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.2, "axes.titleweight": "normal",
    "axes.labelsize": 7, "xtick.labelsize": 6.2, "ytick.labelsize": 6.2,
    "legend.frameon": False, "legend.fontsize": 6.2, "lines.linewidth": 0.9,
    "mathtext.fontset": "dejavusans"})


OUT = Path(__file__).resolve().parents[1] / "outputs" / "synthetic"
FIG = OUT / "figures"


def out_dirs():
    FIG.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    """Write figures/<name>.png and .pdf under OUT."""
    for ext, kw in ((".png", {"dpi": 300}), (".pdf", {})):
        fig.savefig(FIG / (name + ext), bbox_inches="tight", pad_inches=0.02, **kw)
    plt.close(fig)
    print("wrote", FIG / (name + ".png/.pdf"))


def panel_label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")


# Metrics
def rel_err(y, yh):
    """NRMSE: ||yh - y|| / ||y - mean_t(y)|| over all channels and the trimmed times."""
    y, yh = M.trim(np.asarray(y, float), axis=0), M.trim(np.asarray(yh, float), axis=0)
    return float(np.linalg.norm(yh - y) / np.linalg.norm(y - y.mean(0)))


def _ssim_map_1d(a, b, axis, win=7, data_range=None, mode="wrap"):
    """SSIM index map along one axis (skimage defaults: uniform window, K1 = 0.01, K2 = 0.03, sample covariance)."""
    L = data_range
    C1, C2 = (0.01 * L) ** 2, (0.03 * L) ** 2
    f = lambda z: uniform_filter1d(z, win, axis=axis, mode=mode)
    cov_norm = win / (win - 1.0)
    ua, ub = f(a), f(b)
    vaa = cov_norm * (f(a * a) - ua * ua)
    vbb = cov_norm * (f(b * b) - ub * ub)
    vab = cov_norm * (f(a * b) - ua * ub)
    return ((2 * ua * ub + C1) * (2 * vab + C2)) / ((ua ** 2 + ub ** 2 + C1) * (vaa + vbb + C2))


def ssim_space(y, yh, win=7):
    """Mean SSIM along the spatial axis of each snapshot (periodic ring); data range = peak-to-peak of the truth."""
    y, yh = M.trim(np.asarray(y, float), axis=0), M.trim(np.asarray(yh, float), axis=0)
    return float(_ssim_map_1d(y, yh, axis=1, win=win, data_range=float(np.ptp(y)), mode="wrap").mean())


def ssim_spacetime(y, yh, win=7):
    """SSIM of the (time x space) image (skimage)."""
    from skimage.metrics import structural_similarity
    y, yh = M.trim(np.asarray(y, float), axis=0), M.trim(np.asarray(yh, float), axis=0)
    return float(structural_similarity(y, yh, win_size=win, data_range=float(np.ptp(y))))


def band_scores(y, yh, filt2, filt_oct):
    """Two-band r, rho, NMSE and concordance error, and the octave BB-CE."""
    s2 = M.skill(y, yh, filt2)
    so = M.skill(y, yh, filt_oct)
    ce2 = concordance_error(s2)
    return dict(r_slow=float(s2["r"][0]), rho_slow=float(s2["rho"][0]), nmse_slow=float(s2["nmse"][0]),
                r_fast=float(s2["r"][1]), rho_fast=float(s2["rho"][1]), nmse_fast=float(s2["nmse"][1]),
                ce_slow=float(ce2[0]), ce_fast=float(ce2[1]),
                bb_ce=bb_ce(so, filt_oct.scored),
                w_slow=float(s2["energy_share"][0]), w_fast=float(s2["energy_share"][1]))


def concordance_error(sk):
    """Per-band concordance error E_b = NMSE_b / (1 + r_b^2 + bias2_b) from a band_skill/skill dict."""
    return np.asarray(sk["nmse"]) / (1.0 + np.asarray(sk["r"]) ** 2 + np.asarray(sk["bias2"]))


def bb_ce(sk, scored):
    """BB-CE: unweighted mean of E_b over the scored bands."""
    return float(np.mean(concordance_error(sk)[scored]))


def ce_from_scores(nmse, r, rho):
    """E_b from stored (NMSE_b, r_b, rho_b), with the bias recovered from the NMSE identity."""
    nmse, r, rho = map(np.asarray, (nmse, r, rho))
    bias2 = np.maximum(nmse - (1 - r) ** 2 - 2 * r * (1 - rho), 0.0)
    return nmse / (1.0 + r ** 2 + bias2)


def psd(x, dt, nperseg=512):
    f, P = welch(x - x.mean(0), fs=1 / dt, nperseg=min(nperseg, x.shape[0] // 4), axis=0)
    return f[1:], P[1:].mean(-1) if P.ndim > 1 else P[1:]


def hilbert_phase_shift(x, phi, axis=0):
    """Rotate the phase of every Fourier component by phi, keeping the amplitude spectrum."""
    from scipy.signal import hilbert
    return np.real(hilbert(x, axis=axis) * np.exp(-1j * phi))
