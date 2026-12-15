"""The two synthetic systems: the coupled Duffing-FHN system and the modified two-scale Lorenz-96 system.

Duffing-FHN, state z = (v, w, s, u):
    FHN (slow)      dv = v - v^3/3 - w + I0 + k_up * s,   dw = (v + a - b w) / tau_med
    Duffing (fast)  ds = u,   du = (-2 eta u - s - eps s^3) / tau_d + k_down * v
observed through advanced-delay tiling and a fixed random orthogonal mixing Q (40 channels).

Two-scale Lorenz-96 with separate couplings h_s, h_f and fast forcing F_y:
    dX_k = (X_{k+1} - X_{k-2}) X_{k-1} - X_k + F - h_s (c/b) sum_j (Y_jk - Ybar0)
    dY_j = -c b Y_{j+1}(Y_{j+2} - Y_{j-1}) - c Y_j + (c/b) F_y + h_f (c/b) X_k(j)
"""
import numpy as np
import scipy.stats
from scipy.integrate import solve_ivp

# Duffing-FHN
DF = dict(tau_med=13.0, tau_d=35.0, a=0.7, b=0.8, I0=0.65, eta=0.0, eps=1.0)
DF_BASE = dict(k_down=0.5, k_up=0.01)
DF_Z0 = np.array([0.0, 0.0, 0.0, 2.0])
DF_DT_DENSE = 0.01
DF_SUB = 25                                      # -> dt_obs = 0.25
DF_SHIFTS = np.round(np.linspace(0, 20.0, 10) / DF_DT_DENSE).astype(int)
DF_Q = scipy.stats.ortho_group.rvs(40, random_state=1)
DF_SENSORS = np.array([10, 28, 14, 2, 23])


def dfhn_observe(Z_dense):
    """Map a dense (dt = 0.01) state trajectory (n, 4) to the 40-channel field; returns the field, the FHN part and the Duffing part, each (n_obs, 40)."""
    ms = DF_SHIFTS[-1]
    nv = Z_dense.shape[0] - ms
    tile = lambda s: np.hstack([s[h:h + nv, :] for h in DF_SHIFTS])
    tl = np.hstack([tile(Z_dense[:, 0:2]), tile(Z_dense[:, 2:4])])[::DF_SUB]
    fm = tl[:, :20] @ DF_Q[:20, :]
    sm = tl[:, 20:] @ DF_Q[20:, :]
    return fm + sm, fm, sm


def dfhn_dataset(k_down=DF_BASE["k_down"], k_up=DF_BASE["k_up"]):
    """The Duffing-FHN record (Radau)."""
    ms = DF_SHIFTS[-1]
    tspan = (0.0, 800.0 + ms * DF_DT_DENSE)
    te = np.linspace(*tspan, 80001 + ms)
    p = DF

    def rhs(t, z):
        v, w, s, u = z
        I = p["I0"] + k_up * s
        return np.array([v - v ** 3 / 3 - w + I, (v + p["a"] - p["b"] * w) / p["tau_med"], u,
                         (-2 * p["eta"] * u - s - p["eps"] * s ** 3) / p["tau_d"] + k_down * v])
    sol = solve_ivp(rhs, tspan, DF_Z0, t_eval=te, method="Radau", rtol=1e-8, atol=1e-10)
    Z = sol.y.T
    x, fm, sm = dfhn_observe(Z)
    return dict(Z=Z, x=x, fm=fm, sm=sm, dt=DF_DT_DENSE * DF_SUB, dt_dense=DF_DT_DENSE,
                t=np.arange(x.shape[0]) * DF_DT_DENSE * DF_SUB)


# Modified two-scale Lorenz-96
L96 = dict(K=8, J=32, F=10.0, b=10.0, c=10.0, Fy=10.0, Ybar0=0.26, gamma=3.0)
L96_DT = 0.002
L96_REC = 5                     # record every 5 steps -> dt_obs = 0.01
L96_NSITE = L96["K"] * L96["J"]


def l96_rhs(X, Y, hs, hf, Xforce=None, upscale=None):
    """X: (M, K), Y: (M, K*J); hs, hf: (M, 1) or scalars.
    Xforce: optional replacement for X in the fast forcing (M, K); upscale: optional callable U(X) replacing the fast-to-slow term.
    """
    p = L96; K, J, c, b = p["K"], p["J"], p["c"], p["b"]
    M = X.shape[0]
    adv = (np.roll(X, -1, 1) - np.roll(X, 2, 1)) * np.roll(X, 1, 1)
    if upscale is None:
        coup = -hs * (c / b) * (Y.reshape(M, K, J) - p["Ybar0"]).sum(2)
    else:
        coup = upscale(X)
    dX = adv - X + p["F"] + coup
    Xs = X if Xforce is None else Xforce
    dY = (-c * b * np.roll(Y, -1, 1) * (np.roll(Y, -2, 1) - np.roll(Y, 1, 1)) - c * Y
          + (c / b) * p["Fy"] + hf * (c / b) * np.repeat(Xs, J, axis=1))
    return dX, dY


def l96_step(X, Y, dt, **kw):
    f = lambda X_, Y_: l96_rhs(X_, Y_, **kw)
    a1 = f(X, Y); a2 = f(X + dt / 2 * a1[0], Y + dt / 2 * a1[1])
    a3 = f(X + dt / 2 * a2[0], Y + dt / 2 * a2[1]); a4 = f(X + dt * a3[0], Y + dt * a3[1])
    return (X + dt / 6 * (a1[0] + 2 * a2[0] + 2 * a3[0] + a4[0]),
            Y + dt / 6 * (a1[1] + 2 * a2[1] + 2 * a3[1] + a4[1]))


def l96_integrate(X0, Y0, n_steps, record_every=L96_REC, dt=L96_DT, record_at=None, **kw):
    """Batched RK4; returns (Xrec, Yrec): (n_rec, M, K), (n_rec, M, K*J).
    record_at: optional sorted list of step indices to record (overrides record_every).
    """
    X, Y = np.array(X0, float), np.array(Y0, float)
    rx, ry = [], []
    rec_set = None if record_at is None else set(int(r) for r in record_at)
    if (rec_set is None) or (0 in rec_set):
        rx.append(X.copy()); ry.append(Y.copy())
    for n in range(1, n_steps + 1):
        X, Y = l96_step(X, Y, dt, **kw)
        if (rec_set is None and n % record_every == 0) or (rec_set is not None and n in rec_set):
            rx.append(X.copy()); ry.append(Y.copy())
    return np.array(rx), np.array(ry)


def l96_spinup(M, hs, hf, T=10.0, seed=0):
    rng = np.random.default_rng(seed)
    X0 = 2.0 + 2.0 * rng.standard_normal((M, L96["K"]))
    Y0 = 0.2 + 0.1 * rng.standard_normal((M, L96_NSITE))
    Xr, Yr = l96_integrate(X0, Y0, int(T / L96_DT), record_every=int(T / L96_DT), hs=hs, hf=hf)
    return Xr[-1], Yr[-1]


def l96_interp_slow(X):
    """Periodic Fourier interpolation of X (..., K) onto the K*J fine ring."""
    K, N = L96["K"], L96_NSITE
    C = np.fft.rfft(X, axis=-1)
    C[..., -1] *= 0.5                      # split the Nyquist coefficient
    Cp = np.zeros(X.shape[:-1] + (N // 2 + 1,), complex)
    Cp[..., :C.shape[-1]] = C
    out = np.fft.irfft(Cp, n=N, axis=-1) * (N / K)
    return out


def l96_field(X, Y):
    """Observation field on the fine ring, u = interp(X) + gamma * Y; returns (u, slow, fast)."""
    S = l96_interp_slow(X)
    Fc = L96["gamma"] * Y
    return S + Fc, S, Fc


def fit_l96_closure(X, Y, hs, order=3):
    """Deterministic polynomial closure U(X_k) for the upscale term, fitted by least squares on a truth record; returns callable U(X)."""
    p = L96
    M = X.shape[0]
    C = -hs * (p["c"] / p["b"]) * (Y.reshape(M, p["K"], p["J"]) - p["Ybar0"]).sum(2)
    coef = np.polyfit(X.ravel(), C.ravel(), order)
    return (lambda Xa: np.polyval(coef, Xa)), coef
