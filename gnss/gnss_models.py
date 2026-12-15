"""SHRED on the GNSS data (the reference model and trainer, with SHREDDataset's scalers) and the closed-form ridge map used for A e + c in stage 2."""
import numpy as np
import torch
from torch.utils.data import DataLoader

import repo_common as C

C.use_reference()
from shred import SHRED, SHREDDataset, get_device, train_shred

DEVICE = get_device()


class FittedSHRED:
    def __init__(self, model, ds_train):
        self.model = model
        self.scaler_sensor, self.scaler_state = ds_train.scaler_sensor, ds_train.scaler_state

    def predict(self, X, batch=512):
        n, L, p = X.shape
        xs = self.scaler_sensor.transform(X.reshape(-1, p)).reshape(n, L, p)
        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, n, batch):
                xb = torch.tensor(xs[i:i + batch], dtype=torch.float32, device=DEVICE)
                out.append(self.model(xb)[0].cpu().numpy())
        return self.scaler_state.inverse_transform(np.concatenate(out).astype(np.float64))


def fit_shred(Xtr, Ytr, Xva, Yva, sens, arch, tcfg, epochs, label):
    """The reference SHRED and train_shred on (sensor history, field) pairs; returns FittedSHRED."""
    ds_tr = SHREDDataset(Xtr, Ytr, sens, fit_scaler=True)
    ds_va = SHREDDataset(Xva, Yva, sens, scaler_sensor=ds_tr.scaler_sensor, scaler_state=ds_tr.scaler_state)
    model = SHRED(Xtr.shape[2], Xtr.shape[1], arch["hidden_size"], Ytr.shape[1], num_layers=arch["num_lstm_layers"],
                  decoder_layers=list(arch["decoder_layers"]), dropout=arch["dropout"]).to(DEVICE)
    tl = DataLoader(ds_tr, batch_size=int(tcfg["batch_size"]), shuffle=True)
    vl = DataLoader(ds_va, batch_size=512)
    print("  %s: %d training windows, %d validation windows, batch %d, lr %.1e, epochs <= %d, patience %d"
          % (label, len(ds_tr), len(ds_va), tcfg["batch_size"], tcfg["lr"], epochs, tcfg["patience"]), flush=True)
    model = train_shred(model, tl, vl, epochs=int(epochs), lr=float(tcfg["lr"]), patience=int(tcfg["patience"]))
    return FittedSHRED(model.to(DEVICE), ds_tr)


class Linear:
    """Ridge map from the current sensor values to the field, in closed form; alpha is relative to the mean diagonal of the feature Gram matrix."""

    def __init__(self, alpha):
        self.alpha = float(alpha)

    def _feat(self, X):
        return np.asarray(X, float)[:, -1, :]

    def fit(self, X, Y):
        F = self._feat(X)
        self.mx, self.my = F.mean(0), np.asarray(Y, float).mean(0)
        Fc = F - self.mx
        G = Fc.T @ Fc
        lam = self.alpha * np.trace(G) / G.shape[0]
        self.W = np.linalg.solve(G + lam * np.eye(G.shape[0]), Fc.T @ (np.asarray(Y, float) - self.my))
        return self

    def predict(self, X):
        return (self._feat(X) - self.mx) @ self.W + self.my
