"""SHRED, DeepONet and the Senseiver on the GNSS stations, with the reference models and trainers adapted to the station layout (subclasses; reference/ is not edited).

DeepONet: the trunk is evaluated at the station coordinates (scaled to [0, 1]) and gives one basis per component, with a bias per component.
Senseiver: one sensor token per sensor station (the histories of its three components and the Fourier encoding of its coordinates scaled to [-1, 1]); the decoder is queried at every station and returns its three components.
SHRED is unchanged (gnss_models.fit_shred).
Channels are station-major (channel 3 s + c).
"""
import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import repo_common as C
import gnss_models as PM

C.use_reference()
import deeponet as DO
import senseiver as SV
from shred import SHREDDataset

DEVICE = PM.DEVICE
N_COMP = 3
LABELS = {"shred": "SHRED", "deeponet": "DeepONet", "senseiver": "Senseiver"}


def scaled_coords(lat, lon, lo, hi):
    """Station coordinates scaled to [lo, hi] per axis: (S, 2) as (lat, lon)."""
    c = np.stack([np.asarray(lat, float), np.asarray(lon, float)], 1)
    c = (c - c.min(0)) / np.maximum(c.max(0) - c.min(0), 1e-12)
    return lo + (hi - lo) * c


def senseiver_station_encoding(coords_pm1, bands, max_freq):
    """The Senseiver Fourier encoding at scattered coordinates in [-1, 1]: per axis, sin and cos of pi * x * linspace(1, max_freq / 2, bands)."""
    pos = torch.tensor(coords_pm1, dtype=torch.float32)
    enc = []
    grids = [pos[:, i:i + 1] * torch.linspace(1.0, max_freq / 2.0, bands)[None, :] for i in range(pos.shape[1])]
    enc.extend([torch.sin(math.pi * g) for g in grids])
    enc.extend([torch.cos(math.pi * g) for g in grids])
    return torch.cat(enc, dim=-1)


class GeoDeepONet(DO.DeepONet):
    """Reference DeepONet with the trunk at the station coordinates and one basis per component."""

    def __init__(self, n_sensor_channels, lags, coords01, branch_hidden, trunk_hidden, latent_dim, pe_num_frequencies,
                 pe_max_frequency, dropout):
        super().__init__(n_sensors=n_sensor_channels, lags=lags, H=1, W=1, branch_hidden=branch_hidden,
                         trunk_hidden=trunk_hidden, latent_dim=latent_dim, pe_num_frequencies=pe_num_frequencies,
                         pe_max_frequency=pe_max_frequency, dropout=dropout)
        last = self.trunk_net[-1]
        self.trunk_net[-1] = nn.Linear(last.in_features, latent_dim * N_COMP)
        self.coord_grid = torch.tensor(coords01, dtype=torch.float32)          # replaces the grid buffer
        self.bias = nn.Parameter(torch.zeros(N_COMP))
        self.n_st = len(coords01)

    def forward(self, sensor_history):
        z = self.encode(sensor_history)                                          # (b, p)
        t = self.trunk_net(self.pe(self.coord_grid)).view(self.n_st, N_COMP, self.latent_dim)
        out = torch.einsum("bp,scp->bsc", z, t) + self.bias                      # (b, S, 3)
        return out.reshape(out.shape[0], -1), z


class GeoSenseiver(SV.SenseiverModel):
    """Reference SenseiverModel with one token per sensor station, station coordinates as positions and a three-component output per station."""

    def __init__(self, n_sensor_stations, lags, station_pe, sensor_station_idx, arch):
        kw = dict(space_bands=arch["space_bands"], enc_preproc_ch=arch["enc_preproc_ch"],
                  num_latents=arch["num_latents"], enc_num_latent_ch=arch["latent_ch"], num_layers=arch["num_layers"],
                  num_cross_attention_heads=arch["num_cross_attention_heads"],
                  enc_num_self_attention_heads=arch["enc_num_self_attention_heads"],
                  num_self_attention_layers_per_block=arch["num_self_attention_layers_per_block"],
                  dropout=arch["attention_dropout"], dec_preproc_ch=arch["dec_preproc_ch"],
                  dec_num_latent_ch=arch["latent_ch"], dec_num_cross_attention_heads=arch["dec_num_cross_attention_heads"])
        super().__init__(n_sensors=n_sensor_stations, H=1, W=1, lags=lags * N_COMP, **kw)
        if station_pe.shape[1] != arch["space_bands"] * 4:
            raise ValueError("station encoding has %d channels, expected %d" % (station_pe.shape[1],
                                                                              arch["space_bands"] * 4))
        self.pos_encodings = station_pe                                          # replaces the grid encoding
        self.decoder = SV.SenseiverDecoder(ff_channels=station_pe.shape[1], preproc_ch=arch["dec_preproc_ch"],
                                           num_latent_channels=arch["latent_ch"], latent_size=1,
                                           num_output_channels=N_COMP,
                                           num_cross_attention_heads=arch["dec_num_cross_attention_heads"],
                                           dropout=arch["attention_dropout"])
        self.set_sensor_indices(np.asarray(sensor_station_idx))

    def decode_from_latent_matrix(self, z_matrix):
        out = self.decoder(z_matrix, self._prepare_query_coords(z_matrix.shape[0]))   # (b, S, 3)
        return out.reshape(out.shape[0], -1)

    def forward(self, sensor_history, sensor_indices=None):
        # (b, lags, 3 n) station-major channels -> (b, 3 lags, n): one token per station.
        b, L, p = sensor_history.shape
        x = sensor_history.view(b, L, p // N_COMP, N_COMP).permute(0, 3, 1, 2).reshape(b, N_COMP * L, p // N_COMP)
        return super().forward(x, sensor_indices)


def fit(kind, Xtr, Ytr, Xva, Yva, sens_ch, arch, tcfg, epochs, label, geo):
    """Train one backbone on (sensor history, field) pairs; returns a model with predict(X) in the target's units.
    geo: {"lat", "lon", "sensor_stations"} for DeepONet and the Senseiver.
    """
    if kind == "shred":
        return PM.fit_shred(Xtr, Ytr, Xva, Yva, sens_ch, arch, tcfg, epochs, label)
    ds_tr = SHREDDataset(Xtr, Ytr, sens_ch, fit_scaler=True)
    ds_va = SHREDDataset(Xva, Yva, sens_ch, scaler_sensor=ds_tr.scaler_sensor, scaler_state=ds_tr.scaler_state)
    tl = DataLoader(ds_tr, batch_size=int(tcfg["batch_size"]), shuffle=True)
    vl = DataLoader(ds_va, batch_size=512)
    lags = Xtr.shape[1]
    print("  %s: %d training windows, %d validation windows, batch %d, lr %.1e, epochs <= %d, patience %d"
          % (label, len(ds_tr), len(ds_va), tcfg["batch_size"], tcfg["lr"], epochs, tcfg["patience"]), flush=True)
    if kind == "deeponet":
        model = GeoDeepONet(Xtr.shape[2], lags, scaled_coords(geo["lat"], geo["lon"], 0.0, 1.0),
                            arch["branch_hidden"], arch["trunk_hidden"], arch["latent_dim"], arch["trunk_pe_freqs"],
                            arch["trunk_pe_max"], arch["dropout"])
        model = DO.train_deeponet_sim(model, tl, vl, DEVICE, epochs=int(epochs), lr=float(tcfg["lr"]),
                                      patience=int(tcfg["patience"]))
    elif kind == "senseiver":
        pe = senseiver_station_encoding(scaled_coords(geo["lat"], geo["lon"], -1.0, 1.0), arch["space_bands"],
                                        float(arch["senseiver_max_freq"]))
        model = GeoSenseiver(len(geo["sensor_stations"]), lags, pe, geo["sensor_stations"], arch)
        model = SV.train_senseiver_sim(model, np.asarray(geo["sensor_stations"]), tl, vl, DEVICE, epochs=int(epochs),
                                       lr=float(tcfg["lr"]), patience=int(tcfg["patience"]))
    else:
        raise ValueError("unknown backbone %r" % kind)
    return PM.FittedSHRED(model.to(DEVICE), ds_tr)
