# © (or copyright) 2020. Triad National Security, LLC. All rights reserved.
# This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos
# National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S.
# Department of Energy/National Nuclear Security Administration. All rights in the program are
# reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear
# Security Administration. The Government is granted for itself and others acting on its behalf a
# nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare
# derivative works, distribute copies to the public, perform publicly and display publicly, and to permit
# others to do so.
#
# This program is open source under the BSD-3 License.
# Redistribution and use in source and binary forms, with or without modification, are permitted
# provided that the following conditions are met:
# 1. Redistributions of source code must retain the above copyright notice, this list of conditions and
# the following disclaimer.
#
# 2.Redistributions in binary form must reproduce the above copyright notice, this list of conditions
# and the following disclaimer in the documentation and/or other materials provided with the
# distribution.
#
# 3.Neither the name of the copyright holder nor the names of its contributors may be used to endorse
# or promote products derived from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
# IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
# OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
# WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
# OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
# ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""The Senseiver (Santos et al., Nat. Mach. Intell., 2023) and its trainer.

Encoder and decoder from the official repository, https://github.com/OrchardLANL/Senseiver, without the PyTorch Lightning wrapper.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Default architecture (the runners pass every value explicitly)
SPACE_BANDS = 32                       # Fourier positional encoding bands
ENC_PREPROC_CH = 64                    # encoder input preprocessing channels
NUM_LATENTS = 64                       # number of learned latent vectors
ENC_NUM_LATENT_CH = 64                 # encoder latent channels
NUM_LAYERS = 3                         # number of encoder cross-attn layers
NUM_CROSS_ATTENTION_HEADS = 4          # encoder cross-attention heads
ENC_NUM_SELF_ATTENTION_HEADS = 4       # encoder self-attention heads
NUM_SELF_ATTENTION_LAYERS_PER_BLOCK = 6  # self-attn layers per block
DROPOUT = 0.0                          # attention dropout

DEC_PREPROC_CH = 64                    # decoder preprocessing channels
DEC_NUM_LATENT_CH = 64                 # decoder latent channels
DEC_NUM_CROSS_ATTENTION_HEADS = 4      # decoder cross-attention heads



def senseiver_positional_encoder(image_shape, num_frequency_bands,
                                 max_frequencies=None):
    """Fourier positional encoding of the grid coordinates (repository positional.py)."""
    *spatial_shape, _ = image_shape
    coords = [torch.linspace(-1, 1, steps=s) for s in spatial_shape]
    pos = torch.stack(torch.meshgrid(*coords, indexing='ij'),
                      dim=len(spatial_shape))

    if max_frequencies is None:
        max_frequencies = pos.shape[:-1]

    frequency_grids = []
    for i, max_freq in enumerate(max_frequencies):
        freqs = torch.linspace(1.0, max_freq / 2.0, num_frequency_bands)
        frequency_grids.append(pos[..., i:i+1] * freqs[None, ...])

    encodings = []
    encodings.extend([torch.sin(math.pi * fg) for fg in frequency_grids])
    encodings.extend([torch.cos(math.pi * fg) for fg in frequency_grids])
    enc = torch.cat(encodings, dim=-1)
    # Flatten spatial dims: (H, W, C) → (H*W, C)
    enc = enc.reshape(-1, enc.shape[-1])
    return enc


# Attention modules (model.py)

class _Sequential(nn.Sequential):
    """Sequential that passes multiple args through modules."""
    def forward(self, *inputs):
        for module in self:
            if isinstance(inputs, tuple):
                inputs = module(*inputs)
            else:
                inputs = module(inputs)
        return inputs


def _mlp(num_channels):
    return _Sequential(
        nn.LayerNorm(num_channels),
        nn.Linear(num_channels, num_channels),
        nn.GELU(),
        nn.Linear(num_channels, num_channels),
    )


class _Residual(nn.Module):
    def __init__(self, module, dropout):
        super().__init__()
        self.module = module
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, *args, **kwargs):
        x = self.module(*args, **kwargs)
        return self.dropout(x) + args[0]


class _MultiHeadAttention(nn.Module):
    def __init__(self, num_q_channels, num_kv_channels, num_heads, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=num_q_channels, num_heads=num_heads,
            kdim=num_kv_channels, vdim=num_kv_channels,
            dropout=dropout, batch_first=True,
        )

    def forward(self, x_q, x_kv, pad_mask=None, attn_mask=None):
        return self.attention(x_q, x_kv, x_kv,
                              key_padding_mask=pad_mask,
                              attn_mask=attn_mask)[0]


class _CrossAttention(nn.Module):
    def __init__(self, num_q_channels, num_kv_channels, num_heads, dropout):
        super().__init__()
        self.q_norm = nn.LayerNorm(num_q_channels)
        self.kv_norm = nn.LayerNorm(num_kv_channels)
        self.attention = _MultiHeadAttention(
            num_q_channels, num_kv_channels, num_heads, dropout)

    def forward(self, x_q, x_kv, pad_mask=None, attn_mask=None):
        x_q = self.q_norm(x_q)
        x_kv = self.kv_norm(x_kv)
        return self.attention(x_q, x_kv, pad_mask=pad_mask, attn_mask=attn_mask)


class _SelfAttention(nn.Module):
    def __init__(self, num_channels, num_heads, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels)
        self.attention = _MultiHeadAttention(
            num_channels, num_channels, num_heads, dropout)

    def forward(self, x, pad_mask=None, attn_mask=None):
        x = self.norm(x)
        return self.attention(x, x, pad_mask=pad_mask, attn_mask=attn_mask)


def _cross_attention_layer(num_q_channels, num_kv_channels, num_heads, dropout):
    return _Sequential(
        _Residual(_CrossAttention(num_q_channels, num_kv_channels,
                                  num_heads, dropout), dropout),
        _Residual(_mlp(num_q_channels), dropout),
    )


def _self_attention_block(num_layers, num_channels, num_heads, dropout):
    layers = [_Sequential(
        _Residual(_SelfAttention(num_channels, num_heads, dropout), dropout),
        _Residual(_mlp(num_channels), dropout),
    ) for _ in range(num_layers)]
    return _Sequential(*layers)


# Encoder and decoder (model.py)

class SenseiverEncoder(nn.Module):
    """Perceiver IO encoder: cross-attention from the input to a learned latent array, then self-attention within it."""
    def __init__(self, input_ch, preproc_ch, num_latents, num_latent_channels,
                 num_layers=3, num_cross_attention_heads=4,
                 num_self_attention_heads=4,
                 num_self_attention_layers_per_block=6,
                 dropout=0.0):
        super().__init__()
        self.num_layers = num_layers

        if preproc_ch:
            self.preproc = nn.Linear(input_ch, preproc_ch)
        else:
            self.preproc = None
            preproc_ch = input_ch

        def create_layer():
            return _Sequential(
                _cross_attention_layer(
                    num_q_channels=num_latent_channels,
                    num_kv_channels=preproc_ch,
                    num_heads=num_cross_attention_heads,
                    dropout=dropout,
                ),
                _self_attention_block(
                    num_layers=num_self_attention_layers_per_block,
                    num_channels=num_latent_channels,
                    num_heads=num_self_attention_heads,
                    dropout=dropout,
                ),
            )

        self.layer_1 = create_layer()
        if num_layers > 1:
            self.layer_n = create_layer()

        self.latent = nn.Parameter(
            torch.empty(num_latents, num_latent_channels))
        self._init_parameters()

    def _init_parameters(self):
        with torch.no_grad():
            self.latent.normal_(0.0, 0.02).clamp_(-2.0, 2.0)

    def forward(self, x, pad_mask=None):
        b = x.shape[0]
        if self.preproc is not None:
            x = self.preproc(x)

        x_latent = self.latent.unsqueeze(0).expand(b, -1, -1)
        x_latent = self.layer_1(x_latent, x, pad_mask)
        for _ in range(self.num_layers - 1):
            x_latent = self.layer_n(x_latent, x, pad_mask)
        return x_latent


class SenseiverDecoder(nn.Module):
    """Perceiver IO decoder: cross-attention from the latent array to the query positions."""
    def __init__(self, ff_channels, preproc_ch, num_latent_channels,
                 latent_size, num_output_channels,
                 num_cross_attention_heads=4, dropout=0.0):
        super().__init__()
        q_chan = ff_channels + num_latent_channels
        if preproc_ch:
            q_in = preproc_ch
        else:
            q_in = q_chan

        self.postproc = nn.Linear(q_in, num_output_channels)

        if preproc_ch:
            self.preproc = nn.Linear(q_chan, preproc_ch)
        else:
            self.preproc = None

        self.cross_attention = _cross_attention_layer(
            num_q_channels=q_in, num_kv_channels=num_latent_channels,
            num_heads=num_cross_attention_heads, dropout=dropout,
        )

        self.output = nn.Parameter(
            torch.empty(latent_size, num_latent_channels))
        self._init_parameters()

    def _init_parameters(self):
        with torch.no_grad():
            self.output.normal_(0.0, 0.02).clamp_(-2.0, 2.0)

    def forward(self, x, coords):
        b = x.shape[0]
        output = self.output.unsqueeze(0).expand(b, -1, -1)
        output = output.repeat_interleave(coords.shape[1], dim=1)
        output = torch.cat([coords, output], dim=-1)

        if self.preproc is not None:
            output = self.preproc(output)

        output = self.cross_attention(output, x)
        return self.postproc(output)


class SenseiverModel(nn.Module):
    """Senseiver: positional encoding, encoder and decoder; sensor values (batch, n_sensors, lags) -> field (batch, H*W)."""

    def __init__(self, n_sensors, H, W, lags,
                 space_bands=SPACE_BANDS,
                 enc_preproc_ch=ENC_PREPROC_CH,
                 num_latents=NUM_LATENTS,
                 enc_num_latent_ch=ENC_NUM_LATENT_CH,
                 num_layers=NUM_LAYERS,
                 num_cross_attention_heads=NUM_CROSS_ATTENTION_HEADS,
                 enc_num_self_attention_heads=ENC_NUM_SELF_ATTENTION_HEADS,
                 num_self_attention_layers_per_block=NUM_SELF_ATTENTION_LAYERS_PER_BLOCK,
                 dropout=DROPOUT,
                 dec_preproc_ch=DEC_PREPROC_CH,
                 dec_num_latent_ch=DEC_NUM_LATENT_CH,
                 dec_num_cross_attention_heads=DEC_NUM_CROSS_ATTENTION_HEADS):
        super().__init__()
        self.H, self.W = H, W
        self.state_dim = H * W
        self.n_sensors = n_sensors
        self.lags = lags
        self.num_latents = num_latents
        self.enc_num_latent_ch = enc_num_latent_ch
        self.latent_dim = num_latents * enc_num_latent_ch

        # Positional encoding
        image_shape = (H, W, 1)  # Senseiver expects (*spatial, channels)
        pe_all = senseiver_positional_encoder(image_shape, space_bands)
        self.register_buffer('pos_encodings', pe_all)  # (H*W, pe_dim)
        pos_encoder_ch = space_bands * 2 * 2  # 2 spatial dims, sin+cos

        # Sensor input channel: lags sensor values + positional encoding
        input_ch = lags + pos_encoder_ch

        self.encoder = SenseiverEncoder(
            input_ch=input_ch, preproc_ch=enc_preproc_ch,
            num_latents=num_latents, num_latent_channels=enc_num_latent_ch,
            num_layers=num_layers,
            num_cross_attention_heads=num_cross_attention_heads,
            num_self_attention_heads=enc_num_self_attention_heads,
            num_self_attention_layers_per_block=num_self_attention_layers_per_block,
            dropout=dropout,
        )

        # The decoder's latent channels equal the encoder's output channels.
        assert dec_num_latent_ch == enc_num_latent_ch, (
            f"Decoder num_latent_channels ({dec_num_latent_ch}) must match "
            f"encoder num_latent_channels ({enc_num_latent_ch}) for cross-attention."
        )
        self.decoder = SenseiverDecoder(
            ff_channels=pos_encoder_ch, preproc_ch=dec_preproc_ch,
            num_latent_channels=enc_num_latent_ch,  # must match encoder output
            latent_size=1,  # collapse to 1 output token per query
            num_output_channels=1,  # single-channel field
            num_cross_attention_heads=dec_num_cross_attention_heads,
            dropout=dropout,
        )

    def _prepare_sensor_input(self, sensor_history, sensor_indices):
        """Sensor time-delay values concatenated with the sensors' positional encodings: (batch, lags, n_sensors) -> (batch, n_sensors, lags + pe_dim)."""
        batch = sensor_history.shape[0]
        # Transpose to (batch, n_sensors, lags)
        sensor_vals = sensor_history.transpose(1, 2)
        # Get positional encodings for sensor locations
        sensor_pe = self.pos_encodings[sensor_indices]  # (n_sensors, pe_dim)
        sensor_pe = sensor_pe.unsqueeze(0).expand(batch, -1, -1)
        # Concatenate: (batch, n_sensors, lags + pe_dim)
        return torch.cat([sensor_vals, sensor_pe], dim=-1)

    def _prepare_query_coords(self, batch_size):
        """All grid positions as queries: (batch, H*W, pe_dim)."""
        coords = self.pos_encodings.unsqueeze(0).expand(batch_size, -1, -1)
        return coords

    def encode_to_latent_matrix(self, sensor_history, sensor_indices):
        """Encoder → latent matrix (batch, num_latents, latent_ch)."""
        sensor_input = self._prepare_sensor_input(sensor_history, sensor_indices)
        return self.encoder(sensor_input)

    def decode_from_latent_matrix(self, z_matrix):
        """Decoder: latent matrix → full spatial field (batch, H*W)."""
        batch = z_matrix.shape[0]
        coords = self._prepare_query_coords(batch)
        out = self.decoder(z_matrix, coords)  # (batch, H*W, 1)
        return out.squeeze(-1)  # (batch, H*W)

    def forward(self, sensor_history, sensor_indices=None):
        """Sensor history -> (reconstruction (batch, H*W), flattened latent (batch, latent_dim))."""
        if sensor_indices is None:
            sensor_indices = self._sensor_indices
        z_matrix = self.encode_to_latent_matrix(sensor_history, sensor_indices)
        reconstruction = self.decode_from_latent_matrix(z_matrix)
        z_flat = z_matrix.reshape(z_matrix.shape[0], -1)
        return reconstruction, z_flat

    def set_sensor_indices(self, sensor_indices):
        """Cache sensor indices for forward() calls without explicit indices."""
        self.register_buffer('_sensor_indices',
                             torch.tensor(sensor_indices, dtype=torch.long))


def train_senseiver_sim(model, sensor_indices, train_loader, valid_loader,
                        device, epochs=800, lr=1e-4, patience=50):
    """Train the Senseiver with full-state supervision."""
    print("\n=== Train Senseiver ===")
    model = model.to(device)
    sensor_idx = torch.tensor(sensor_indices, dtype=torch.long, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_loss, best_state, wait = float('inf'), None, 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for sensors, state, _ in train_loader:
            sensors, state = sensors.to(device), state.to(device)
            optimizer.zero_grad()
            pred, _ = model(sensors, sensor_idx)
            loss = F.mse_loss(pred, state)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item() * sensors.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        valid_loss = 0.0
        with torch.no_grad():
            for sensors, state, _ in valid_loader:
                sensors, state = sensors.to(device), state.to(device)
                pred, _ = model(sensors, sensor_idx)
                valid_loss += F.mse_loss(pred, state).item() * sensors.size(0)
        valid_loss /= len(valid_loader.dataset)

        scheduler.step()

        if valid_loss < best_loss:
            best_loss = valid_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1}/{epochs}, Train: {train_loss:.6f}, Valid: {valid_loss:.6f}")

    if best_state:
        model.load_state_dict(best_state)
    print(f"  Best val loss: {best_loss:.6f}")
    return model
