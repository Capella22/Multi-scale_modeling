"""DeepONet (Lu, Lu, et al., Nat. Mach. Intell., 2021, branch net on the sensor history, trunk net on the coordinates) and its trainer, from the reference implementation used in this work."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FourierPE(nn.Module):
    """Fourier positional encoding for trunk net coordinates."""

    def __init__(self, input_dim=2, num_frequencies=16, max_frequency=8.0,
                 include_input=True):
        super().__init__()
        self.include_input = include_input
        freq_bands = 2.0 ** torch.linspace(0, np.log2(max_frequency), num_frequencies)
        self.register_buffer('freq_bands', freq_bands)
        self.output_dim = 2 * num_frequencies * input_dim
        if include_input:
            self.output_dim += input_dim

    def forward(self, coords):
        scaled = coords.unsqueeze(-1) * self.freq_bands * 2 * np.pi
        encoded = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)
        encoded = encoded.view(*coords.shape[:-1], -1)
        if self.include_input:
            encoded = torch.cat([coords, encoded], dim=-1)
        return encoded


class DeepONet(nn.Module):
    """DeepONet for field reconstruction from sparse sensors: u(x, y) = sum_k branch_k * trunk_k(x, y) + bias.
    The branch net takes the flattened sensor time-delay history; the trunk net takes the Fourier-encoded coordinates.
    """

    def __init__(self, n_sensors, lags, H, W,
                 branch_hidden=[256, 256], trunk_hidden=[256, 256],
                 latent_dim=128, pe_num_frequencies=16, pe_max_frequency=8.0,
                 dropout=0.1):
        super().__init__()
        self.H, self.W = H, W
        self.state_dim = H * W
        self.latent_dim = latent_dim

        # Branch net
        branch_input_dim = n_sensors * lags  # flatten time-delay window
        layers = []
        prev = branch_input_dim
        for h in branch_hidden:
            layers.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, latent_dim))
        self.branch_net = nn.Sequential(*layers)

        # Trunk net
        self.pe = FourierPE(
            input_dim=2, num_frequencies=pe_num_frequencies,
            max_frequency=pe_max_frequency, include_input=True,
        )
        trunk_input_dim = self.pe.output_dim
        layers = []
        prev = trunk_input_dim
        for h in trunk_hidden:
            layers.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(dropout)])
            prev = h
        layers.append(nn.Linear(prev, latent_dim))
        self.trunk_net = nn.Sequential(*layers)

        # Bias
        self.bias = nn.Parameter(torch.zeros(1))

        # Pre-compute coordinate grid
        y_coords = torch.linspace(0, 1, H)
        x_coords = torch.linspace(0, 1, W)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        self.register_buffer('coord_grid', torch.stack([yy, xx], dim=-1).view(-1, 2))

    def encode(self, sensor_history):
        """Branch net: sensor history → latent code."""
        # sensor_history: (batch, lags, n_sensors)
        flat = sensor_history.view(sensor_history.size(0), -1)  # (batch, lags * n_sensors)
        return self.branch_net(flat)  # (batch, latent_dim)

    def forward(self, sensor_history):
        """Sensor history -> (reconstruction (batch, H*W), branch output z (batch, latent_dim))."""
        z = self.encode(sensor_history)  # (batch, p)

        # Trunk: evaluate basis at all grid points
        pe_coords = self.pe(self.coord_grid)              # (H*W, pe_dim)
        trunk_out = self.trunk_net(pe_coords)              # (H*W, p)

        # Inner product: u(x) = sum_k b_k * t_k(x) + bias
        # z: (batch, p), trunk_out: (H*W, p)
        reconstruction = torch.einsum('bp,np->bn', z, trunk_out) + self.bias

        return reconstruction, z


def train_deeponet_sim(model, train_loader, valid_loader, device,
                       epochs=800, lr=1e-4, patience=50):
    """Train DeepONet branch+trunk with full-state supervision."""
    import copy

    print("\n=== Train DeepONet ===")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_loss, best_state, wait = float('inf'), None, 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for sensors, state, _ in train_loader:
            sensors, state = sensors.to(device), state.to(device)
            optimizer.zero_grad()
            pred, _ = model(sensors)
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
                pred, _ = model(sensors)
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
