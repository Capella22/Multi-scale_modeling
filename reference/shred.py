"""SHRED (SHallow REcurrent Decoder), its trainer, random sensor placement and dataset, from the reference implementation used in this work."""
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


def get_device():
    """Get available compute device."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


device = get_device()


class SHRED(nn.Module):
    """SHallow REcurrent Decoder: LSTM over the sensor time-delay history and an MLP decoder to the full state."""
    
    def __init__(self, n_sensors, lags, hidden_size, state_dim,
                 num_layers=2, decoder_layers=[256, 256], dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        
        self.lstm = nn.LSTM(
            input_size=n_sensors,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.norm = nn.LayerNorm(hidden_size)
        
        layers = []
        prev = hidden_size
        for size in decoder_layers:
            layers.extend([
                nn.Linear(prev, size),
                nn.LayerNorm(size),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev = size
        layers.append(nn.Linear(prev, state_dim))
        self.decoder = nn.Sequential(*layers)
    
    def encode(self, x):
        """Encode sensor sequence to latent."""
        _, (h_n, _) = self.lstm(x)
        return self.norm(h_n[-1])
    
    def forward(self, x):
        """Forward pass returning (reconstruction, latent)."""
        z = self.encode(x)
        return self.decoder(z), z


def train_shred(model, train_loader, valid_loader, epochs=300, lr=1e-4, patience=30):
    """Train SHRED with full-state supervision (MSE, AdamW, cosine schedule, early stopping)."""
    print("\n=== Train SHRED ===")
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    model.to(device)
    best_loss, best_state, wait = float('inf'), None, 0
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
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
        valid_loss = 0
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
        
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}/{epochs}, Train: {train_loss:.6f}, Valid: {valid_loss:.6f}")
    
    if best_state:
        model.load_state_dict(best_state)
    return model


def select_sensors(data, n_sensors, seed=42):
    """Random sensor cells: (n_sensors, 2) array of (row, col) locations in data (T, H, W)."""
    np.random.seed(seed)
    T, H, W = data.shape
    indices = np.random.choice(H * W, size=n_sensors, replace=False)
    locs = np.column_stack([indices // W, indices % W])
    return locs


class SHREDDataset(Dataset):
    """Standardised sensor windows (LSTM input), standardised full states (target) and the current sensor values in the state scale."""
    
    def __init__(self, sensor_sequences, full_states, sensor_indices,
                 scaler_sensor=None, scaler_state=None, fit_scaler=False):
        self.N, self.lags, self.n_sensors = sensor_sequences.shape
        self.sensor_indices = sensor_indices
        
        sensors_flat = sensor_sequences.reshape(-1, self.n_sensors)
        
        self.scaler_sensor = scaler_sensor if scaler_sensor else StandardScaler()
        self.scaler_state = scaler_state if scaler_state else StandardScaler()
        
        if fit_scaler:
            sensors_scaled = self.scaler_sensor.fit_transform(sensors_flat)
            self.states_scaled = self.scaler_state.fit_transform(full_states)
        else:
            sensors_scaled = self.scaler_sensor.transform(sensors_flat)
            self.states_scaled = self.scaler_state.transform(full_states)
        
        self.sensors_scaled = sensors_scaled.reshape(self.N, self.lags, self.n_sensors)
        self.current_sensors_state_scale = self.states_scaled[:, sensor_indices]
    
    def __len__(self):
        return self.N
    
    def __getitem__(self, idx):
        return (
            torch.tensor(self.sensors_scaled[idx], dtype=torch.float32),
            torch.tensor(self.states_scaled[idx], dtype=torch.float32),
            torch.tensor(self.current_sensors_state_scale[idx], dtype=torch.float32)
        )
