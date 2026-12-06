import csv
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

class SoilWaterPhysics(nn.Module):
    def __init__(self):  
        super().__init__()
        self.raw_Z = nn.Parameter(torch.tensor(10.0))
        self.raw_kd = nn.Parameter(torch.tensor(0.05))
        self.raw_p = nn.Parameter(torch.tensor(1.4))
        self.raw_theta_r = nn.Parameter(torch.tensor(0.05))
        self.raw_delta_fc = nn.Parameter(torch.tensor(0.10))
        self.a0 = nn.Parameter(torch.tensor(-2.2))
        self.a1 = nn.Parameter(torch.tensor(0.85))
        self.a2 = nn.Parameter(torch.tensor(0.90))
    Z = property(lambda self: F.softplus(self.raw_Z) + 50.0)
    k_d = property(lambda self: F.softplus(self.raw_kd))
    p = property(lambda self: F.softplus(self.raw_p))
    theta_r = property(lambda self: torch.sigmoid(self.raw_theta_r)*0.20)
    theta_fc = property(lambda self: self.theta_r + torch.sigmoid(self.raw_delta_fc) * 0.35)
    
    def step(self, theta, irrigation, vpd, light_norm):
        Ep = F.softplus(self.a0 + self.a1*vpd + self.a2*light_norm) * 0.045
        r = (theta - self.theta_r) / (self.theta_fc - self.theta_r + 1e-6)
        r_clamped = torch.clamp(r, 1e-6, 1.0)
        f_theta = r_clamped ** self.p
        
        # Drainage Model
        d_theta = self.k_d * F.softplus(theta - self.theta_fc, beta=50.0) * self.Z 
        
        net_water = irrigation - (Ep * f_theta) - d_theta
        dt_theta = net_water / self.Z
        theta_next = torch.clamp(theta + dt_theta, 0.01, 0.60)
        return theta_next
    
    def forward(self, theta_0, irrigation_seq, vpd_seq, light_seq):
            H = irrigation_seq.shape[1]
            theta_curr = theta_0
            preds = []

            for t in range(H):
                theta_curr = self.step(
                    theta_curr,
                    irrigation_seq[:, t],
                    vpd_seq[:, t],
                    light_seq[:, t]
                )
                preds.append(theta_curr)

            return torch.stack(preds, dim=1)
    
        
def load_pot_data(csv_path: str):
    pots_data = {}
    with open(csv_path, mode='r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            pid = row['pot_id']
            if pid not in pots_data:
                pots_data[pid] = {
                    'theta_raw': [],
                    'theta_true': [],
                    'irr': [],
                    'vpd': [],
                    'light': [],
                    'split': row['split']
                }
            pots_data[pid]['theta_raw'].append(float(row['theta_raw']))
            pots_data[pid]['theta_true'].append(float(row['theta_true']))
            pots_data[pid]['irr'].append(float(row['irrigation_mm']))
            pots_data[pid]['vpd'].append(float(row['vpd_kpa']))
            light_norm = min(1.0, max(0.0, float(row['lux']) / 45000.0))
            pots_data[pid]['light'].append(light_norm)
    return pots_data


def create_windows(pots_data: dict, target_split: str, horizon: int = 12, max_steps: int = None):
    X_theta0, X_irr, X_vpd, X_light, Y_raw, Y_true = [], [], [], [], [], []

    for pid, d in pots_data.items():
        if d['split'] != target_split:
            continue

        n = len(d['theta_raw']) if max_steps is None else min(len(d['theta_raw']), max_steps)

        for t in range(n - horizon):
            X_theta0.append(d['theta_raw'][t])
            X_irr.append(d['irr'][t : t + horizon])
            X_vpd.append(d['vpd'][t : t + horizon])
            X_light.append(d['light'][t : t + horizon])
            Y_raw.append(d['theta_raw'][t + 1 : t + horizon + 1])
            Y_true.append(d['theta_true'][t + 1 : t + horizon + 1])

    return (
        torch.tensor(X_theta0, dtype=torch.float32),
        torch.tensor(X_irr, dtype=torch.float32),
        torch.tensor(X_vpd, dtype=torch.float32),
        torch.tensor(X_light, dtype=torch.float32),
        torch.tensor(Y_raw, dtype=torch.float32),
        torch.tensor(Y_true, dtype=torch.float32),
    )


def evaluate_m1(model: SoilWaterPhysics, pots_data: dict, horizon: int):
    model.eval()
    X_theta0, X_irr, X_vpd, X_light, _, Y_true = create_windows(
        pots_data, target_split='test', horizon=horizon
    )
    with torch.no_grad():
        preds = model(X_theta0, X_irr, X_vpd, X_light)
        mse = F.mse_loss(preds, Y_true).item()
        mae = F.l1_loss(preds, Y_true).item()
        rmse = math.sqrt(mse)
    return rmse, mae


if __name__ == "__main__":
    torch.manual_seed(42)

    # 1. Φόρτωση δεδομένων & δημιουργία training windows (πρώτες 7 ημέρες = 2016 βήματα)
    pots_data = load_pot_data('data.csv')
    train_steps = 7 * 288
    X_th0, X_irr, X_vpd, X_light, Y_raw, _ = create_windows(
        pots_data, target_split='train', horizon=12, max_steps=train_steps
    )

    train_dataset = TensorDataset(X_th0, X_irr, X_vpd, X_light, Y_raw)
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    # 2. Αρχικοποίηση μοντέλου, loss & optimizer
    model = SoilWaterPhysics()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)

    # 3. Βρόχος εκπαίδευσης (Calibration)
    epochs = 500
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for b_th0, b_irr, b_vpd, b_light, b_y in train_loader:
            optimizer.zero_grad()
            preds = model(b_th0, b_irr, b_vpd, b_light)
            loss = criterion(preds, b_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * b_th0.size(0)

        if epoch % 50 == 0 or epoch == 1:
            epoch_rmse = math.sqrt(total_loss / len(train_dataset))
            print(
                f"Epoch {epoch:03d}/{epochs} | Train RMSE: {epoch_rmse:.5f} | "
                f"Z={model.Z.item():.1f}mm, th_r={model.theta_r.item():.3f}, "
                f"th_fc={model.theta_fc.item():.3f}, kd={model.k_d.item():.4f}"
            )

    # 4. Αξιολόγηση σε Unseen Test Pots (1 ώρα, 6 ώρες, 24 ώρες)
    print("\n--- M1 (Physics-Only) Test Evaluation ---")
    for name, h in [("1h (12 steps)", 12), ("6h (72 steps)", 72), ("24h (288 steps)", 288)]:
        rmse, mae = evaluate_m1(model, pots_data, horizon=h)
        print(f"Horizon {name:<15} -> RMSE: {rmse:.5f} | MAE: {mae:.5f}")

    # 5. Αποθήκευση calibrated παραμέτρων
    torch.save(model.state_dict(), "m1_physics.pt")
    print("\nSaved calibrated weights to m1_physics.pt")