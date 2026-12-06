import csv
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from physics_model import SoilWaterPhysics


class HybridSoilModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.physics = SoilWaterPhysics()
        self.mlp = nn.Sequential(
            nn.Linear(6, 24),
            nn.Tanh(),
            nn.Linear(24, 24),
            nn.Tanh(),
            nn.Linear(24, 1)
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def step(self, theta, irr_mm, irr_cum, vpd, light_norm, temp_c):
        features = torch.stack(
            [
                theta,
                irr_mm / 30.0,
                irr_cum / 30.0,
                vpd / 3.0,
                light_norm,
                (temp_c - 20.0) / 10.0,
            ],
            dim=1,
        )
        theta_phys = self.physics.step(theta, irr_mm, vpd, light_norm)
        raw_out = self.mlp(features)
        delta_nn = 0.05 * torch.tanh(raw_out.squeeze(-1))
        theta_next = torch.clamp(theta_phys + delta_nn, 0.01, 0.60)
        return theta_next, delta_nn

    def forward(self, theta_0, irrigation_seq, irr_cum_seq, vpd_seq, light_seq, temp_seq):
        theta_curr = theta_0
        theta_t = []
        dtheta_nn_t = []
        H = irrigation_seq.shape[1]

        for t in range(H):
            theta_curr, delta_nn = self.step(
                theta_curr,
                irr_mm=irrigation_seq[:, t],
                irr_cum=irr_cum_seq[:, t],
                vpd=vpd_seq[:, t],
                light_norm=light_seq[:, t],
                temp_c=temp_seq[:, t],
            )
            theta_t.append(theta_curr)
            dtheta_nn_t.append(delta_nn)

        return torch.stack(theta_t, dim=1), torch.stack(dtheta_nn_t, dim=1)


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
                    'irr_cum': [],
                    'vpd': [],
                    'light': [],
                    'temp': [],
                    'split': row['split'],
                }

            irr_val = float(row['irrigation_mm'])
            prev_cum = pots_data[pid]['irr_cum'][-1] if pots_data[pid]['irr_cum'] else 0.0
            curr_cum = 0.70 * prev_cum + irr_val

            pots_data[pid]['theta_raw'].append(float(row['theta_raw']))
            pots_data[pid]['theta_true'].append(float(row['theta_true']))
            pots_data[pid]['irr'].append(irr_val)
            pots_data[pid]['irr_cum'].append(curr_cum)
            pots_data[pid]['vpd'].append(float(row['vpd_kpa']))
            pots_data[pid]['temp'].append(float(row['temp_c']))
            light_norm = min(1.0, max(0.0, float(row['lux']) / 45000.0))
            pots_data[pid]['light'].append(light_norm)

    return pots_data


def create_windows(pots_data: dict, target_split: str, horizon: int = 12, max_steps: int = None):
    X_theta0, X_irr, X_irr_cum, X_vpd, X_temp, X_light, Y_raw, Y_true = (
        [], [], [], [], [], [], [], []
    )

    for pid, d in pots_data.items():
        if d['split'] != target_split:
            continue

        n = len(d['theta_raw']) if max_steps is None else min(len(d['theta_raw']), max_steps)

        for t in range(n - horizon):
            X_theta0.append(d['theta_raw'][t])
            X_irr.append(d['irr'][t : t + horizon])
            X_irr_cum.append(d['irr_cum'][t : t + horizon])
            X_vpd.append(d['vpd'][t : t + horizon])
            X_temp.append(d['temp'][t : t + horizon])
            X_light.append(d['light'][t : t + horizon])
            Y_raw.append(d['theta_raw'][t + 1 : t + horizon + 1])
            Y_true.append(d['theta_true'][t + 1 : t + horizon + 1])

    return (
        torch.tensor(X_theta0, dtype=torch.float32),
        torch.tensor(X_irr, dtype=torch.float32),
        torch.tensor(X_irr_cum, dtype=torch.float32),
        torch.tensor(X_vpd, dtype=torch.float32),
        torch.tensor(X_temp, dtype=torch.float32),
        torch.tensor(X_light, dtype=torch.float32),
        torch.tensor(Y_raw, dtype=torch.float32),
        torch.tensor(Y_true, dtype=torch.float32),
    )


def evaluate_m3(model: HybridSoilModel, pots_data: dict, horizon: int):
    model.eval()
    X_th0, X_irr, X_irr_cum, X_vpd, X_temp, X_light, _, Y_true = create_windows(
        pots_data, target_split='test', horizon=horizon
    )
    with torch.no_grad():
        preds, _ = model(X_th0, X_irr, X_irr_cum, X_vpd, X_light, X_temp)
        mse = F.mse_loss(preds, Y_true).item()
        mae = F.l1_loss(preds, Y_true).item()
        rmse = math.sqrt(mse)
    return rmse, mae


if __name__ == "__main__":
    torch.manual_seed(42)

    # 1. Φόρτωση δεδομένων & δημιουργία training windows (πρώτες 7 ημέρες)
    pots_data = load_pot_data('data.csv')
    train_steps = 7 * 288
    X_th0, X_irr, X_irr_cum, X_vpd, X_temp, X_light, Y_raw, _ = create_windows(
        pots_data, target_split='train', horizon=12, max_steps=train_steps
    )

    train_dataset = TensorDataset(X_th0, X_irr, X_irr_cum, X_vpd, X_temp, X_light, Y_raw)
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    # 2. Αρχικοποίηση M3 & φόρτωση των calibrated παραμέτρων του M1
    model = HybridSoilModel()
    model.physics.load_state_dict(torch.load("m1_physics.pt", weights_only=True))

    # --- ΣΤΑΔΙΟ Α: Warm-up του MLP (Παγωμένη Φυσική) ---
    print("--- Stage A: MLP Warm-up (Frozen Physics) ---")
    for param in model.physics.parameters():
        param.requires_grad = False

    optimizer_a = torch.optim.Adam(model.mlp.parameters(), lr=0.003)

    for epoch in range(1, 151):
        model.train()
        total_mse = 0.0
        total_res = 0.0
        for b_th0, b_irr, b_irr_cum, b_vpd, b_temp, b_light, b_y in train_loader:
            optimizer_a.zero_grad()
            preds, residuals = model(b_th0, b_irr, b_irr_cum, b_vpd, b_light, b_temp)
            loss = F.mse_loss(preds, b_y) + 0.005 * torch.mean(residuals ** 2)
            loss.backward()
            optimizer_a.step()

            total_mse += F.mse_loss(preds, b_y).item() * b_th0.size(0)
            total_res += torch.mean(torch.abs(residuals)).item() * b_th0.size(0)

        if epoch % 50 == 0 or epoch == 1:
            rmse = math.sqrt(total_mse / len(train_dataset))
            mean_res = total_res / len(train_dataset)
            print(f"Epoch {epoch:03d}/150 | Train RMSE: {rmse:.5f} | Mean |Δθ_NN|: {mean_res:.5f}")

    # --- ΣΤΑΔΙΟ Β: Joint Fine-Tuning (Ξεπαγωμένη Φυσική + MLP μαζί) ---
    print("\n--- Stage B: Joint Fine-Tuning ---")
    for param in model.physics.parameters():
        param.requires_grad = True

    optimizer_b = torch.optim.Adam([
        {'params': model.mlp.parameters(), 'lr': 0.0005},
        {'params': model.physics.parameters(), 'lr': 0.002}
    ])

    for epoch in range(1, 151):
        model.train()
        total_mse = 0.0
        for b_th0, b_irr, b_irr_cum, b_vpd, b_temp, b_light, b_y in train_loader:
            optimizer_b.zero_grad()
            preds, residuals = model(b_th0, b_irr, b_irr_cum, b_vpd, b_light, b_temp)
            loss = (
                F.mse_loss(preds, b_y)
                + 0.005 * torch.mean(residuals ** 2)
                + 1e-5 * (model.physics.Z - 150.0) ** 2
            )
            loss.backward()
            optimizer_b.step()

            total_mse += F.mse_loss(preds, b_y).item() * b_th0.size(0)

        if epoch % 50 == 0 or epoch == 1:
            rmse = math.sqrt(total_mse / len(train_dataset))
            print(
                f"Epoch {epoch:03d}/150 | Train RMSE: {rmse:.5f} | "
                f"Z={model.physics.Z.item():.1f}mm, th_fc={model.physics.theta_fc.item():.3f}"
            )

    # 3. Αξιολόγηση M3 σε Unseen Test Pots
    print("\n--- M3 (Physics + Residual MLP) Test Evaluation ---")
    for name, h in [("1h (12 steps)", 12), ("6h (72 steps)", 72), ("24h (288 steps)", 288)]:
        rmse, mae = evaluate_m3(model, pots_data, horizon=h)
        print(f"Horizon {name:<15} -> RMSE: {rmse:.5f} | MAE: {mae:.5f}")

    torch.save(model.state_dict(), "m3_hybrid.pt")
    print("\nSaved hybrid weights to m3_hybrid.pt")