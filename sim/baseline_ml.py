import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from hybrid_model import load_pot_data, create_windows


class PureMLPModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(6, 24),
            nn.Tanh(),
            nn.Linear(24, 24),
            nn.Tanh(),
            nn.Linear(24, 1)
        )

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
        raw_out = self.mlp(features)
        delta_theta = 0.05 * torch.tanh(raw_out.squeeze(-1))
        theta_next = torch.clamp(theta + delta_theta, 0.01, 0.60)
        return theta_next

    def forward(self, theta_0, irrigation_seq, irr_cum_seq, vpd_seq, light_seq, temp_seq):
        theta_curr = theta_0
        theta_t = []
        H = irrigation_seq.shape[1]

        for t in range(H):
            theta_curr = self.step(
                theta_curr,
                irr_mm=irrigation_seq[:, t],
                irr_cum=irr_cum_seq[:, t],
                vpd=vpd_seq[:, t],
                light_norm=light_seq[:, t],
                temp_c=temp_seq[:, t],
            )
            theta_t.append(theta_curr)

        return torch.stack(theta_t, dim=1)


def evaluate_m2(model: PureMLPModel, pots_data: dict, horizon: int):
    model.eval()
    X_th0, X_irr, X_irr_cum, X_vpd, X_temp, X_light, _, Y_true = create_windows(
        pots_data, target_split='test', horizon=horizon
    )
    with torch.no_grad():
        preds = model(X_th0, X_irr, X_irr_cum, X_vpd, X_light, X_temp)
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

    # 2. Αρχικοποίηση Pure ML μοντέλου & optimizer
    model = PureMLPModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)

    # 3. Εκπαίδευση (300 epochs — ισοδύναμο budget με το M3)
    epochs = 300
    for epoch in range(1, epochs + 1):
        model.train()
        total_mse = 0.0
        for b_th0, b_irr, b_irr_cum, b_vpd, b_temp, b_light, b_y in train_loader:
            optimizer.zero_grad()
            preds = model(b_th0, b_irr, b_irr_cum, b_vpd, b_light, b_temp)
            loss = F.mse_loss(preds, b_y)
            loss.backward()
            optimizer.step()

            total_mse += loss.item() * b_th0.size(0)

        if epoch % 50 == 0 or epoch == 1:
            rmse = math.sqrt(total_mse / len(train_dataset))
            print(f"Epoch {epoch:03d}/{epochs} | Train RMSE: {rmse:.5f}")

    # 4. Αξιολόγηση M2 σε Unseen Test Pots
    print("\n--- M2 (Pure Data-Driven MLP) Test Evaluation ---")
    for name, h in [("1h (12 steps)", 12), ("6h (72 steps)", 72), ("24h (288 steps)", 288)]:
        rmse, mae = evaluate_m2(model, pots_data, horizon=h)
        print(f"Horizon {name:<15} -> RMSE: {rmse:.5f} | MAE: {mae:.5f}")

    torch.save(model.state_dict(), "m2_pure_ml.pt")
    print("\nSaved pure ML weights to m2_pure_ml.pt")