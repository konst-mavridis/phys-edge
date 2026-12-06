import math
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from physics_model import SoilWaterPhysics
from hybrid_model import HybridSoilModel, load_pot_data, create_windows
from baseline_ml import PureMLPModel


def load_models():
    m1 = SoilWaterPhysics()
    m1.load_state_dict(torch.load("m1_physics.pt", weights_only=True))
    m1.eval()

    m2 = PureMLPModel()
    m2.load_state_dict(torch.load("m2_pure_ml.pt", weights_only=True))
    m2.eval()

    m3 = HybridSoilModel()
    m3.load_state_dict(torch.load("m3_hybrid.pt", weights_only=True))
    m3.eval()

    return m1, m2, m3


def plot_24h_rollout(m1, m2, m3, pots_data):
    X_th0, X_irr, X_irr_cum, X_vpd, X_temp, X_light, Y_raw, Y_true = create_windows(
        pots_data, target_split="test", horizon=288
    )

    # Επιλογή 24h παραθύρου με έντονο πότισμα στη μέση (ώρες 6-16) και καθαρή ουρά μετά
    mid_irr = X_irr[:, 72:192].sum(dim=1)
    late_irr = X_irr[:, 192:].sum(dim=1)
    score = mid_irr - 2.0 * late_irr
    idx = torch.argmax(score).item()

    with torch.no_grad():
        pred_m1 = m1(
            X_th0[idx : idx + 1],
            X_irr[idx : idx + 1],
            X_vpd[idx : idx + 1],
            X_light[idx : idx + 1],
        ).squeeze(0)

        pred_m2 = m2(
            X_th0[idx : idx + 1],
            X_irr[idx : idx + 1],
            X_irr_cum[idx : idx + 1],
            X_vpd[idx : idx + 1],
            X_light[idx : idx + 1],
            X_temp[idx : idx + 1],
        ).squeeze(0)

        pred_m3, res_m3 = m3(
            X_th0[idx : idx + 1],
            X_irr[idx : idx + 1],
            X_irr_cum[idx : idx + 1],
            X_vpd[idx : idx + 1],
            X_light[idx : idx + 1],
            X_temp[idx : idx + 1],
        )
        pred_m3 = pred_m3.squeeze(0)
        res_m3 = res_m3.squeeze(0)

    hours = [t * 5.0 / 60.0 for t in range(288)]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.1]}
    )

    # Πάνω γράφημα: Υγρασία εδάφους (24h closed-loop rollout)
    ax1.scatter(
        hours, Y_raw[idx].tolist(), color="#9ca3af", s=10, alpha=0.35, label="Noisy Sensor (Raw)"
    )
    ax1.plot(
        hours, Y_true[idx].tolist(), color="#111827", linewidth=2.2, label="Ground Truth (θ_true)"
    )
    ax1.plot(
        hours, pred_m1.tolist(), color="#2563eb", linestyle="--", linewidth=1.8, label="M1: Pure Physics"
    )
    ax1.plot(
        hours, pred_m2.tolist(), color="#ea580c", linestyle="-.", linewidth=1.8, label="M2: Pure ML (MLP)"
    )
    ax1.plot(
        hours, pred_m3.tolist(), color="#059669", linewidth=2.4, label="M3: PHYS-EDGE Hybrid"
    )

    ax1.set_ylabel("Volumetric Water Content θ (m³/m³)", fontsize=11, fontweight="bold")
    ax1.set_title("24-Hour Closed-Loop Rollout on Unseen Test Pot", fontsize=13, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", frameon=True, fontsize=9.5)

    # Κάτω γράφημα: Παλμοί ποτίσματος & διόρθωση Δθ_NN του Residual MLP
    bars = ax2.bar(
        hours, X_irr[idx].tolist(), width=0.08, color="#3b82f6", alpha=0.75, label="Irrigation (mm)"
    )
    ax2.set_ylabel("Irrigation (mm)", color="#1d4ed8", fontsize=10, fontweight="bold")
    ax2.set_xlabel("Forecast Horizon (Hours)", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6)

    ax2_twin = ax2.twinx()
    line = ax2_twin.plot(
        hours, res_m3.tolist(), color="#047857", linewidth=1.5, label="Residual Correction Δθ_NN"
    )
    ax2_twin.axhline(0.0, color="#6b7280", linestyle=":", linewidth=1.0)
    ax2_twin.set_ylabel("Δθ_NN (m³/m³)", color="#047857", fontsize=10, fontweight="bold")

    # Ενιαίο legend στο κάτω γράφημα
    handles = [bars, line[0]]
    labels = [h.get_label() for h in handles]
    ax2.legend(handles, labels, loc="upper right", frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig("fig1_rollout_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved fig1_rollout_comparison.png")
    
def plot_horizon_benchmark(m1, m2, m3, pots_data):
    horizons = [("1h\n(12 steps)", 12), ("6h\n(72 steps)", 72), ("24h\n(288 steps)", 288)]
    rmse_m1, rmse_m2, rmse_m3 = [], [], []
    mae_m1, mae_m2, mae_m3 = [], [], []

    with torch.no_grad():
        for _, h in horizons:
            X_th0, X_irr, X_irr_cum, X_vpd, X_temp, X_light, _, Y_true = create_windows(
                pots_data, target_split="test", horizon=h
            )

            p1 = m1(X_th0, X_irr, X_vpd, X_light)
            p2 = m2(X_th0, X_irr, X_irr_cum, X_vpd, X_light, X_temp)
            p3, _ = m3(X_th0, X_irr, X_irr_cum, X_vpd, X_light, X_temp)

            rmse_m1.append(math.sqrt(F.mse_loss(p1, Y_true).item()))
            rmse_m2.append(math.sqrt(F.mse_loss(p2, Y_true).item()))
            rmse_m3.append(math.sqrt(F.mse_loss(p3, Y_true).item()))

            mae_m1.append(F.l1_loss(p1, Y_true).item())
            mae_m2.append(F.l1_loss(p2, Y_true).item())
            mae_m3.append(F.l1_loss(p3, Y_true).item())

    x = list(range(len(horizons)))
    width = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for ax, metrics, title, ylabel in [
        (ax1, (rmse_m1, rmse_m2, rmse_m3), "Test RMSE Across Forecast Horizons", "RMSE (m³/m³)"),
        (ax2, (mae_m1, mae_m2, mae_m3), "Test MAE Across Forecast Horizons", "MAE (m³/m³)"),
    ]:
        b1 = ax.bar([i - width for i in x], metrics[0], width, label="M1: Pure Physics", color="#2563eb")
        b2 = ax.bar(x, metrics[1], width, label="M2: Pure ML (MLP)", color="#ea580c")
        b3 = ax.bar([i + width for i in x], metrics[2], width, label="M3: PHYS-EDGE Hybrid", color="#059669")

        ax.set_xticks(x)
        ax.set_xticklabels([label for label, _ in horizons], fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=11, fontweight="bold")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylim(0, max(metrics[1]) * 1.22)
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)
        ax.legend(frameon=True, fontsize=9.5)

        for bars in (b1, b2, b3):
            ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8, rotation=0)

    plt.tight_layout()
    plt.savefig("fig2_horizon_benchmark.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Saved fig2_horizon_benchmark.png")


if __name__ == "__main__":
    pots_data = load_pot_data("data.csv")
    m1, m2, m3 = load_models()
    plot_24h_rollout(m1, m2, m3, pots_data)
    plot_horizon_benchmark(m1, m2, m3, pots_data)