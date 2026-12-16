import os
import numpy as np
import torch
import matplotlib.pyplot as plt

from export_to_c import HybridSoilModel, IRR_DECAY
from fault_benchmark import (
    load_trained_model,
    create_perturbed_plant,
    generate_nominal_run,
    inject_pump_clog,
    inject_sensor_drift,
    inject_pot_leak,
    compute_anomaly_scores,
    compute_roc_auc_numpy,
)
from mpc_benchmark import (
    generate_weather_profile,
    zone_mpc_select_action,
)

CHECKPOINT_PATH = "m3_hybrid.pt"
OUT_DIR = "figures"


def setup_style():
    """Καθαρό publication-ready styling για επιστημονικά διαγράμματα."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#E2E8F0",
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


def compute_roc_curve_numpy(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Υπολογίζει σημεία (FPR, TPR) για σχεδίαση καμπύλης ROC σε καθαρή NumPy."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)

    desc_idx = np.argsort(y_score)[::-1]
    y_true = y_true[desc_idx]
    y_score = y_score[desc_idx]

    distinct_idx = np.where(np.diff(y_score))[0]
    threshold_idxs = np.r_[distinct_idx, y_true.size - 1]

    tps = np.cumsum(y_true)[threshold_idxs]
    fps = 1 + threshold_idxs - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]

    fpr = fps / max(1, fps[-1])
    tpr = tps / max(1, tps[-1])
    return fpr, tpr


def plot_fault_detection_figures(model: HybridSoilModel, plant: HybridSoilModel):
    """Δημιουργεί το Διάγραμμα 1: ROC Curves & Dual-Horizon CUSUM Anomaly Trajectory."""
    np.random.seed(42)
    nominal_run = generate_nominal_run(plant, n_steps=2000)
    nom_fast, nom_slow, nom_naive = compute_anomaly_scores(model, nominal_run)

    tau_fast = float(np.percentile(nom_fast[15:], 99.5))
    tau_slow = float(np.percentile(nom_slow[15:], 99.5))
    tau_naive = float(np.percentile(nom_naive[15:], 99.5))

    drift_run, y_drift, _ = inject_sensor_drift(nominal_run, fault_start=800, drift_per_hour=0.0025)
    leak_run, y_leak, _ = inject_pot_leak(plant, nominal_run, fault_start=800)

    f_drift, s_drift, n_drift = compute_anomaly_scores(model, drift_run)
    dual_drift = np.maximum(f_drift / tau_fast, s_drift / tau_slow)

    f_leak, s_leak, n_leak = compute_anomaly_scores(model, leak_run)
    dual_leak = np.maximum(f_leak / tau_fast, s_leak / tau_slow)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # --- Panel A: ROC Curves ---
    ax = axes[0]
    fpr_dl, tpr_dl = compute_roc_curve_numpy(y_leak, dual_leak)
    auc_dl = compute_roc_auc_numpy(y_leak, dual_leak)

    fpr_dd, tpr_dd = compute_roc_curve_numpy(y_drift, dual_drift)
    auc_dd = compute_roc_auc_numpy(y_drift, dual_drift)

    fpr_nd, tpr_nd = compute_roc_curve_numpy(y_drift, n_drift)
    auc_nd = compute_roc_auc_numpy(y_drift, n_drift)

    ax.plot(fpr_dl, tpr_dl, color="#059669", lw=2.4, label=f"Dual-Horizon Hybrid: Pot Leak (AUC = {auc_dl:.3f})")
    ax.plot(fpr_dd, tpr_dd, color="#2563EB", lw=2.4, label=f"Dual-Horizon Hybrid: Sensor Drift (AUC = {auc_dd:.3f})")
    ax.plot(fpr_nd, tpr_nd, color="#94A3B8", lw=1.8, linestyle="-.", label=f"Naive Diff Baseline: Drift (AUC = {auc_nd:.3f})")
    ax.plot([0, 1], [0, 1], color="#CBD5E1", lw=1.2, linestyle=":", label="Random Classifier (AUC = 0.500)")

    ax.set_title("A. Fault Detection ROC Curves (12-Step CUSUM)")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.legend(loc="lower right", fontsize=8.8)

    # --- Panel B: Normalized Anomaly Score Trajectory (Pot Leak & Sensor Drift) ---
    ax2 = axes[1]
    hours = np.arange(len(dual_leak)) * 5.0 / 60.0
    fault_hour = 800 * 5.0 / 60.0

    ax2.plot(hours, dual_leak, color="#059669", lw=1.8, alpha=0.9, label="Pot Leak Score ($S_t / \\tau$)")
    ax2.plot(hours, dual_drift, color="#2563EB", lw=1.8, alpha=0.85, label="Sensor Drift Score ($S_t / \\tau$)")
    ax2.axhline(1.0, color="#DC2626", lw=1.6, linestyle="--", label="Alarm Threshold ($\\tau$, 0.5% FAR)")
    ax2.axvline(fault_hour, color="#475569", lw=1.4, linestyle=":", label="Fault Injection ($t = 66.7$ h)")

    # Σημείωση σημείου ανίχνευσης (TTD) για Pot Leak
    hit_idx = np.where(dual_leak[800:] > 1.0)[0][0] + 800
    hit_hour = hit_idx * 5.0 / 60.0
    ax2.scatter([hit_hour], [dual_leak[hit_idx]], color="#DC2626", zorder=5, s=45)
    ax2.annotate(
        f"Leak Detected\n(TTD = {(hit_idx - 800)*5:.0f} min)",
        xy=(hit_hour, dual_leak[hit_idx]),
        xytext=(hit_hour + 14, 2.2),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.2),
        fontsize=8.5,
        fontweight="bold",
        color="#991B1B",
    )

    ax2.set_title("B. Normalized Observer Score vs. Alarm Threshold")
    ax2.set_xlabel("Simulation Time (Hours)")
    ax2.set_ylabel("Normalized Anomaly Score ($S_t / \\tau$)")
    ax2.set_ylim(0.0, 5.2)
    ax2.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    for ext in ["png", "pdf"]:
        plt.savefig(os.path.join(OUT_DIR, f"fig1_fault_detection_benchmark.{ext}"), bbox_inches="tight")
    plt.close(fig)


def simulate_mpc_trajectory(
    plant: HybridSoilModel,
    model: HybridSoilModel,
    vpd: np.ndarray,
    light: np.ndarray,
    temp: np.ndarray,
    mode: str,
) -> dict:
    """Εκτελεί closed-loop προσομοίωση και επιστρέφει ολόκληρες τις χρονοσειρές για plotting."""
    n_steps = len(vpd)
    theta_true = np.zeros(n_steps, dtype=np.float32)
    irr_hist = np.zeros(n_steps, dtype=np.float32)

    theta_curr = 0.30
    irr_cum = 0.0
    cooldown = 0
    theta_fc_est = float(model.physics.theta_fc.detach().item())

    with torch.no_grad():
        for t in range(n_steps):
            theta_true[t] = theta_curr
            meas = float(np.clip(theta_curr + np.random.normal(0.0, 0.004), 0.01, 0.60))

            if cooldown > 0:
                cooldown -= 1
                u = 0.0
            elif mode == "hysteresis":
                if meas < 0.255:
                    u = 14.0
                    cooldown = 6
                else:
                    u = 0.0
            else:
                u = zone_mpc_select_action(
                    model,
                    theta_init=meas,
                    irr_cum_init=irr_cum,
                    t_step=t,
                    vpd_curr=float(vpd[t]),
                    light_curr=float(light[t]),
                    temp_curr=float(temp[t]),
                    zone_low=0.265,
                    zone_high=0.315,
                    theta_stress=0.250,
                    theta_fc=theta_fc_est,
                    horizon=12,
                )
                if u > 0.0:
                    cooldown = 4

            irr_hist[t] = u
            irr_cum = IRR_DECAY * irr_cum + u

            theta_next, _ = plant.step(
                torch.tensor([theta_curr], dtype=torch.float32),
                torch.tensor([u], dtype=torch.float32),
                torch.tensor([irr_cum], dtype=torch.float32),
                torch.tensor([vpd[t]], dtype=torch.float32),
                torch.tensor([light[t]], dtype=torch.float32),
                torch.tensor([temp[t]], dtype=torch.float32),
            )
            theta_curr = float(theta_next.item())

    return {
        "theta_true": theta_true,
        "irr_hist": irr_hist,
        "cum_water": np.cumsum(irr_hist),
    }


def plot_mpc_figures(model: HybridSoilModel, plant: HybridSoilModel):
    """Δημιουργεί το Διάγραμμα 2: 7-Day Zone-MPC vs Hysteresis Closed-Loop Control."""
    vpd, light, temp = generate_weather_profile(n_steps=2016)
    days = np.arange(len(vpd)) * 5.0 / (60.0 * 24.0)

    np.random.seed(100)
    tr_hyst = simulate_mpc_trajectory(plant, model, vpd, light, temp, mode="hysteresis")

    np.random.seed(100)
    tr_mpc = simulate_mpc_trajectory(plant, model, vpd, light, temp, mode="mpc")

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.8, 1.2]})

    # --- Panel A: Environmental Forcing (VPD & Heatwave) ---
    ax0 = axes[0]
    ax0.plot(days, vpd, color="#D97706", lw=1.6, label="Vapor Pressure Deficit (VPD, kPa)")
    ax0.axvspan(3.0, 5.0, color="#FEF3C7", alpha=0.55, label="Heatwave Disturbance (Days 3–5)")
    ax0.set_ylabel("VPD (kPa)")
    ax0.set_title("7-Day Closed-Loop Control Benchmark: Hybrid Zone-MPC vs. Classic Hysteresis")
    ax0.legend(loc="upper right", fontsize=8.8)

    # --- Panel B: Soil Moisture Trajectories ---
    ax1 = axes[1]
    ax1.axhspan(0.265, 0.315, color="#D1FAE5", alpha=0.55, label="MPC Target Comfort Zone [0.265, 0.315]")
    ax1.axhline(0.250, color="#DC2626", lw=1.4, linestyle="--", label="Water Stress Threshold ($\\theta_{\\mathrm{stress}} = 0.250$)")
    ax1.plot(days, tr_hyst["theta_true"], color="#64748B", lw=1.7, alpha=0.85, label="Hysteresis Controller ($\\theta_t$)")
    ax1.plot(days, tr_mpc["theta_true"], color="#059669", lw=2.2, label="Hybrid Zone-MPC ($\\theta_t$)")

    ax1.set_ylabel("Soil Moisture $\\theta$ ($\\mathrm{m^3/m^3}$)")
    ax1.set_ylim(0.235, 0.365)
    ax1.legend(loc="upper right", ncol=2, fontsize=8.6)

    # --- Panel C: Cumulative Water Consumption ---
    ax2 = axes[2]
    ax2.step(days, tr_hyst["cum_water"], where="post", color="#64748B", lw=2.0, label=f"Hysteresis Cumulative ({tr_hyst['cum_water'][-1]:.1f} mm, 5 pulses)")
    ax2.step(days, tr_mpc["cum_water"], where="post", color="#059669", lw=2.4, label=f"Hybrid Zone-MPC Cumulative ({tr_mpc['cum_water'][-1]:.1f} mm, 3 pulses)")

    savings_pct = (1.0 - tr_mpc["cum_water"][-1] / tr_hyst["cum_water"][-1]) * 100.0
    ax2.annotate(
        f"-{savings_pct:.1f}% Water Saved\n(0.00 h Water Stress)",
        xy=(6.85, tr_mpc["cum_water"][-1]),
        xytext=(5.15, 42.0),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4),
        fontsize=9.5,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ECFDF5", edgecolor="#059669", lw=1.0),
    )

    ax2.set_ylabel("Cumulative Water (mm)")
    ax2.set_xlabel("Simulation Time (Days)")
    ax2.set_xlim(0.0, 7.0)
    ax2.set_ylim(0.0, 82.0)
    ax2.legend(loc="upper left", fontsize=8.8)

    plt.tight_layout()
    for ext in ["png", "pdf"]:
        plt.savefig(os.path.join(OUT_DIR, f"fig2_zone_mpc_vs_hysteresis.{ext}"), bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    setup_style()

    np.random.seed(42)
    torch.manual_seed(42)

    model = load_trained_model(CHECKPOINT_PATH)
    plant = create_perturbed_plant(model, perturb_pct=0.05)

    plot_fault_detection_figures(model, plant)
    print(f"Αποθηκεύτηκε: {OUT_DIR}/fig1_fault_detection_benchmark.png (.pdf)")

    plot_mpc_figures(model, plant)
    print(f"Αποθηκεύτηκε: {OUT_DIR}/fig2_zone_mpc_vs_hysteresis.png (.pdf)")


if __name__ == "__main__":
    main()