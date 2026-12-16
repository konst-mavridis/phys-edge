import copy
import numpy as np
import torch

from export_to_c import HybridSoilModel, IRR_DECAY

CHECKPOINT_PATH = "m3_hybrid.pt"


def load_trained_model(ckpt_path: str) -> HybridSoilModel:
    model = HybridSoilModel()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def create_perturbed_plant(model: HybridSoilModel, perturb_pct: float = 0.05) -> HybridSoilModel:
    """Εικονικό φυτό με ±5% διαφορά φυσικών παραμέτρων από το εσωτερικό μοντέλο του ελεγκτή."""
    plant = copy.deepcopy(model)
    with torch.no_grad():
        for param in [plant.physics.raw_Z, plant.physics.raw_kd, plant.physics.a1, plant.physics.a2]:
            factor = 1.0 + float(np.random.uniform(-perturb_pct, perturb_pct))
            param.mul_(factor)
    return plant


def generate_weather_profile(n_steps: int = 2016) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    7 ημέρες (2016 βήματα x 5 min):
      - Ημέρες 1-3: Κανονικός καιρός
      - Ημέρες 4-5: Έντονος καύσωνας (VPD έως ~3.0 kPa, T έως 36°C)
      - Ημέρες 6-7: Συννεφιά / δροσιά
    """
    t = np.arange(n_steps, dtype=np.float32)
    day_phase = 2.0 * np.pi * (t % 288.0) / 288.0 - (np.pi / 2.0)

    heatwave = np.where((t >= 864) & (t < 1440), 1.65, 1.0).astype(np.float32)
    cloudy = np.where(t >= 1440, 0.55, 1.0).astype(np.float32)
    env_scale = heatwave * cloudy

    light = np.clip(np.sin(day_phase) * cloudy, 0.0, 1.0).astype(np.float32)
    temp = (20.5 + 9.0 * np.sin(day_phase) * env_scale).astype(np.float32)
    vpd = (0.45 + 1.50 * np.clip(np.sin(day_phase), 0.0, 1.0) * env_scale).astype(np.float32)
    return vpd, light, temp


def zone_mpc_select_action(
    model: HybridSoilModel,
    theta_init: float,
    irr_cum_init: float,
    t_step: int,
    vpd_curr: float,
    light_curr: float,
    temp_curr: float,
    zone_low: float = 0.265,
    zone_high: float = 0.315,
    theta_stress: float = 0.250,
    theta_fc: float = 0.482,
    horizon: int = 12,
) -> float:
    """
    Zone-MPC με Pump Switching Penalty (Receding Horizon = 12 βήματα = 1 ώρα).
    """
    candidate_doses = [0.0, 6.0, 10.0, 14.0, 18.0]
    best_cost = float("inf")
    best_u = 0.0

    w_zone = 40.0     # Πέναλτι εξόδου από τη ζώνη άνεσης [0.265, 0.315]
    w_stress = 300.0  # Πολύ βαρύ πέναλτι κάτω από το όριο stress (0.250)
    w_drain = 100.0   # Πέναλτι σπατάλης πάνω από το field capacity
    w_water = 0.015   # Κόστος νερού (mm)
    w_switch = 0.065  # Κόστος ενεργοποίησης ρελέ/αντλίας (αποτρέπει το micro-dosing)

    # Κλιμάκωση ημέρας για πρόβλεψη trend στην επόμενη 1 ώρα (από εσωτερικό ρολόι RTC)
    phase_now = 2.0 * np.pi * (t_step % 288.0) / 288.0 - (np.pi / 2.0)
    sin_now = max(0.15, float(np.sin(phase_now)))

    with torch.no_grad():
        for u0 in candidate_doses:
            theta_sim = theta_init
            irr_cum_sim = irr_cum_init
            cost = w_water * u0 + (w_switch if u0 > 0.0 else 0.0)

            for k in range(horizon):
                u_k = u0 if k == 0 else 0.0
                irr_cum_sim = IRR_DECAY * irr_cum_sim + u_k

                # Πρόβλεψη VPD & φωτός k βήματα μπροστά με βάση την ημερήσια καμπύλη
                phase_k = 2.0 * np.pi * ((t_step + k) % 288.0) / 288.0 - (np.pi / 2.0)
                ratio = max(0.0, float(np.sin(phase_k))) / sin_now
                ratio = float(np.clip(ratio, 0.2, 1.4))
                vpd_k = vpd_curr * ratio
                light_k = float(np.clip(light_curr * ratio, 0.0, 1.0))

                theta_next, _ = model.step(
                    torch.tensor([theta_sim], dtype=torch.float32),
                    torch.tensor([u_k], dtype=torch.float32),
                    torch.tensor([irr_cum_sim], dtype=torch.float32),
                    torch.tensor([vpd_k], dtype=torch.float32),
                    torch.tensor([light_k], dtype=torch.float32),
                    torch.tensor([temp_curr], dtype=torch.float32),
                )
                theta_sim = float(theta_next.item())

                # Zone deadband error (μηδέν μέσα στο [0.265, 0.315])
                low_viol = max(0.0, zone_low - theta_sim)
                high_viol = max(0.0, theta_sim - zone_high)
                zone_err = low_viol ** 2 + high_viol ** 2

                stress_pen = max(0.0, theta_stress - theta_sim) ** 2
                drain_pen = max(0.0, theta_sim - theta_fc) ** 2

                cost += w_zone * zone_err + w_stress * stress_pen + w_drain * drain_pen

            if cost < best_cost:
                best_cost = cost
                best_u = u0

    return best_u


def run_closed_loop(
    plant: HybridSoilModel,
    controller_model: HybridSoilModel,
    vpd: np.ndarray,
    light: np.ndarray,
    temp: np.ndarray,
    mode: str = "hysteresis",
    noise_std: float = 0.004,
) -> dict:
    """Εκτελεί προσομοίωση 7 ημερών για 'hysteresis' ή 'mpc'."""
    n_steps = len(vpd)
    theta_true = np.zeros(n_steps, dtype=np.float32)
    theta_meas = np.zeros(n_steps, dtype=np.float32)
    irr_hist = np.zeros(n_steps, dtype=np.float32)

    theta_curr = 0.30
    irr_cum = 0.0
    cooldown = 0
    theta_fc_est = float(controller_model.physics.theta_fc.detach().item())

    with torch.no_grad():
        for t in range(n_steps):
            theta_true[t] = theta_curr
            meas = float(np.clip(theta_curr + np.random.normal(0.0, noise_std), 0.01, 0.60))
            theta_meas[t] = meas

            if cooldown > 0:
                cooldown -= 1
                u = 0.0
            elif mode == "hysteresis":
                if meas < 0.255:
                    u = 14.0
                    cooldown = 6  # 30 min cooldown
                else:
                    u = 0.0
            elif mode == "mpc":
                u = zone_mpc_select_action(
                    controller_model,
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
                    cooldown = 4  # 20 min cooldown διήθησης
            else:
                raise ValueError(f"Άγνωστο mode: {mode}")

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

    total_water_mm = float(np.sum(irr_hist))
    pump_activations = int(np.sum(irr_hist > 0.0))
    stress_steps = int(np.sum(theta_true < 0.250))
    stress_hours = stress_steps * 5.0 / 60.0
    # Zone violation RMSE (0 μέσα στη ζώνη [0.265, 0.315])
    zone_viol = np.maximum(0.0, 0.265 - theta_true) + np.maximum(0.0, theta_true - 0.315)
    zone_rmse = float(np.sqrt(np.mean(zone_viol ** 2)))

    return {
        "total_water_mm": total_water_mm,
        "pump_activations": pump_activations,
        "stress_hours": stress_hours,
        "zone_rmse": zone_rmse,
        "theta_min": float(np.min(theta_true)),
        "theta_max": float(np.max(theta_true)),
    }


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    model = load_trained_model(CHECKPOINT_PATH)
    plant = create_perturbed_plant(model, perturb_pct=0.05)
    vpd, light, temp = generate_weather_profile(n_steps=2016)

    np.random.seed(100)
    res_hyst = run_closed_loop(plant, model, vpd, light, temp, mode="hysteresis")

    np.random.seed(100)
    res_mpc = run_closed_loop(plant, model, vpd, light, temp, mode="mpc")

    print("=== 7-Day Zone-MPC vs Hysteresis (Severe Heatwave VPD ~ 3.0 kPa) ===\n")
    header = f"{'Metric':<28} | {'Hysteresis':>12} | {'Zone-MPC':>12} | {'Change':>10}"
    print(header)
    print("-" * len(header))

    water_diff = (res_mpc["total_water_mm"] - res_hyst["total_water_mm"]) / res_hyst["total_water_mm"] * 100.0
    print(f"{'Total Water Used (mm)':<28} | {res_hyst['total_water_mm']:>12.1f} | {res_mpc['total_water_mm']:>12.1f} | {water_diff:>+9.1f}%")
    print(f"{'Water Stress Time (hours)':<28} | {res_hyst['stress_hours']:>12.2f} | {res_mpc['stress_hours']:>12.2f} | {res_mpc['stress_hours'] - res_hyst['stress_hours']:>+9.2f}h")
    print(f"{'Comfort Zone RMSE':<28} | {res_hyst['zone_rmse']:>12.4f} | {res_mpc['zone_rmse']:>12.4f} | {(res_mpc['zone_rmse'] - res_hyst['zone_rmse']):>+10.4f}")
    print(f"{'Pump Activations (count)':<28} | {res_hyst['pump_activations']:>12d} | {res_mpc['pump_activations']:>12d} | {res_mpc['pump_activations'] - res_hyst['pump_activations']:>+10d}")
    print(f"{'Moisture Range [min, max]':<28} | [{res_hyst['theta_min']:.3f},{res_hyst['theta_max']:.3f}] | [{res_mpc['theta_min']:.3f},{res_mpc['theta_max']:.3f}] |")


if __name__ == "__main__":
    main()