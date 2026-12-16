import copy
import numpy as np
import torch

from export_to_c import HybridSoilModel, IRR_DECAY

CHECKPOINT_PATH = "m3_hybrid.pt"


def compute_roc_auc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Υπολογίζει το ακριβές ROC-AUC σε καθαρή NumPy (μέσω rank-sum / Mann-Whitney U)."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1)

    sorted_scores = y_score[order]
    i = 0
    while i < len(sorted_scores):
        j = i + 1
        while j < len(sorted_scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j

    pos_rank_sum = np.sum(ranks[y_true == 1])
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_trained_model(ckpt_path: str) -> HybridSoilModel:
    model = HybridSoilModel()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def create_perturbed_plant(model: HybridSoilModel, perturb_pct: float = 0.05) -> HybridSoilModel:
    """Δημιουργεί ένα 'πραγματικό' εικονικό φυτό με ±5% διαφορά παραμέτρων (sim-to-real mismatch)."""
    plant = copy.deepcopy(model)
    with torch.no_grad():
        for param in [plant.physics.raw_Z, plant.physics.raw_kd, plant.physics.a1, plant.physics.a2]:
            factor = 1.0 + float(np.random.uniform(-perturb_pct, perturb_pct))
            param.mul_(factor)
    return plant


def generate_nominal_run(plant: HybridSoilModel, n_steps: int = 2000, noise_std: float = 0.004) -> dict:
    """Προσομοιώνει n_steps (5-λεπτα) υγιούς λειτουργίας κλειστού βρόχου."""
    t_idx = np.arange(n_steps, dtype=np.float32)
    phase = 2.0 * np.pi * (t_idx % 288.0) / 288.0 - (np.pi / 2.0)

    light = np.clip(np.sin(phase), 0.0, 1.0).astype(np.float32)
    temp = (21.0 + 7.0 * np.sin(phase)).astype(np.float32)
    vpd = (0.5 + 1.3 * np.clip(np.sin(phase), 0.0, 1.0)).astype(np.float32)

    theta_true = np.zeros(n_steps, dtype=np.float32)
    theta_meas = np.zeros(n_steps, dtype=np.float32)
    irr_cmd = np.zeros(n_steps, dtype=np.float32)
    irr_actual = np.zeros(n_steps, dtype=np.float32)

    theta_curr = 0.34
    irr_cum = 0.0
    cooldown = 0

    with torch.no_grad():
        for t in range(n_steps):
            theta_true[t] = theta_curr
            meas = float(np.clip(theta_curr + np.random.normal(0.0, noise_std), 0.01, 0.60))
            theta_meas[t] = meas

            if cooldown > 0:
                cooldown -= 1
                cmd = 0.0
            elif meas < 0.25:
                cmd = 14.0
                cooldown = 6
            else:
                cmd = 0.0

            irr_cmd[t] = cmd
            irr_actual[t] = cmd
            irr_cum = IRR_DECAY * irr_cum + cmd

            theta_next, _ = plant.step(
                torch.tensor([theta_curr], dtype=torch.float32),
                torch.tensor([cmd], dtype=torch.float32),
                torch.tensor([irr_cum], dtype=torch.float32),
                torch.tensor([vpd[t]], dtype=torch.float32),
                torch.tensor([light[t]], dtype=torch.float32),
                torch.tensor([temp[t]], dtype=torch.float32),
            )
            theta_curr = float(theta_next.item())

    return {
        "theta_true": theta_true,
        "theta_meas": theta_meas,
        "irr_cmd": irr_cmd,
        "irr_actual": irr_actual,
        "vpd": vpd,
        "light": light,
        "temp": temp,
        "noise_std": noise_std,
    }


def inject_pump_clog(
    plant: HybridSoilModel,
    run: dict,
    fault_start: int = 800,
    fault_end: int = 1400,
) -> tuple[dict, np.ndarray, int]:
    """Σενάριο 1: Βουλωμένο σωληνάκι / καμένη αντλία."""
    mod = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in run.items()}
    n_steps = len(mod["theta_true"])
    y_true = np.zeros(n_steps, dtype=np.int32)

    theta_curr = float(mod["theta_true"][fault_start])
    irr_cum_actual = 0.0
    for k in range(fault_start):
        irr_cum_actual = IRR_DECAY * irr_cum_actual + float(mod["irr_actual"][k])

    cooldown = 0
    first_observable_step = -1

    with torch.no_grad():
        for t in range(fault_start, n_steps):
            mod["theta_true"][t] = theta_curr
            meas = float(np.clip(theta_curr + np.random.normal(0.0, mod["noise_std"]), 0.01, 0.60))
            mod["theta_meas"][t] = meas

            if cooldown > 0:
                cooldown -= 1
                cmd = 0.0
            elif meas < 0.25:
                cmd = 14.0
                cooldown = 6
            else:
                cmd = 0.0

            mod["irr_cmd"][t] = cmd
            is_clogged = (fault_start <= t < fault_end)
            actual = 0.0 if is_clogged else cmd
            mod["irr_actual"][t] = actual

            if is_clogged and cmd > 0.0 and first_observable_step == -1:
                first_observable_step = t + 1

            if first_observable_step != -1 and t >= first_observable_step and is_clogged:
                y_true[t] = 1

            irr_cum_actual = IRR_DECAY * irr_cum_actual + actual
            theta_next, _ = plant.step(
                torch.tensor([theta_curr], dtype=torch.float32),
                torch.tensor([actual], dtype=torch.float32),
                torch.tensor([irr_cum_actual], dtype=torch.float32),
                torch.tensor([mod["vpd"][t]], dtype=torch.float32),
                torch.tensor([mod["light"][t]], dtype=torch.float32),
                torch.tensor([mod["temp"][t]], dtype=torch.float32),
            )
            theta_curr = float(theta_next.item())

    return mod, y_true, first_observable_step


def inject_sensor_drift(
    run: dict,
    fault_start: int = 800,
    drift_per_hour: float = 0.0025,
) -> tuple[dict, np.ndarray, int]:
    """Σενάριο 2: Σταδιακή ολίσθηση χωρητικού αισθητήρα (+0.0025 m3/m3 ανά ώρα)."""
    mod = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in run.items()}
    n_steps = len(mod["theta_true"])
    y_true = np.zeros(n_steps, dtype=np.int32)

    for t in range(fault_start, n_steps):
        hours_elapsed = (t - fault_start) / 12.0
        bias = drift_per_hour * hours_elapsed
        mod["theta_meas"][t] = float(np.clip(mod["theta_meas"][t] + bias, 0.01, 0.60))
        y_true[t] = 1

    return mod, y_true, fault_start


def inject_pot_leak(
    plant: HybridSoilModel,
    run: dict,
    fault_start: int = 800,
) -> tuple[dict, np.ndarray, int]:
    """
    Σενάριο 3: Ρεαλιστική ρωγμή/διαρροή γλάστρας (αυξημένη αποστράγγιση k_d * 4 και μειωμένη συγκράτηση theta_fc).
    """
    leaking_plant = copy.deepcopy(plant)
    with torch.no_grad():
        leaking_plant.physics.raw_kd.add_(np.log(4.0))
        leaking_plant.physics.raw_delta_fc.sub_(1.5)  # Μείωση συγκράτησης πεδίου λόγω ρωγμής

    mod = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in run.items()}
    n_steps = len(mod["theta_true"])
    y_true = np.zeros(n_steps, dtype=np.int32)

    theta_curr = float(mod["theta_true"][fault_start])
    irr_cum = 0.0
    for k in range(fault_start):
        irr_cum = IRR_DECAY * irr_cum + float(mod["irr_actual"][k])

    cooldown = 0
    with torch.no_grad():
        for t in range(fault_start, n_steps):
            mod["theta_true"][t] = theta_curr
            meas = float(np.clip(theta_curr + np.random.normal(0.0, mod["noise_std"]), 0.01, 0.60))
            mod["theta_meas"][t] = meas
            y_true[t] = 1

            if cooldown > 0:
                cooldown -= 1
                cmd = 0.0
            elif meas < 0.25:
                cmd = 14.0
                cooldown = 6
            else:
                cmd = 0.0

            mod["irr_cmd"][t] = cmd
            mod["irr_actual"][t] = cmd
            irr_cum = IRR_DECAY * irr_cum + cmd

            theta_next, _ = leaking_plant.step(
                torch.tensor([theta_curr], dtype=torch.float32),
                torch.tensor([cmd], dtype=torch.float32),
                torch.tensor([irr_cum], dtype=torch.float32),
                torch.tensor([mod["vpd"][t]], dtype=torch.float32),
                torch.tensor([mod["light"][t]], dtype=torch.float32),
                torch.tensor([mod["temp"][t]], dtype=torch.float32),
            )
            theta_curr = float(theta_next.item())

    return mod, y_true, fault_start


def compute_anomaly_scores(
    model: HybridSoilModel,
    run: dict,
    horizon: int = 12,
    cusum_slack: float = 0.004,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Υπολογίζει 3 anomaly score arrays:
      1. fast_1step: 1-step innovation residual |theta_meas[t] - theta_pred[t|t-1]| (για απότομες βλάβες)
      2. slow_cusum: Two-sided CUSUM πάνω στο 12-step open-loop rollout residual (για drift & leaks)
      3. naive_scores: |theta_meas[t] - theta_meas[t-1]| (baseline χωρίς φυσικό μοντέλο)
    """
    n_steps = len(run["theta_meas"])
    fast_1step = np.zeros(n_steps, dtype=np.float32)
    slow_cusum = np.zeros(n_steps, dtype=np.float32)
    naive_scores = np.zeros(n_steps, dtype=np.float32)

    # Προϋπολογισμός irr_cum_cmd για όλα τα βήματα
    irr_cum_hist = np.zeros(n_steps, dtype=np.float32)
    acc = 0.0
    for t in range(n_steps):
        acc = IRR_DECAY * acc + float(run["irr_cmd"][t])
        irr_cum_hist[t] = acc

    cusum_pos = 0.0
    cusum_neg = 0.0

    with torch.no_grad():
        for t in range(1, n_steps):
            # --- 1. Fast 1-Step Residual ---
            theta_pred_1, _ = model.step(
                torch.tensor([run["theta_meas"][t - 1]], dtype=torch.float32),
                torch.tensor([run["irr_cmd"][t - 1]], dtype=torch.float32),
                torch.tensor([irr_cum_hist[t - 1]], dtype=torch.float32),
                torch.tensor([run["vpd"][t - 1]], dtype=torch.float32),
                torch.tensor([run["light"][t - 1]], dtype=torch.float32),
                torch.tensor([run["temp"][t - 1]], dtype=torch.float32),
            )
            fast_1step[t] = abs(float(run["theta_meas"][t]) - float(theta_pred_1.item()))

            # --- 2. Slow 12-Step Open-Loop Observer + Two-Sided CUSUM ---
            if t >= horizon:
                t0 = t - horizon
                theta_sim = float(run["theta_meas"][t0])
                for k in range(t0, t):
                    theta_next_k, _ = model.step(
                        torch.tensor([theta_sim], dtype=torch.float32),
                        torch.tensor([run["irr_cmd"][k]], dtype=torch.float32),
                        torch.tensor([irr_cum_hist[k]], dtype=torch.float32),
                        torch.tensor([run["vpd"][k]], dtype=torch.float32),
                        torch.tensor([run["light"][k]], dtype=torch.float32),
                        torch.tensor([run["temp"][k]], dtype=torch.float32),
                    )
                    theta_sim = float(theta_next_k.item())

                res_12 = float(run["theta_meas"][t]) - theta_sim
                cusum_pos = max(0.0, cusum_pos + res_12 - cusum_slack)
                cusum_neg = max(0.0, cusum_neg - res_12 - cusum_slack)
                slow_cusum[t] = max(cusum_pos, cusum_neg)

            # --- 3. Naive Baseline ---
            naive_scores[t] = abs(float(run["theta_meas"][t]) - float(run["theta_meas"][t - 1]))

    return fast_1step, slow_cusum, naive_scores


def evaluate_detection(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    detect_from_step: int,
) -> tuple[float, float]:
    auc = compute_roc_auc_numpy(y_true, scores)

    if detect_from_step < 0 or detect_from_step >= len(scores):
        return auc, float("inf")

    post_fault = scores[detect_from_step:]
    hits = np.where(post_fault > threshold)[0]
    ttd_minutes = float(hits[0] * 5.0) if len(hits) > 0 else float("inf")
    return auc, ttd_minutes


def main():
    np.random.seed(42)
    torch.manual_seed(42)

    model = load_trained_model(CHECKPOINT_PATH)
    plant = create_perturbed_plant(model, perturb_pct=0.05)

    # 1. Υγιές run για βαθμονόμηση κατωφλίων συναγερμού (99.5th percentile -> 0.5% FAR)
    nominal_run = generate_nominal_run(plant, n_steps=2000)
    nom_fast, nom_slow, nom_naive = compute_anomaly_scores(model, nominal_run)

    tau_fast = float(np.percentile(nom_fast[15:], 99.5))
    tau_slow = float(np.percentile(nom_slow[15:], 99.5))
    tau_naive = float(np.percentile(nom_naive[15:], 99.5))

    # Ενοποιημένο κανονικοποιημένο score: max(fast / tau_fast, slow / tau_slow) > 1.0
    print(f"Alarm Thresholds (99.5th pct, 0.5% FAR):")
    print(f"  1-Step Fast Residual : {tau_fast:.5f}")
    print(f"  12-Step CUSUM Observer: {tau_slow:.5f}")
    print(f"  Naive Diff Baseline  : {tau_naive:.5f}\n")

    scenarios = {
        "1. Pump / Tubing Clog": inject_pump_clog(plant, nominal_run, fault_start=800, fault_end=1400),
        "2. Sensor Drift (+0.0025/hr)": inject_sensor_drift(nominal_run, fault_start=800, drift_per_hour=0.0025),
        "3. Pot Leak (Crack + Drainage)": inject_pot_leak(plant, nominal_run, fault_start=800),
    }

    for name, (fault_run, y_true, obs_step) in scenarios.items():
        s_fast, s_slow, s_naive = compute_anomaly_scores(model, fault_run)
        # Συνδυασμένο Dual-Horizon score (κανονικοποιημένο ως προς το κατώφλι 0.5% FAR κάθε καναλιού)
        s_dual = np.maximum(s_fast / tau_fast, s_slow / tau_slow)

        auc_dual, ttd_dual = evaluate_detection(y_true, s_dual, threshold=1.0, detect_from_step=obs_step)
        auc_naive, ttd_naive = evaluate_detection(y_true, s_naive, threshold=tau_naive, detect_from_step=obs_step)

        print(f"=== {name} ===")
        print(f"  Dual-Horizon Hybrid -> ROC-AUC: {auc_dual:.4f} | Time-to-Detection: {ttd_dual:.1f} min")
        print(f"  Naive Baseline      -> ROC-AUC: {auc_naive:.4f} | Time-to-Detection: {ttd_naive:.1f} min\n")


if __name__ == "__main__":
    main()