import csv
import numpy as np
from datetime import datetime, timedelta

def generate_environment(n_steps: int, dt_sec: int = 300, seed: int = 42):
    rng = np.random.Generator(np.random.PCG64(seed))
    t_hours = np.arange(n_steps) * (dt_sec / 3600.0)
    start_time = datetime(2026, 12, 1, 0, 0, 0)
    timestamps = np.array([
        (start_time + timedelta(seconds=i * dt_sec)).strftime('%Y-%m-%d %H:%M:%S')
        for i in range(n_steps)
    ])
    diurnal = -np.cos(2 * np.pi * (t_hours - 6.0) / 24.0)
    synoptic = np.sin(2 * np.pi * t_hours / (24.0 * 5.5))
    
    temp_c = 20.0 + 4.5 * diurnal + 2.0 * synoptic + rng.normal(0.0, 0.2, n_steps)
    rh_pct = np.clip(62.0 - 14.0 * diurnal - 5.0 * synoptic + rng.normal(0.0, 1.0, n_steps), 25.0, 95.0)
    hour_of_day = t_hours % 24.0
    day_mask = (hour_of_day >= 6.5) & (hour_of_day <= 18.5)
    solar_curve = np.zeros(n_steps)
    solar_curve[day_mask] = np.sin(np.pi * (hour_of_day[day_mask] - 6.5) / 12.0)
    clouds = np.clip(1.0 - 0.35 * np.abs(rng.normal(0.0, 0.5, n_steps)), 0.2, 1.0)
    lux = np.maximum(0.0, 45000 * (solar_curve ** 1.3) * clouds)

    
    return timestamps, temp_c, rh_pct, lux

def generate_irrigation_schedule(pot_id: str, n_steps: int, dt_sec: int = 300) -> np.ndarray:
    irrigation_mm = np.zeros(n_steps)
    steps_per_day = int(86400 // dt_sec)

    if pot_id in ('A1', 'A2'):
        # Τακτικό πότισμα κάθε 4 ημέρες στις 08:00 (18 mm)
        for day in range(1, 28, 4):
            idx = day * steps_per_day + int(8 * 3600 // dt_sec)
            if idx < n_steps:
                irrigation_mm[idx] = 18.0

    elif pot_id in ('B1', 'B2'):
        # Άτακτα διαστήματα & έντονα ποτίσματα (ενεργοποιούν drainage)
        events = [
            (1, 10.0), (3, 28.0), (8, 12.0),
            (11, 32.0), (17, 15.0), (20, 26.0), (25, 14.0)
        ]
        for day, amount in events:
            idx = day * steps_per_day + int(9 * 3600 // dt_sec)
            if idx < n_steps:
                irrigation_mm[idx] = amount

    elif pot_id in ('C1', 'C2'):
        # Αραιά ποτίσματα με μεγάλους κύκλους ξήρανσης
        events = [(0, 30.0), (9, 25.0), (19, 22.0)]
        for day, amount in events:
            idx = day * steps_per_day + int(7 * 3600 // dt_sec)
            if idx < n_steps:
                irrigation_mm[idx] = amount

    return irrigation_mm    

def simulate_pot(
    pot_id: str,
    temp_c: np.ndarray,
    rh_pct: np.ndarray,
    lux: np.ndarray,
    irrigation_mm: np.ndarray,
    dt_sec: int = 300,
    seed: int = 100
):
    rng = np.random.default_rng(seed)
    n_steps = len(temp_c)

    # 1. Υπολογισμός VPD (kPa) & κανονικοποιημένου φωτός L [0, 1]
    es_kpa = 0.6108 * np.exp((17.27 * temp_c) / (temp_c + 237.3))
    vpd_kpa = np.maximum(0.0, es_kpa * (1.0 - rh_pct / 100.0))
    light_norm = np.clip(lux / 45000.0, 0.0, 1.0)

    # 2. Φυσικές παράμετροι δοχείου & εδάφους (mm και m³/m³)
    Z = 150.0          # Ενεργό βάθος εδάφους (150 mm = 15 cm)
    theta_r = 0.06     # Residual water content
    theta_fc = 0.30    # Field capacity (όριο αποστράγγισης)
    theta_sat = 0.45   # Saturation (μέγιστη χωρητικότητα)
    k_d = 0.035        # Συντελεστής αποστράγγισης ανά βήμα
    a0, a1, a2 = -2.2, 0.85, 0.90  # Παράμετροι δυναμικής εξάτμισης
    p = 1.4            # Εκθέτης μείωσης εξάτμισης

    # 3. Αρχικοποίηση πινάκων εξόδου και κρυφών καταστάσεων
    theta_true = np.zeros(n_steps)
    theta = 0.36 if pot_id in ('C1', 'C2') else 0.24
    w_surf = 0.0                 # Επιφανειακή δεξαμενή νερού (mm)
    t_soil = float(temp_c[0])    # Θερμοκρασία εδάφους (°C)
    k_inf = 0.30                 # Ρυθμός διήθησης (~15-20 min lag)

    # 4. Χρονική προσομοίωση (Sub-stepping 5 βημάτων του 1 λεπτού)
    sub_steps = 5
    for t in range(n_steps):
        w_surf += irrigation_mm[t]
        t_soil = 0.96 * t_soil + 0.04 * temp_c[t]

        # Potential evaporation (mm ανά 5λεπτο)
        raw_ep = a0 + a1 * vpd_kpa[t] + a2 * light_norm[t]
        ep_step = np.log1p(np.exp(raw_ep)) * 0.045  # softplus

        # Unmodeled physics 2: μη-γραμμική επίδραση θερμοκρασίας εδάφους
        soil_thermal_factor = 1.0 + 0.0025 * ((t_soil - 20.0) ** 2)

        for _ in range(sub_steps):
            # Unmodeled physics 1: σταδιακή διήθηση από επιφάνεια
            q_inf = (k_inf / sub_steps) * w_surf
            w_surf -= q_inf

            # Soil moisture stress factor f(theta)
            f_theta = np.clip((theta - theta_r) / (theta_fc - theta_r), 0.0, 1.0) ** p

            # Εξάτμιση & Αποστράγγιση ανά sub-step
            evap = (ep_step / sub_steps) * f_theta * soil_thermal_factor
            drain = (k_d / sub_steps) * max(0.0, theta - theta_fc) * Z

            # Ισοζύγιο μάζας: Z * d(theta) = q_inf - evap - drain
            d_theta = (q_inf - evap - drain) / Z
            theta = float(np.clip(theta + d_theta, theta_r, theta_sat))

        theta_true[t] = theta

    # 5. Δημιουργία θορυβώδους μέτρησης αισθητήρα (theta_raw)
    noise_sigma = 0.005 if pot_id in ('A1', 'B1', 'C1') else 0.012
    theta_raw = np.clip(theta_true + rng.normal(0.0, noise_sigma, n_steps), 0.0, 0.60)
    quality_flag = np.zeros(n_steps, dtype=int)

    return theta_raw, theta_true, vpd_kpa, quality_flag

n_steps = 28 * 288  # 28 ημέρες, 5 λεπτά ανά βήμα (288 βήματα ανά ημέρα)
pots = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2']

# 1. Αποθήκευση των κοινών περιβαλλοντικών arrays
timestamps, temp_c, rh_pct, lux = generate_environment(n_steps=n_steps)

with open('data.csv', mode='w', newline='') as file:
    fieldnames = [
        'timestamp', 'pot_id', 'theta_raw', 'theta_true', 'temp_c',
        'rh_pct', 'lux', 'irrigation_mm', 'vpd_kpa', 'quality_flag', 'split'
    ]
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()

    for i, pot_id in enumerate(pots):
        # 2. Αποθήκευση ποτίσματος & αποτελεσμάτων προσομοίωσης ανά δοχείο
        irrigation_mm = generate_irrigation_schedule(pot_id=pot_id, n_steps=n_steps)
        theta_raw, theta_true, vpd_kpa, quality_flag = simulate_pot(
            pot_id=pot_id,
            temp_c=temp_c,
            rh_pct=rh_pct,
            lux=lux,
            irrigation_mm=irrigation_mm,
            seed=100 + i
        )

        # 3. Ισορροπημένος διαχωρισμός ανά δοχείο (1 από κάθε συνθήκη στο train, 1 στο test)
        split = 'train' if pot_id in ('A1', 'B1', 'C1') else 'test'

        # 4. Κατασκευή όλων των rows του δοχείου και μαζική εγγραφή
        rows = [
            {
                'timestamp': timestamps[t],
                'pot_id': pot_id,
                'theta_raw': f"{theta_raw[t]:.4f}",
                'theta_true': f"{theta_true[t]:.4f}",
                'temp_c': f"{temp_c[t]:.2f}",
                'rh_pct': f"{rh_pct[t]:.2f}",
                'lux': f"{lux[t]:.1f}",
                'irrigation_mm': f"{irrigation_mm[t]:.2f}",
                'vpd_kpa': f"{vpd_kpa[t]:.3f}",
                'quality_flag': quality_flag[t],
                'split': split,
            }
            for t in range(n_steps)
        ]
        writer.writerows(rows)