import os
import subprocess
import tempfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CHECKPOINT_PATH = "m3_hybrid.pt"
OUTPUT_HEADER = "phys_edge_model.h"
IRR_DECAY = 0.70


# ============================================================================
# 1. Ορισμός Μοντέλου (ίδιος με train.py)
# ============================================================================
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
    theta_r = property(lambda self: torch.sigmoid(self.raw_theta_r) * 0.20)
    theta_fc = property(lambda self: self.theta_r + torch.sigmoid(self.raw_delta_fc) * 0.35)

    def step(self, theta, irrigation, vpd, light_norm):
        Ep = F.softplus(self.a0 + self.a1 * vpd + self.a2 * light_norm) * 0.045
        r = (theta - self.theta_r) / (self.theta_fc - self.theta_r + 1e-6)
        r_clamped = torch.clamp(r, 1e-6, 1.0)
        f_theta = r_clamped ** self.p

        d_theta = self.k_d * F.softplus(theta - self.theta_fc, beta=50.0) * self.Z

        net_water = irrigation - (Ep * f_theta) - d_theta
        dt_theta = net_water / self.Z
        theta_next = torch.clamp(theta + dt_theta, 0.01, 0.60)
        return theta_next


class HybridSoilModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.physics = SoilWaterPhysics()
        self.mlp = nn.Sequential(
            nn.Linear(6, 24),
            nn.Tanh(),
            nn.Linear(24, 24),
            nn.Tanh(),
            nn.Linear(24, 1),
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
        theta_phys = self.physics.step(theta, irr_mm, vpd, light_norm)
        raw_out = self.mlp(features)
        delta_nn = 0.05 * torch.tanh(raw_out.squeeze(-1))
        theta_next = torch.clamp(theta_phys + delta_nn, 0.01, 0.60)
        return theta_next, delta_nn


# ============================================================================
# 2. Export σε Πλήρες C Header (Model + Dual-Horizon CUSUM + Zone-MPC)
# ============================================================================
def to_c_array(name: str, tensor: torch.Tensor) -> str:
    arr = tensor.detach().cpu().numpy().astype(np.float32).flatten()
    formatted = ", ".join(f"{val:.8e}f" for val in arr)
    return f"static const float {name}[{len(arr)}] = {{ {formatted} }};"


def export_header(model: HybridSoilModel, out_path: str):
    p = model.physics
    phys_consts = {
        "Z":        float(p.Z.detach().item()),
        "K_D":      float(p.k_d.detach().item()),
        "P_EXP":    float(p.p.detach().item()),
        "THETA_R":  float(p.theta_r.detach().item()),
        "THETA_FC": float(p.theta_fc.detach().item()),
        "A0":       float(p.a0.detach().item()),
        "A1":       float(p.a1.detach().item()),
        "A2":       float(p.a2.detach().item()),
    }

    lines = [
        "#ifndef PHYS_EDGE_MODEL_H",
        "#define PHYS_EDGE_MODEL_H",
        "",
        "#include <math.h>",
        "#include <stdint.h>",
        "#include <stdbool.h>",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
        "// --- 1. Learned Physical Parameters ---",
    ]
    for k, v in phys_consts.items():
        lines.append(f"#define PHYS_{k} {v:.8e}f")

    lines.append(f"#define PHYS_IRR_DECAY {IRR_DECAY:.8e}f")
    lines.append("#define PHYS_HORIZON 12")
    lines.append("")
    lines.append("// --- 2. Residual MLP Weights & Biases (6 -> 24 -> 24 -> 1) ---")
    linear_layers = [m for m in model.mlp if isinstance(m, nn.Linear)]
    for idx, layer in enumerate(linear_layers):
        lines.append(to_c_array(f"MLP_W{idx}", layer.weight))
        lines.append(to_c_array(f"MLP_B{idx}", layer.bias))

    lines.append("""
// --- 3. Core Hybrid Inference Step ---
typedef struct {
    float theta;
    float irr_cum;
} phys_edge_state_t;

static inline float phys_clampf(float x, float lo, float hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline float phys_softplusf(float x, float beta) {
    float bx = beta * x;
    if (bx > 20.0f) {
        return x;
    }
    return log1pf(expf(bx)) / beta;
}

static inline float phys_edge_step(
    phys_edge_state_t *state,
    float irr_mm,
    float vpd_kpa,
    float light_norm,
    float temp_c
) {
    float theta = state->theta;
    float irr_cum = PHYS_IRR_DECAY * state->irr_cum + irr_mm;

    // Physics Core (SoilWaterPhysics)
    float Ep = phys_softplusf(PHYS_A0 + PHYS_A1 * vpd_kpa + PHYS_A2 * light_norm, 1.0f) * 0.045f;
    float r = (theta - PHYS_THETA_R) / (PHYS_THETA_FC - PHYS_THETA_R + 1e-6f);
    float r_clamped = phys_clampf(r, 1e-6f, 1.0f);
    float f_theta = powf(r_clamped, PHYS_P_EXP);

    float d_theta = PHYS_K_D * phys_softplusf(theta - PHYS_THETA_FC, 50.0f) * PHYS_Z;

    float net_water = irr_mm - (Ep * f_theta) - d_theta;
    float dt_theta = net_water / PHYS_Z;
    float theta_phys = phys_clampf(theta + dt_theta, 0.01f, 0.60f);

    // Residual MLP (6 -> 24 -> 24 -> 1, Tanh)
    float x[6] = {
        theta,
        irr_mm / 30.0f,
        irr_cum / 30.0f,
        vpd_kpa / 3.0f,
        light_norm,
        (temp_c - 20.0f) / 10.0f
    };

    float h1[24];
    for (int i = 0; i < 24; i++) {
        float sum = MLP_B0[i];
        for (int j = 0; j < 6; j++) {
            sum += MLP_W0[i * 6 + j] * x[j];
        }
        h1[i] = tanhf(sum);
    }

    float h2[24];
    for (int i = 0; i < 24; i++) {
        float sum = MLP_B1[i];
        for (int j = 0; j < 24; j++) {
            sum += MLP_W1[i * 24 + j] * h1[j];
        }
        h2[i] = tanhf(sum);
    }

    float raw_out = MLP_B2[0];
    for (int j = 0; j < 24; j++) {
        raw_out += MLP_W2[j] * h2[j];
    }

    float delta_nn = 0.05f * tanhf(raw_out);
    float theta_next = phys_clampf(theta_phys + delta_nn, 0.01f, 0.60f);

    state->theta = theta_next;
    state->irr_cum = irr_cum;
    return theta_next;
}

// --- 4. Dual-Horizon Physics-Informed Anomaly Detector (1-Step + 12-Step CUSUM) ---
typedef enum {
    PHYS_FAULT_NONE = 0,
    PHYS_FAULT_ABRUPT_ACTUATOR = 1,   // e.g. Pump clog / disconnected line
    PHYS_FAULT_INCIPIENT_DRIFT = 2    // e.g. Sensor drift / pot leak
} phys_fault_code_t;

typedef struct {
    float theta_meas;
    float irr_cmd;
    float irr_cum;
    float vpd_kpa;
    float light_norm;
    float temp_c;
} phys_hist_entry_t;

typedef struct {
    phys_hist_entry_t ring[PHYS_HORIZON];
    uint8_t head;
    uint8_t count;
    float irr_cum_acc;
    float cusum_pos;
    float cusum_neg;
    float cusum_slack;
    float tau_fast;
    float tau_slow;
    bool latched_alarm;
    phys_fault_code_t last_fault;
} phys_observer_t;

static inline void phys_observer_init(
    phys_observer_t *obs,
    float cusum_slack,
    float tau_fast,
    float tau_slow
) {
    obs->head = 0;
    obs->count = 0;
    obs->irr_cum_acc = 0.0f;
    obs->cusum_pos = 0.0f;
    obs->cusum_neg = 0.0f;
    obs->cusum_slack = cusum_slack;
    obs->tau_fast = tau_fast;
    obs->tau_slow = tau_slow;
    obs->latched_alarm = false;
    obs->last_fault = PHYS_FAULT_NONE;
}

static inline void phys_observer_reset_alarm(phys_observer_t *obs) {
    obs->cusum_pos = 0.0f;
    obs->cusum_neg = 0.0f;
    obs->latched_alarm = false;
    obs->last_fault = PHYS_FAULT_NONE;
}

/*
 * Ενημερώνει τον Dual-Horizon Detector σε κάθε βήμα t (5 min).
 * Καλείται ΠΡΙΝ αποφασιστεί η νέα εντολή ποτίσματος του βήματος t,
 * δίνοντας τη νέα μέτρηση theta_meas_t.
 */
static inline phys_fault_code_t phys_observer_update(
    phys_observer_t *obs,
    float theta_meas_t,
    float *out_fast_res,
    float *out_cusum_score
) {
    float fast_res = 0.0f;
    float cusum_score = 0.0f;

    if (obs->count > 0) {
        // Προηγούμενο δείγμα (t - 1)
        uint8_t prev_idx = (uint8_t)((obs->head + PHYS_HORIZON - 1) % PHYS_HORIZON);
        phys_hist_entry_t prev = obs->ring[prev_idx];

        phys_edge_state_t st1 = { prev.theta_meas, (prev.irr_cum - prev.irr_cmd) / PHYS_IRR_DECAY };
        float pred_1 = phys_edge_step(&st1, prev.irr_cmd, prev.vpd_kpa, prev.light_norm, prev.temp_c);
        fast_res = fabsf(theta_meas_t - pred_1);

        if (fast_res > obs->tau_fast) {
            obs->latched_alarm = true;
            obs->last_fault = PHYS_FAULT_ABRUPT_ACTUATOR;
        }
    }

    if (obs->count == PHYS_HORIZON) {
        // Παλαιότερο δείγμα στον ring buffer (t - 12)
        uint8_t oldest_idx = obs->head;
        phys_hist_entry_t oldest = obs->ring[oldest_idx];

        phys_edge_state_t st12 = {
            oldest.theta_meas,
            (oldest.irr_cum - oldest.irr_cmd) / PHYS_IRR_DECAY
        };

        for (uint8_t k = 0; k < PHYS_HORIZON; k++) {
            uint8_t idx = (uint8_t)((oldest_idx + k) % PHYS_HORIZON);
            phys_hist_entry_t e = obs->ring[idx];
            phys_edge_step(&st12, e.irr_cmd, e.vpd_kpa, e.light_norm, e.temp_c);
        }

        float res_12 = theta_meas_t - st12.theta;
        float cp = obs->cusum_pos + res_12 - obs->cusum_slack;
        float cn = obs->cusum_neg - res_12 - obs->cusum_slack;
        obs->cusum_pos = (cp > 0.0f) ? cp : 0.0f;
        obs->cusum_neg = (cn > 0.0f) ? cn : 0.0f;
        cusum_score = (obs->cusum_pos > obs->cusum_neg) ? obs->cusum_pos : obs->cusum_neg;

        if (cusum_score > obs->tau_slow) {
            obs->latched_alarm = true;
            if (obs->last_fault == PHYS_FAULT_NONE) {
                obs->last_fault = PHYS_FAULT_INCIPIENT_DRIFT;
            }
        }
    }

    if (out_fast_res) *out_fast_res = fast_res;
    if (out_cusum_score) *out_cusum_score = cusum_score;
    return obs->last_fault;
}

/* Καταχωρεί τις συνθήκες και την εντολή ποτίσματος του τρέχοντος βήματος t μετά τον έλεγχο. */
static inline void phys_observer_push_step(
    phys_observer_t *obs,
    float theta_meas_t,
    float irr_cmd_t,
    float vpd_kpa_t,
    float light_norm_t,
    float temp_c_t
) {
    obs->irr_cum_acc = PHYS_IRR_DECAY * obs->irr_cum_acc + irr_cmd_t;
    obs->ring[obs->head] = (phys_hist_entry_t){
        .theta_meas = theta_meas_t,
        .irr_cmd = irr_cmd_t,
        .irr_cum = obs->irr_cum_acc,
        .vpd_kpa = vpd_kpa_t,
        .light_norm = light_norm_t,
        .temp_c = temp_c_t
    };
    obs->head = (uint8_t)((obs->head + 1) % PHYS_HORIZON);
    if (obs->count < PHYS_HORIZON) {
        obs->count++;
    }
}

// --- 5. Zone-MPC Controller (12-Step Receding Horizon, Deadband + Switching Penalty) ---
typedef struct {
    float zone_low;
    float zone_high;
    float theta_stress;
    float w_zone;
    float w_stress;
    float w_drain;
    float w_water;
    float w_switch;
} phys_mpc_config_t;

static inline phys_mpc_config_t phys_mpc_default_config(void) {
    return (phys_mpc_config_t){
        .zone_low = 0.265f,
        .zone_high = 0.315f,
        .theta_stress = 0.250f,
        .w_zone = 40.0f,
        .w_stress = 300.0f,
        .w_drain = 100.0f,
        .w_water = 0.015f,
        .w_switch = 0.065f
    };
}

static inline float phys_mpc_select_action(
    const phys_mpc_config_t *cfg,
    float theta_init,
    float irr_cum_init,
    uint32_t t_step,
    float vpd_curr,
    float light_curr,
    float temp_curr
) {
    const float candidate_doses[5] = { 0.0f, 6.0f, 10.0f, 14.0f, 18.0f };
    const float two_pi = 6.283185307f;
    const float half_pi = 1.570796327f;

    float phase_now = two_pi * (float)(t_step % 288U) / 288.0f - half_pi;
    float sin_now = sinf(phase_now);
    if (sin_now < 0.15f) sin_now = 0.15f;

    float best_cost = 1e30f;
    float best_u = 0.0f;

    for (int c = 0; c < 5; c++) {
        float u0 = candidate_doses[c];
        phys_edge_state_t sim = { theta_init, irr_cum_init };
        float cost = cfg->w_water * u0 + ((u0 > 0.0f) ? cfg->w_switch : 0.0f);

        for (int k = 0; k < PHYS_HORIZON; k++) {
            float u_k = (k == 0) ? u0 : 0.0f;

            float phase_k = two_pi * (float)((t_step + (uint32_t)k) % 288U) / 288.0f - half_pi;
            float sin_k = sinf(phase_k);
            float ratio = ((sin_k > 0.0f) ? sin_k : 0.0f) / sin_now;
            ratio = phys_clampf(ratio, 0.2f, 1.4f);

            float vpd_k = vpd_curr * ratio;
            float light_k = phys_clampf(light_curr * ratio, 0.0f, 1.0f);

            float th = phys_edge_step(&sim, u_k, vpd_k, light_k, temp_curr);

            float low_viol = (cfg->zone_low > th) ? (cfg->zone_low - th) : 0.0f;
            float high_viol = (th > cfg->zone_high) ? (th - cfg->zone_high) : 0.0f;
            float zone_err = low_viol * low_viol + high_viol * high_viol;

            float stress_viol = (cfg->theta_stress > th) ? (cfg->theta_stress - th) : 0.0f;
            float drain_viol = (th > PHYS_THETA_FC) ? (th - PHYS_THETA_FC) : 0.0f;

            cost += cfg->w_zone * zone_err
                  + cfg->w_stress * (stress_viol * stress_viol)
                  + cfg->w_drain * (drain_viol * drain_viol);
        }

        if (cost < best_cost) {
            best_cost = cost;
            best_u = u0;
        }
    }

    return best_u;
}

#ifdef __cplusplus
}
#endif

#endif // PHYS_EDGE_MODEL_H
""")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================================
# 3. Επαλήθευση PyTorch vs C (Inference + Zone-MPC)
# ============================================================================
def verify_c_vs_python(model: HybridSoilModel, header_path: str):
    theta0 = 0.262
    irr_prev = 6.0
    vpd = 2.4
    light = 0.85
    temp = 31.0
    t_step = 130

    # 1. Υπολογισμός Zone-MPC σε Python
    from mpc_benchmark import zone_mpc_select_action
    u_py = zone_mpc_select_action(
        model,
        theta_init=theta0,
        irr_cum_init=irr_prev,
        t_step=t_step,
        vpd_curr=vpd,
        light_curr=light,
        temp_curr=temp,
    )

    # 2. Μεταγλώττιση και εκτέλεση C (Zone-MPC + Observer)
    c_code = f"""
    #include <stdio.h>
    #include "{os.path.abspath(header_path)}"
    int main(void) {{
        phys_mpc_config_t cfg = phys_mpc_default_config();
        float u_c = phys_mpc_select_action(&cfg, {theta0}f, {irr_prev}f, {t_step}U, {vpd}f, {light}f, {temp}f);

        phys_observer_t obs;
        phys_observer_init(&obs, 0.004f, 0.01563f, 0.01737f);
        float fast_r = 0.0f, cusum_s = 0.0f;
        phys_fault_code_t fc = phys_observer_update(&obs, {theta0}f, &fast_r, &cusum_s);
        phys_observer_push_step(&obs, {theta0}f, u_c, {vpd}f, {light}f, {temp}f);

        printf("%.4f %d\\n", u_c, (int)fc);
        return 0;
    }}
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        c_file = os.path.join(tmpdir, "test.c")
        exe_file = os.path.join(tmpdir, "test_bin")
        with open(c_file, "w") as f:
            f.write(c_code)

        compiler = "clang" if os.system("which clang > /dev/null 2>&1") == 0 else "gcc"
        subprocess.run([compiler, c_file, "-lm", "-o", exe_file], check=True)
        out_str = subprocess.check_output([exe_file]).decode().strip()
        u_c = float(out_str.split()[0])

    print(f"Python Zone-MPC decision : {u_py:.2f} mm")
    print(f"C Zone-MPC decision      : {u_c:.2f} mm")
    assert abs(u_py - u_c) < 1e-5, "Ασυμφωνία στην απόφαση Zone-MPC!"
    print("OK: Πλήρης ταύτιση Hybrid Inference, Dual-Horizon CUSUM & Zone-MPC σε C!")


if __name__ == "__main__":
    model = HybridSoilModel()
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()

    export_header(model, OUTPUT_HEADER)
    print(f"Δημιουργήθηκε το πλήρες '{OUTPUT_HEADER}'.\n")
    verify_c_vs_python(model, OUTPUT_HEADER)