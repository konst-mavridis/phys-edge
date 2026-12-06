import os
import subprocess
import tempfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CHECKPOINT_PATH = "m3_hybrid.pt"
OUTPUT_HEADER = "phys_edge_model.h"
IRR_DECAY = 0.70  # Προσάρμοσέ το αν στο dataset έφτιαξες το irr_cum με άλλο decay (π.χ. 0.85)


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
# 2. Export σε C Header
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

    print("Εξαγωγή εκπαιδευμένων φυσικών παραμέτρων:")
    for k, v in phys_consts.items():
        print(f"  PHYS_{k:<10} = {v:.6f}")

    lines = [
        "#ifndef PHYS_EDGE_MODEL_H",
        "#define PHYS_EDGE_MODEL_H",
        "",
        "#include <math.h>",
        "",
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif",
        "",
        "// --- 1. Learned Physical Parameters ---",
    ]
    for k, v in phys_consts.items():
        lines.append(f"#define PHYS_{k} {v:.8e}f")

    lines.append("")
    lines.append("// --- 2. Residual MLP Weights & Biases (6 -> 24 -> 24 -> 1) ---")
    linear_layers = [m for m in model.mlp if isinstance(m, nn.Linear)]
    for idx, layer in enumerate(linear_layers):
        lines.append(to_c_array(f"MLP_W{idx}", layer.weight))
        lines.append(to_c_array(f"MLP_B{idx}", layer.bias))

    lines.append(f"""
// --- 3. State & Inference Step ---
typedef struct {{
    float theta;
    float irr_cum;
}} phys_edge_state_t;

static inline float phys_clampf(float x, float lo, float hi) {{
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}}

static inline float phys_softplusf(float x, float beta) {{
    float bx = beta * x;
    if (bx > 20.0f) {{
        return x;
    }}
    return log1pf(expf(bx)) / beta;
}}

static inline float phys_edge_step(
    phys_edge_state_t *state,
    float irr_mm,
    float vpd_kpa,
    float light_norm,
    float temp_c
) {{
    float theta = state->theta;
    float irr_cum = {IRR_DECAY:.8e}f * state->irr_cum + irr_mm;

    // 1. Physics Core (SoilWaterPhysics::step)
    float Ep = phys_softplusf(PHYS_A0 + PHYS_A1 * vpd_kpa + PHYS_A2 * light_norm, 1.0f) * 0.045f;
    float r = (theta - PHYS_THETA_R) / (PHYS_THETA_FC - PHYS_THETA_R + 1e-6f);
    float r_clamped = phys_clampf(r, 1e-6f, 1.0f);
    float f_theta = powf(r_clamped, PHYS_P_EXP);

    float d_theta = PHYS_K_D * phys_softplusf(theta - PHYS_THETA_FC, 50.0f) * PHYS_Z;

    float net_water = irr_mm - (Ep * f_theta) - d_theta;
    float dt_theta = net_water / PHYS_Z;
    float theta_phys = phys_clampf(theta + dt_theta, 0.01f, 0.60f);

    // 2. Residual MLP (6 -> 24 -> 24 -> 1, Tanh)
    float x[6] = {{
        theta,
        irr_mm / 30.0f,
        irr_cum / 30.0f,
        vpd_kpa / 3.0f,
        light_norm,
        (temp_c - 20.0f) / 10.0f
    }};

    float h1[24];
    for (int i = 0; i < 24; i++) {{
        float sum = MLP_B0[i];
        for (int j = 0; j < 6; j++) {{
            sum += MLP_W0[i * 6 + j] * x[j];
        }}
        h1[i] = tanhf(sum);
    }}

    float h2[24];
    for (int i = 0; i < 24; i++) {{
        float sum = MLP_B1[i];
        for (int j = 0; j < 24; j++) {{
            sum += MLP_W1[i * 24 + j] * h1[j];
        }}
        h2[i] = tanhf(sum);
    }}

    float raw_out = MLP_B2[0];
    for (int j = 0; j < 24; j++) {{
        raw_out += MLP_W2[j] * h2[j];
    }}

    float delta_nn = 0.05f * tanhf(raw_out);
    float theta_next = phys_clampf(theta_phys + delta_nn, 0.01f, 0.60f);

    state->theta = theta_next;
    state->irr_cum = irr_cum;
    return theta_next;
}}

#ifdef __cplusplus
}}
#endif

#endif // PHYS_EDGE_MODEL_H
""")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ============================================================================
# 3. Επαλήθευση PyTorch vs C (clang / gcc)
# ============================================================================
def verify_c_vs_python(model: HybridSoilModel, header_path: str):
    theta0 = 0.24
    irr_prev = 5.0
    irr_mm = 12.0
    vpd = 1.4
    light = 0.6
    temp = 25.0
    irr_cum_curr = IRR_DECAY * irr_prev + irr_mm

    with torch.no_grad():
        theta_py, _ = model.step(
            torch.tensor([theta0], dtype=torch.float32),
            torch.tensor([irr_mm], dtype=torch.float32),
            torch.tensor([irr_cum_curr], dtype=torch.float32),
            torch.tensor([vpd], dtype=torch.float32),
            torch.tensor([light], dtype=torch.float32),
            torch.tensor([temp], dtype=torch.float32),
        )
        val_py = float(theta_py.item())

    c_code = f"""
    #include <stdio.h>
    #include "{os.path.abspath(header_path)}"
    int main(void) {{
        phys_edge_state_t st = {{ {theta0}f, {irr_prev}f }};
        float out = phys_edge_step(&st, {irr_mm}f, {vpd}f, {light}f, {temp}f);
        printf("%.9f\\n", out);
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
        val_c = float(subprocess.check_output([exe_file]).decode().strip())

    diff = abs(val_py - val_c)
    print(f"\nPython output : {val_py:.8f}")
    print(f"C output      : {val_c:.8f}")
    print(f"Absolute diff : {diff:.2e}")
    assert diff < 1e-6, "Η απόκλιση PyTorch vs C ξεπέρασε το 1e-6!"
    print("OK: Πλήρης ταύτιση PyTorch & C!")


if __name__ == "__main__":
    model = HybridSoilModel()
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()

    export_header(model, OUTPUT_HEADER)
    print(f"\nΔημιουργήθηκε το '{OUTPUT_HEADER}'.")
    verify_c_vs_python(model, OUTPUT_HEADER)