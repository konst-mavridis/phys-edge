#include <stdio.h>
#include <math.h>
#include <stdbool.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "driver/gpio.h"

#include "soil_adc.h"
#include "sensors_i2c.h"
#include "pump_relay.h"
#include "../phys_edge_model.h"

static const char *TAG = "PHYS_EDGE_CTRL";

// Χρονικό βήμα μοντέλου: 288 βήματα / 24h => 300s (5 λεπτά)
#define CONTROL_DT_SEC              5U

// Βαθμονόμηση Φωτός (Lux -> [0, 1])
#define LIGHT_MAX_LUX               20000.0f

// Βαθμονόμηση Γλάστρας & Αντλίας (mm -> mL -> ms)
// Για στρογγυλή γλάστρα διαμέτρου D cm: Area = pi * (D/2)^2 cm^2, και 1 mm = Area / 10 mL
#define POT_DIAMETER_CM             27.0f
#define PUMP_FLOW_RATE_ML_PER_SEC   12.0f       // Μέτρησέ το με μεζούρα στο ύψος της γλάστρας

// Όρια Dual-Horizon CUSUM Detector (προσάρμοσέ τα βάσει του fault_benchmark.py)
#define CUSUM_SLACK                 0.015f
#define TAU_FAST_RESIDUAL           0.080f      // Απότομο άλμα σε 1 βήμα (5 min)
#define TAU_SLOW_CUSUM              0.180f      // Συσσωρευμένο drift σε 12 βήματα (1 h)

// Boot gia calibration
#define BOOT_BTN_GPIO   GPIO_NUM_0

static uint32_t irr_mm_to_pump_ms(float irr_mm)
{
    if (irr_mm <= 0.0f) {
        return 0;
    }
    const float radius_cm = POT_DIAMETER_CM * 0.5f;
    const float pot_area_cm2 = 3.14159265f * radius_cm * radius_cm;
    const float volume_ml = irr_mm * (pot_area_cm2 / 10.0f);
    const float duration_sec = volume_ml / PUMP_FLOW_RATE_ML_PER_SEC;

    return (uint32_t)(duration_sec * 1000.0f);
}

static void run_bench_calibration_mode(void)
{
    ESP_LOGW(TAG, "=== BENCH CALIBRATION MODE ===");
    ESP_LOGI(TAG, "Step 1: Keep soil sensor DRY in air for 5 seconds...");
    vTaskDelay(pdMS_TO_TICKS(5000));

    float mv_dry = 0.0f;
    soil_adc_read_mv(&mv_dry);
    ESP_LOGI(TAG, "Measured V_DRY_MV = %.1f mV", mv_dry);

    ESP_LOGI(TAG, "Step 2: Dip sensor tip in water (up to white line) within 8 seconds...");
    vTaskDelay(pdMS_TO_TICKS(8000));

    float mv_wet = 0.0f;
    soil_adc_read_mv(&mv_wet);
    ESP_LOGI(TAG, "Measured V_WET_MV = %.1f mV", mv_wet);

    ESP_LOGI(TAG, "Step 3: Running pump for 5000 ms to measure flow rate (mL / 5s)...");
    pump_relay_run_ms(5000);
    vTaskDelay(pdMS_TO_TICKS(6000));

    ESP_LOGW(TAG, "=== CALIBRATION DONE! Update defines & press RST ===");
    while (1) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}

void app_main(void)
{
    // 1. Αρχικοποίηση Hardware
    ESP_ERROR_CHECK(pump_relay_init());
    ESP_ERROR_CHECK(soil_adc_init());
    ESP_ERROR_CHECK(sensors_i2c_init());

    gpio_set_direction(BOOT_BTN_GPIO, GPIO_MODE_INPUT);
    gpio_pullup_en(BOOT_BTN_GPIO);
    if (gpio_get_level(BOOT_BTN_GPIO) == 0) {
        run_bench_calibration_mode();
    }

    // 2. Αρχικοποίηση Zone-MPC & Dual-Horizon Observer
    phys_mpc_config_t mpc_cfg = phys_mpc_default_config();
    phys_observer_t observer;
    phys_observer_init(&observer, CUSUM_SLACK, TAU_FAST_RESIDUAL, TAU_SLOW_CUSUM);

    env_telemetry_t env = {0};
    float soil_theta = 0.0f;
    uint32_t t_step = 0;

    ESP_LOGI(TAG, "System ready | dt=%us | Zone=[%.3f, %.3f]",
             CONTROL_DT_SEC, mpc_cfg.zone_low, mpc_cfg.zone_high);

    while (1) {
        TickType_t loop_start = xTaskGetTickCount();

        // --- Βήμα 1: Ανάγνωση Αισθητήρων ---
        esp_err_t err_soil = soil_adc_read_theta(&soil_theta);
        esp_err_t err_env  = sensors_i2c_read_all(&env);

        if (err_soil != ESP_OK || err_env != ESP_OK) {
            ESP_LOGE(TAG, "Sensor read error (soil=%s, env=%s) -> Pump OFF",
                     esp_err_to_name(err_soil), esp_err_to_name(err_env));
            pump_relay_stop();
            vTaskDelayUntil(&loop_start, pdMS_TO_TICKS(CONTROL_DT_SEC * 1000U));
            continue;
        }

        float light_norm = phys_clampf(env.lux / LIGHT_MAX_LUX, 0.0f, 1.0f);

        // --- Βήμα 2: Dual-Horizon CUSUM Update (ΠΡΙΝ την απόφαση ποτίσματος) ---
        float fast_res = 0.0f;
        float cusum_score = 0.0f;
        phys_fault_code_t fault = phys_observer_update(
            &observer,
            soil_theta,
            &fast_res,
            &cusum_score
        );

        ESP_LOGI(TAG, "[t=%lu] theta=%.3f | T=%.1fC RH=%.0f%% VPD=%.2fkPa Lux=%.0f (norm=%.2f) | r1=%.4f S12=%.4f",
                 (unsigned long)t_step, soil_theta,
                 env.temperature_c, env.humidity_pct, env.vpd_kpa, env.lux, light_norm,
                 fast_res, cusum_score);

        // --- Βήμα 3: Έλεγχος Σφαλμάτων & Zone-MPC ---
        float irr_cmd_mm = 0.0f;

        if (observer.latched_alarm || fault != PHYS_FAULT_NONE) {
            ESP_LOGW(TAG, "ALARM LATCHED (code=%d: %s) -> Irrigation blocked!",
                     fault,
                     (fault == PHYS_FAULT_ABRUPT_ACTUATOR) ? "ABRUPT_ACTUATOR" : "INCIPIENT_DRIFT");
            pump_relay_stop();
        } else {
            irr_cmd_mm = phys_mpc_select_action(
                &mpc_cfg,
                soil_theta,
                observer.irr_cum_acc,
                t_step,
                env.vpd_kpa,
                light_norm,
                env.temperature_c
            );

            uint32_t pump_ms = irr_mm_to_pump_ms(irr_cmd_mm);

            if (pump_ms > 0) {
                ESP_LOGI(TAG, "Zone-MPC: u=%.1f mm -> Pump ON for %lu ms",
                         irr_cmd_mm, (unsigned long)pump_ms);
                if (pump_relay_run_ms(pump_ms) != ESP_OK) {
                    irr_cmd_mm = 0.0f;
                }
            } else {
                ESP_LOGI(TAG, "Zone-MPC: u=0.0 mm (No irrigation needed)");
            }
        }

        // --- Βήμα 4: Καταχώρηση του βήματος t στον Ring Buffer του Observer ---
        phys_observer_push_step(
            &observer,
            soil_theta,
            irr_cmd_mm,
            env.vpd_kpa,
            light_norm,
            env.temperature_c
        );

        t_step++;
        vTaskDelayUntil(&loop_start, pdMS_TO_TICKS(CONTROL_DT_SEC * 1000U));
    }
}