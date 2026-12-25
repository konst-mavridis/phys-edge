#include <stdio.h>
#include <string.h>
#include <math.h>
#include <stdbool.h>
#include <sys/stat.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "esp_spiffs.h"
#include "driver/gpio.h"

#include "soil_adc.h"
#include "sensors_i2c.h"
#include "pump_relay.h"
#include "gsheets_logger.h"
#include "../phys_edge_model.h"

static const char *TAG = "PHYS_EDGE_CTRL";

// Χρονικό βήμα μοντέλου: 288 βήματα / 24h => 300s (5 λεπτά)
#define CONTROL_DT_SEC              300U

// Βαθμονόμηση Φωτός (Lux -> [0, 1])
#define LIGHT_MAX_LUX               20000.0f

// Βαθμονόμηση Γλάστρας 9.0L (D = 27 cm) & Αντλίας (mm -> mL -> ms)
// Area = pi * (27/2)^2 = 572.56 cm^2 => 1 mm = 57.26 mL
#define POT_DIAMETER_CM             27.0f
#define PUMP_FLOW_RATE_ML_PER_SEC   23.6f       // Τελική μετρημένη παροχή (~118 mL / 5s)

// Όρια Dual-Horizon CUSUM Detector
#define CUSUM_SLACK                 0.015f
#define TAU_FAST_RESIDUAL           0.080f      // Απότομο άλμα σε 1 βήμα (5 min)
#define TAU_SLOW_CUSUM              0.180f      // Συσσωρευμένο drift σε 12 βήματα (1 h)

// Κουμπί BOOT (GPIO0) για Calibration κατά την εκκίνηση & Backup Dump/Clear στη λειτουργία
#define BOOT_BTN_GPIO               GPIO_NUM_0

// Ρυθμίσεις Τοπικού Flash Backup (SPIFFS)
#define BACKUP_FILE_PATH            "/storage/backup.csv"
#define CSV_HEADER_STR              "t_step,uptime_s,theta,temp_c,rh_pct,pressure_hpa,vpd_kpa,lux,light_norm,fast_res,cusum_score,fault_code,irr_cmd_mm,pump_ms\n"

static bool s_backup_ready = false;

// --- 1. Υπολογισμός Διάρκειας Αντλίας (mm -> mL -> ms) ---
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

// --- 2. Διαχείριση Τοπικού Backup στην Εσωτερική Flash (SPIFFS) ---
static void backup_storage_init(void)
{
    esp_vfs_spiffs_conf_t conf = {
        .base_path = "/storage",
        .partition_label = "storage",
        .max_files = 3,
        .format_if_mount_failed = true
    };

    esp_err_t err = esp_vfs_spiffs_register(&conf);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "SPIFFS mount failed (%s) - running without flash backup", esp_err_to_name(err));
        return;
    }

    s_backup_ready = true;

    struct stat st;
    if (stat(BACKUP_FILE_PATH, &st) != 0 || st.st_size == 0) {
        FILE *f = fopen(BACKUP_FILE_PATH, "w");
        if (f) {
            fputs(CSV_HEADER_STR, f);
            fclose(f);
            ESP_LOGI(TAG, "Created new flash backup file: %s", BACKUP_FILE_PATH);
        }
    } else {
        ESP_LOGI(TAG, "Appending to existing flash backup (%ld bytes)", (long)st.st_size);
    }
}

static void backup_append_csv_line(const char *csv_row)
{
    if (!s_backup_ready || !csv_row) {
        return;
    }

    FILE *f = fopen(BACKUP_FILE_PATH, "a");
    if (f) {
        fputs(csv_row, f);
        fflush(f);
        fclose(f);
    } else {
        ESP_LOGW(TAG, "Failed to open %s for append", BACKUP_FILE_PATH);
    }
}

static void backup_dump_over_serial(void)
{
    if (!s_backup_ready) {
        ESP_LOGW(TAG, "Backup storage not available");
        return;
    }

    FILE *f = fopen(BACKUP_FILE_PATH, "r");
    if (!f) {
        ESP_LOGW(TAG, "No backup file found");
        return;
    }

    printf("\n=== BEGIN_FLASH_BACKUP_CSV ===\n");
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        printf("%s", line);
    }
    printf("=== END_FLASH_BACKUP_CSV ===\n\n");
    fflush(stdout);
    fclose(f);
}

static void backup_clear_file(void)
{
    if (!s_backup_ready) {
        return;
    }

    FILE *f = fopen(BACKUP_FILE_PATH, "w");
    if (f) {
        fputs(CSV_HEADER_STR, f);
        fflush(f);
        fclose(f);
        ESP_LOGW(TAG, "Flash backup cleared & reset!");
    }
}

// --- 3. Λειτουργία Βαθμονόμησης (Κρατώντας πατημένο το BOOT κατά το Reset) ---
static void run_bench_calibration_mode(void)
{
    ESP_LOGW(TAG, "=== SOIL & PUMP CALIBRATION MODE ===");
    ESP_LOGI(TAG, "Step 1: Keep soil sensor in DRY soil mix (80/20) for 5 seconds...");
    vTaskDelay(pdMS_TO_TICKS(5000));

    float mv_dry = 0.0f;
    soil_adc_read_mv(&mv_dry);
    ESP_LOGW(TAG, ">>> Measured V_DRY_MV = %.1f mV <<<", mv_dry);

    ESP_LOGI(TAG, "Step 2: Running pump for 5000 ms at pot height (22 cm) to measure mL/s...");
    pump_relay_run_ms(5000);
    vTaskDelay(pdMS_TO_TICKS(7000));

    ESP_LOGI(TAG, "Step 3: Water soil to saturation & wait 15 min (or press RST after measuring wet mV)...");
    while (1) {
        float mv_live = 0.0f;
        soil_adc_read_mv(&mv_live);
        ESP_LOGI(TAG, "Live Soil Sensor = %.1f mV (update defines & press RST when done)", mv_live);
        vTaskDelay(pdMS_TO_TICKS(3000));
    }
}

// --- 4. Κύρια Εφαρμογή ---
void app_main(void)
{
    // 1. Αρχικοποίηση Hardware & Αποθηκευτικών Μέσων
    ESP_ERROR_CHECK(pump_relay_init());
    ESP_ERROR_CHECK(soil_adc_init());
    ESP_ERROR_CHECK(sensors_i2c_init());

    gpio_config_t btn_cfg = {
        .pin_bit_mask = (1ULL << BOOT_BTN_GPIO),
        .mode = GPIO_MODE_INPUT,
        .pull_up_en = GPIO_PULLUP_ENABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    gpio_config(&btn_cfg);

    if (gpio_get_level(BOOT_BTN_GPIO) == 0) {
        run_bench_calibration_mode();
    }

    backup_storage_init();
    ESP_ERROR_CHECK(gsheets_wifi_init());

    // 2. Αρχικοποίηση Zone-MPC (Δυόσμος) & Dual-Horizon Observer
    phys_mpc_config_t mpc_cfg = phys_mpc_default_config();
    phys_observer_t observer;
    phys_observer_init(&observer, CUSUM_SLACK, TAU_FAST_RESIDUAL, TAU_SLOW_CUSUM);

    env_telemetry_t env = {0};
    float soil_theta = 0.0f;
    uint32_t t_step = 0;

    ESP_LOGI(TAG, "System ready | dt=%us | Mint Zone=[%.3f, %.3f] | Flow=%.1f mL/s",
             CONTROL_DT_SEC, mpc_cfg.zone_low, mpc_cfg.zone_high, PUMP_FLOW_RATE_ML_PER_SEC);
    ESP_LOGI(TAG, "BOOT button: short press = dump flash CSV | hold 4s = clear flash CSV");

    printf("CSV_HEADER,%s", CSV_HEADER_STR);
    fflush(stdout);

    while (1) {
        TickType_t loop_start = xTaskGetTickCount();

        // --- Βήμα 1: Ανάγνωση Αισθητήρων (πριν από οποιαδήποτε Wi-Fi εκπομπή) ---
        esp_err_t err_env = sensors_i2c_read_all(&env);
        if (err_env != ESP_OK) {
            ESP_LOGE(TAG, "Env sensor read error (%s) -> Pump OFF", esp_err_to_name(err_env));
            pump_relay_stop();
            vTaskDelayUntil(&loop_start, pdMS_TO_TICKS(CONTROL_DT_SEC * 1000U));
            continue;
        }

        esp_err_t err_soil = soil_adc_read_theta_compensated(env.temperature_c, &soil_theta);
        if (err_soil != ESP_OK) {
            ESP_LOGE(TAG, "Soil sensor read error (%s) -> Pump OFF", esp_err_to_name(err_soil));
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
        uint32_t logged_pump_ms = 0;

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
                ESP_LOGI(TAG, "Zone-MPC: u=%.2f mm -> Pump ON for %lu ms",
                         irr_cmd_mm, (unsigned long)pump_ms);
                if (pump_relay_run_ms(pump_ms) == ESP_OK) {
                    logged_pump_ms = pump_ms;
                } else {
                    irr_cmd_mm = 0.0f;
                }
            } else {
                ESP_LOGI(TAG, "Zone-MPC: u=0.00 mm (No irrigation needed)");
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

        // --- Βήμα 5: Τριπλή Καταγραφή Δεδομένων (USB CSV + Flash SPIFFS + Google Sheets) ---
        uint32_t uptime_s = t_step * CONTROL_DT_SEC;
        char csv_row[192];
        snprintf(csv_row, sizeof(csv_row),
                 "%lu,%lu,%.4f,%.2f,%.1f,%.1f,%.3f,%.1f,%.3f,%.5f,%.5f,%d,%.2f,%lu\n",
                 (unsigned long)t_step,
                 (unsigned long)uptime_s,
                 soil_theta,
                 env.temperature_c,
                 env.humidity_pct,
                 env.pressure_hpa,
                 env.vpd_kpa,
                 env.lux,
                 light_norm,
                 fast_res,
                 cusum_score,
                 (int)fault,
                 irr_cmd_mm,
                 (unsigned long)logged_pump_ms);

        // 5α. Primary: Live USB Serial CSV
        printf("CSV_DATA,%s", csv_row);
        fflush(stdout);

        // 5β. Backup 1: Τοπική Flash SPIFFS
        backup_append_csv_line(csv_row);

        // 5γ. Backup 2: Google Sheets μέσω Wi-Fi (non-blocking fail-safe)
        char json_buf[320];
        snprintf(json_buf, sizeof(json_buf),
                 "{\"t_step\":%lu,\"uptime_s\":%lu,\"theta\":%.4f,\"temp_c\":%.2f,"
                 "\"rh_pct\":%.1f,\"pressure_hpa\":%.1f,\"vpd_kpa\":%.3f,\"lux\":%.1f,"
                 "\"light_norm\":%.3f,\"fast_res\":%.5f,\"cusum_score\":%.5f,"
                 "\"fault_code\":%d,\"irr_cmd_mm\":%.2f,\"pump_ms\":%lu}",
                 (unsigned long)t_step,
                 (unsigned long)uptime_s,
                 soil_theta,
                 env.temperature_c,
                 env.humidity_pct,
                 env.pressure_hpa,
                 env.vpd_kpa,
                 env.lux,
                 light_norm,
                 fast_res,
                 cusum_score,
                 (int)fault,
                 irr_cmd_mm,
                 (unsigned long)logged_pump_ms);

        gsheets_post_json_async_safe(json_buf);

        t_step++;

        // --- Βήμα 6: Αναμονή μέχρι το επόμενο βήμα 300s (με έλεγχο κουμπιού BOOT) ---
        for (uint32_t s = 0; s < CONTROL_DT_SEC; s++) {
            if (gpio_get_level(BOOT_BTN_GPIO) == 0) {
                uint32_t held_ms = 0;
                while (gpio_get_level(BOOT_BTN_GPIO) == 0 && held_ms < 4500) {
                    vTaskDelay(pdMS_TO_TICKS(100));
                    held_ms += 100;
                }
                if (held_ms >= 4000) {
                    backup_clear_file();
                } else {
                    backup_dump_over_serial();
                }
                vTaskDelay(pdMS_TO_TICKS(500));
                loop_start = xTaskGetTickCount(); // Αποτρέπει catch-up burst μετά από πάτημα κουμπιού
            }
            vTaskDelayUntil(&loop_start, pdMS_TO_TICKS(1000));
        }
    }
}