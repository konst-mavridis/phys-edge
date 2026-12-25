#include "soil_adc.h"
#include "phys_edge_model.h"

#include <math.h>
#include <stdlib.h>
#include <stdbool.h>
#include "esp_log.h"
#include "esp_rom_sys.h"
#include "esp_adc/adc_oneshot.h"
#include "esp_adc/adc_cali.h"
#include "esp_adc/adc_cali_scheme.h"

static const char *TAG = "SOIL_ADC";

#define SOIL_ADC_UNIT       ADC_UNIT_1
#define SOIL_ADC_CHANNEL    ADC_CHANNEL_0   // GPIO1 on ESP32-S3
#define SOIL_ADC_ATTEN      ADC_ATTEN_DB_12
#define SOIL_ADC_BITWIDTH   ADC_BITWIDTH_DEFAULT

#define NUM_SAMPLES         32
#define TRIM_COUNT          4               // Απόρριψη 4 μικρότερων & 4 μεγαλύτερων

// Τελικές σταθερές βαθμονόμησης (Μείγμα 80% φυτόχωμα + 20% περλίτης, Γλάστρα 9.0L)
#define V_DRY_MV            1961.0f   // Αρχική υγρασία μείγματος από τη σακούλα
#define V_WET_MV            1798.0f   // Field Capacity μετά από πότισμα & 15 min αποστράγγιση
#define THETA_DRY           0.12f
#define THETA_WET           0.42f

// Θερμοκρασιακή αντιστάθμιση (από overnight logs: R^2 = 0.9817, n=107)
#define SOIL_TEMP_REF_C     20.0f
#define SOIL_DTHETA_DT      (-0.01671f)

static adc_oneshot_unit_handle_t s_adc_handle = NULL;
static adc_cali_handle_t s_cali_handle = NULL;
static bool s_calibrated = false;

static int cmp_int(const void *a, const void *b)
{
    int va = *(const int *)a;
    int vb = *(const int *)b;
    return (va > vb) - (va < vb);
}

esp_err_t soil_adc_init(void)
{
    adc_oneshot_unit_init_cfg_t init_cfg = {
        .unit_id = SOIL_ADC_UNIT,
        .clk_src = ADC_RTC_CLK_SRC_DEFAULT,
        .ulp_mode = ADC_ULP_MODE_DISABLE,
    };
    esp_err_t err = adc_oneshot_new_unit(&init_cfg, &s_adc_handle);
    if (err != ESP_OK) {
        return err;
    }

    adc_oneshot_chan_cfg_t chan_cfg = {
        .bitwidth = SOIL_ADC_BITWIDTH,
        .atten = SOIL_ADC_ATTEN,
    };
    err = adc_oneshot_config_channel(s_adc_handle, SOIL_ADC_CHANNEL, &chan_cfg);
    if (err != ESP_OK) {
        return err;
    }

#if ADC_CALI_SCHEME_CURVE_FITTING_SUPPORTED
    adc_cali_curve_fitting_config_t cali_cfg = {
        .unit_id = SOIL_ADC_UNIT,
        .chan = SOIL_ADC_CHANNEL,
        .atten = SOIL_ADC_ATTEN,
        .bitwidth = SOIL_ADC_BITWIDTH,
    };
    if (adc_cali_create_scheme_curve_fitting(&cali_cfg, &s_cali_handle) == ESP_OK) {
        s_calibrated = true;
        ESP_LOGI(TAG, "ADC1 Curve Fitting calibration enabled");
    } else {
        ESP_LOGW(TAG, "ADC1 calibration unavailable, using raw linear fallback");
    }
#endif

    return ESP_OK;
}

esp_err_t soil_adc_read_mv(float *out_mv)
{
    if (!s_adc_handle || !out_mv) {
        return ESP_ERR_INVALID_STATE;
    }

    int samples[NUM_SAMPLES];
    for (int i = 0; i < NUM_SAMPLES; i++) {
        int raw = 0;
        esp_err_t err = adc_oneshot_read(s_adc_handle, SOIL_ADC_CHANNEL, &raw);
        if (err != ESP_OK) {
            return err;
        }

        int mv = 0;
        if (s_calibrated && adc_cali_raw_to_voltage(s_cali_handle, raw, &mv) == ESP_OK) {
            samples[i] = mv;
        } else {
            samples[i] = (raw * 3100) / 4095;
        }
        esp_rom_delay_us(100);
    }

    qsort(samples, NUM_SAMPLES, sizeof(int), cmp_int);

    long sum = 0;
    int valid_count = NUM_SAMPLES - (2 * TRIM_COUNT);
    for (int i = TRIM_COUNT; i < NUM_SAMPLES - TRIM_COUNT; i++) {
        sum += samples[i];
    }

    *out_mv = (float)sum / (float)valid_count;
    return ESP_OK;
}

esp_err_t soil_adc_read_theta(float *out_theta)
{
    if (!out_theta) {
        return ESP_ERR_INVALID_ARG;
    }

    if (fabsf(V_WET_MV - V_DRY_MV) < 1e-3f) {
        return ESP_ERR_INVALID_ARG;
    }

    float mv = 0.0f;
    esp_err_t err = soil_adc_read_mv(&mv);
    if (err != ESP_OK) {
        return err;
    }

    float ratio = (mv - V_DRY_MV) / (V_WET_MV - V_DRY_MV);
    float theta_raw = THETA_DRY + ratio * (THETA_WET - THETA_DRY);
    *out_theta = phys_clampf(theta_raw, 0.01f, 0.60f);
    return ESP_OK;
}

esp_err_t soil_adc_read_theta_compensated(float temp_c, float *out_theta)
{
    if (!out_theta) {
        return ESP_ERR_INVALID_ARG;
    }

    float theta_raw = 0.0f;
    esp_err_t err = soil_adc_read_theta(&theta_raw);
    if (err != ESP_OK) {
        return err;
    }

    float theta_comp = theta_raw - SOIL_DTHETA_DT * (temp_c - SOIL_TEMP_REF_C);
    *out_theta = phys_clampf(theta_comp, 0.01f, 0.60f);
    return ESP_OK;
}