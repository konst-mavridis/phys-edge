#include "sensors_i2c.h"

#include <math.h>
#include <stdbool.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "driver/gpio.h"
#include "driver/i2c_master.h"

static const char *TAG = "SENSORS_I2C";

// I2C Bus Pins, Power-Gating Pin & Speed
#define I2C_MASTER_PORT         I2C_NUM_0
#define I2C_SDA_PIN             GPIO_NUM_8
#define I2C_SCL_PIN             GPIO_NUM_9
#define I2C_PWR_PIN             GPIO_NUM_10     // Power-gating rail for hard power-cycle recovery
#define I2C_FREQ_HZ             100000
#define I2C_TIMEOUT_MS          100

// Device I2C Addresses
#define BH1750_ADDR             0x23
#define BME280_ADDR             0x76

// BH1750 Commands
#define BH1750_CMD_POWER_ON     0x01
#define BH1750_CMD_CONT_HRES    0x10

// BME280 Registers
#define BME280_REG_CHIP_ID      0xD0
#define BME280_REG_RESET        0xE0
#define BME280_REG_CTRL_HUM     0xF2
#define BME280_REG_CTRL_MEAS    0xF4
#define BME280_REG_CONFIG       0xF5
#define BME280_REG_PRESS_MSB    0xF7
#define BME280_REG_CALIB_00     0x88
#define BME280_REG_CALIB_26     0xE1

typedef struct {
    uint16_t dig_T1;
    int16_t  dig_T2;
    int16_t  dig_T3;
    uint16_t dig_P1;
    int16_t  dig_P2;
    int16_t  dig_P3;
    int16_t  dig_P4;
    int16_t  dig_P5;
    int16_t  dig_P6;
    int16_t  dig_P7;
    int16_t  dig_P8;
    int16_t  dig_P9;
    uint8_t  dig_H1;
    int16_t  dig_H2;
    uint8_t  dig_H3;
    int16_t  dig_H4;
    int16_t  dig_H5;
    int8_t   dig_H6;
    int32_t  t_fine;
} bme280_calib_t;

static i2c_master_bus_handle_t s_bus_handle = NULL;
static i2c_master_dev_handle_t s_bh1750_dev = NULL;
static i2c_master_dev_handle_t s_bme280_dev = NULL;
static bme280_calib_t s_calib;

static esp_err_t sensors_power_rail_on(void)
{
    gpio_config_t pwr_cfg = {
        .pin_bit_mask = (1ULL << I2C_PWR_PIN),
        .mode = GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    esp_err_t err = gpio_config(&pwr_cfg);
    if (err != ESP_OK) {
        return err;
    }
    gpio_set_drive_capability(I2C_PWR_PIN, GPIO_DRIVE_CAP_3);
    gpio_set_level(I2C_PWR_PIN, 1);
    vTaskDelay(pdMS_TO_TICKS(50));
    return ESP_OK;
}

static esp_err_t bme280_read_reg(uint8_t reg, uint8_t *buf, size_t len)
{
    return i2c_master_transmit_receive(s_bme280_dev, &reg, 1, buf, len, I2C_TIMEOUT_MS);
}

static esp_err_t bme280_write_reg(uint8_t reg, uint8_t val)
{
    uint8_t payload[2] = { reg, val };
    return i2c_master_transmit(s_bme280_dev, payload, sizeof(payload), I2C_TIMEOUT_MS);
}

static esp_err_t bme280_load_calibration(void)
{
    uint8_t c1[26] = {0};
    uint8_t c2[7]  = {0};

    esp_err_t err = bme280_read_reg(BME280_REG_CALIB_00, c1, sizeof(c1));
    if (err != ESP_OK) return err;

    err = bme280_read_reg(BME280_REG_CALIB_26, c2, sizeof(c2));
    if (err != ESP_OK) return err;

    s_calib.dig_T1 = (uint16_t)((c1[1] << 8) | c1[0]);
    s_calib.dig_T2 = (int16_t)((c1[3] << 8) | c1[2]);
    s_calib.dig_T3 = (int16_t)((c1[5] << 8) | c1[4]);

    s_calib.dig_P1 = (uint16_t)((c1[7] << 8) | c1[6]);
    s_calib.dig_P2 = (int16_t)((c1[9] << 8) | c1[8]);
    s_calib.dig_P3 = (int16_t)((c1[11] << 8) | c1[10]);
    s_calib.dig_P4 = (int16_t)((c1[13] << 8) | c1[12]);
    s_calib.dig_P5 = (int16_t)((c1[15] << 8) | c1[14]);
    s_calib.dig_P6 = (int16_t)((c1[17] << 8) | c1[16]);
    s_calib.dig_P7 = (int16_t)((c1[19] << 8) | c1[18]);
    s_calib.dig_P8 = (int16_t)((c1[21] << 8) | c1[20]);
    s_calib.dig_P9 = (int16_t)((c1[23] << 8) | c1[22]);

    s_calib.dig_H1 = c1[25];
    s_calib.dig_H2 = (int16_t)((c2[1] << 8) | c2[0]);
    s_calib.dig_H3 = c2[2];
    s_calib.dig_H4 = (int16_t)((c2[3] << 4) | (c2[4] & 0x0F));
    s_calib.dig_H5 = (int16_t)((c2[5] << 4) | (c2[4] >> 4));
    s_calib.dig_H6 = (int8_t)c2[6];

    return ESP_OK;
}

// Bosch BME280 Datasheet 32-bit Integer Compensation Formulas
static float bme280_compensate_temp(int32_t adc_T)
{
    int32_t var1 = ((((adc_T >> 3) - ((int32_t)s_calib.dig_T1 << 1))) *
                    ((int32_t)s_calib.dig_T2)) >> 11;
    int32_t var2 = (((((adc_T >> 4) - ((int32_t)s_calib.dig_T1)) *
                      ((adc_T >> 4) - ((int32_t)s_calib.dig_T1))) >> 12) *
                    ((int32_t)s_calib.dig_T3)) >> 14;
    s_calib.t_fine = var1 + var2;
    int32_t T = (s_calib.t_fine * 5 + 128) >> 8;
    return (float)T / 100.0f;
}

static float bme280_compensate_press(int32_t adc_P)
{
    int64_t var1 = ((int64_t)s_calib.t_fine) - 128000;
    int64_t var2 = var1 * var1 * (int64_t)s_calib.dig_P6;
    var2 = var2 + ((var1 * (int64_t)s_calib.dig_P5) << 17);
    var2 = var2 + (((int64_t)s_calib.dig_P4) << 35);
    var1 = ((var1 * var1 * (int64_t)s_calib.dig_P3) >> 8) +
           ((var1 * (int64_t)s_calib.dig_P2) << 12);
    var1 = (((((int64_t)1) << 47) + var1)) * ((int64_t)s_calib.dig_P1) >> 33;
    if (var1 == 0) {
        return 0.0f;
    }
    int64_t p = 1048576 - adc_P;
    p = (((p << 31) - var2) * 3125) / var1;
    var1 = (((int64_t)s_calib.dig_P9) * (p >> 13) * (p >> 13)) >> 25;
    var2 = (((int64_t)s_calib.dig_P8) * p) >> 19;
    p = ((p + var1 + var2) >> 8) + (((int64_t)s_calib.dig_P7) << 4);
    return (float)p / 25600.0f; // hPa
}

static float bme280_compensate_hum(int32_t adc_H)
{
    int32_t v_x1_u32r = (s_calib.t_fine - ((int32_t)76800));
    v_x1_u32r = (((((adc_H << 14) - (((int32_t)s_calib.dig_H4) << 20) -
                    (((int32_t)s_calib.dig_H5) * v_x1_u32r)) + ((int32_t)16384)) >> 15) *
                 (((((((v_x1_u32r * ((int32_t)s_calib.dig_H6)) >> 10) *
                      (((v_x1_u32r * ((int32_t)s_calib.dig_H3)) >> 11) + ((int32_t)32768))) >> 10) +
                    ((int32_t)2097152)) * ((int32_t)s_calib.dig_H2) + 8192) >> 14));
    v_x1_u32r = (v_x1_u32r - (((((v_x1_u32r >> 15) * (v_x1_u32r >> 15)) >> 7) *
                               ((int32_t)s_calib.dig_H1)) >> 4));
    v_x1_u32r = (v_x1_u32r < 0) ? 0 : v_x1_u32r;
    v_x1_u32r = (v_x1_u32r > 419430400) ? 419430400 : v_x1_u32r;
    uint32_t h = (uint32_t)(v_x1_u32r >> 12);
    return (float)h / 1024.0f;
}

static float compute_vpd_kpa(float temp_c, float rh_pct)
{
    float svp = 0.61078f * expf((17.27f * temp_c) / (temp_c + 237.3f));
    float avp = svp * (rh_pct / 100.0f);
    float vpd = svp - avp;
    return (vpd > 0.0f) ? vpd : 0.0f;
}

static esp_err_t sensors_bus_and_devices_setup(void)
{
    i2c_master_bus_config_t bus_cfg = {
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .i2c_port = I2C_MASTER_PORT,
        .scl_io_num = I2C_SCL_PIN,
        .sda_io_num = I2C_SDA_PIN,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,
    };

    esp_err_t err = i2c_new_master_bus(&bus_cfg, &s_bus_handle);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Failed to create I2C bus: %s", esp_err_to_name(err));
        return err;
    }

    // I2C Bus Diagnostic Scan
    ESP_LOGI(TAG, "Scanning I2C bus (SDA=GPIO%d, SCL=GPIO%d, PWR=GPIO%d)...",
             I2C_SDA_PIN, I2C_SCL_PIN, I2C_PWR_PIN);
    for (uint8_t addr = 0x08; addr < 0x78; addr++) {
        if (i2c_master_probe(s_bus_handle, addr, 50) == ESP_OK) {
            ESP_LOGI(TAG, "  -> Found I2C device at 0x%02X", addr);
        }
    }

    // 1. Setup BH1750 (0x23)
    i2c_device_config_t bh_cfg = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = BH1750_ADDR,
        .scl_speed_hz = I2C_FREQ_HZ,
    };
    err = i2c_master_bus_add_device(s_bus_handle, &bh_cfg, &s_bh1750_dev);
    if (err != ESP_OK) goto cleanup;

    uint8_t bh_cmds[2] = { BH1750_CMD_POWER_ON, BH1750_CMD_CONT_HRES };
    err = i2c_master_transmit(s_bh1750_dev, &bh_cmds[0], 1, I2C_TIMEOUT_MS);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "BH1750 (0x%02X) failed POWER_ON: %s", BH1750_ADDR, esp_err_to_name(err));
        goto cleanup;
    }
    vTaskDelay(pdMS_TO_TICKS(10));
    err = i2c_master_transmit(s_bh1750_dev, &bh_cmds[1], 1, I2C_TIMEOUT_MS);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "BH1750 (0x%02X) failed CONT_HRES: %s", BH1750_ADDR, esp_err_to_name(err));
        goto cleanup;
    }

    // 2. Setup BME280 (0x77)
    i2c_device_config_t bme_cfg = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = BME280_ADDR,
        .scl_speed_hz = I2C_FREQ_HZ,
    };
    err = i2c_master_bus_add_device(s_bus_handle, &bme_cfg, &s_bme280_dev);
    if (err != ESP_OK) goto cleanup;

    uint8_t chip_id = 0;
    err = bme280_read_reg(BME280_REG_CHIP_ID, &chip_id, 1);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "BME280 (0x%02X) failed reading CHIP_ID: %s", BME280_ADDR, esp_err_to_name(err));
        goto cleanup;
    }

    err = bme280_load_calibration();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "BME280 failed loading calibration: %s", esp_err_to_name(err));
        goto cleanup;
    }

    // CONFIG (0xF5): standby 1000 ms, IIR filter x4
    err = bme280_write_reg(BME280_REG_CONFIG, 0xA8);
    if (err != ESP_OK) goto cleanup;

    // CTRL_HUM (0xF2 = 0x01): Humidity oversampling x1 (MUST be written before CTRL_MEAS!)
    err = bme280_write_reg(BME280_REG_CTRL_HUM, 0x01);
    if (err != ESP_OK) goto cleanup;

    // CTRL_MEAS (0xF4 = 0x27): Temp x1, Press x1, Normal mode (latches CTRL_HUM)
    err = bme280_write_reg(BME280_REG_CTRL_MEAS, 0x27);
    if (err != ESP_OK) goto cleanup;

    vTaskDelay(pdMS_TO_TICKS(150));
    ESP_LOGI(TAG, "I2C sensors initialized (BME280 [ID=0x%02X] @ 0x%02X, BH1750 @ 0x%02X)",
             chip_id, BME280_ADDR, BH1750_ADDR);
    return ESP_OK;

cleanup:
    sensors_i2c_deinit();
    return err;
}

esp_err_t sensors_i2c_hard_reset(void)
{
    ESP_LOGW(TAG, "Executing hard power-cycle on sensor rail (GPIO%d)...", I2C_PWR_PIN);
    sensors_i2c_deinit();

    // Drive PWR, SDA, and SCL LOW simultaneously so pull-ups cannot back-power sensors via ESD diodes
    gpio_config_t discharge_cfg = {
        .pin_bit_mask = (1ULL << I2C_PWR_PIN) | (1ULL << I2C_SDA_PIN) | (1ULL << I2C_SCL_PIN),
        .mode = GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    gpio_config(&discharge_cfg);
    gpio_set_level(I2C_PWR_PIN, 0);
    gpio_set_level(I2C_SDA_PIN, 0);
    gpio_set_level(I2C_SCL_PIN, 0);
    vTaskDelay(pdMS_TO_TICKS(200));

    // Release SDA/SCL back to default state before re-enabling power and I2C master
    gpio_reset_pin(I2C_SDA_PIN);
    gpio_reset_pin(I2C_SCL_PIN);

    esp_err_t err = sensors_power_rail_on();
    if (err != ESP_OK) {
        return err;
    }

    return sensors_bus_and_devices_setup();
}

esp_err_t sensors_i2c_init(void)
{
    if (s_bus_handle != NULL) {
        return ESP_ERR_INVALID_STATE;
    }

    esp_err_t err = sensors_power_rail_on();
    if (err != ESP_OK) {
        return err;
    }

    err = sensors_bus_and_devices_setup();
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "Initial I2C setup failed (%s), retrying after GPIO%d hard power-cycle...",
                 esp_err_to_name(err), I2C_PWR_PIN);
        err = sensors_i2c_hard_reset();
    }
    return err;
}

static esp_err_t sensors_read_once(env_telemetry_t *out_data)
{
    if (!s_bus_handle || !out_data) {
        return ESP_ERR_INVALID_STATE;
    }

    // 1. Read BH1750 (2 bytes)
    uint8_t lux_raw[2] = {0};
    esp_err_t err = i2c_master_receive(s_bh1750_dev, lux_raw, sizeof(lux_raw), I2C_TIMEOUT_MS);
    if (err != ESP_OK) {
        return err;
    }
    uint16_t raw_counts = ((uint16_t)lux_raw[0] << 8) | lux_raw[1];
    out_data->lux = (float)raw_counts / 1.2f;

    // 2. Burst read BME280 (8 bytes: 0xF7..0xFE)
    uint8_t bme_raw[8] = {0};
    err = bme280_read_reg(BME280_REG_PRESS_MSB, bme_raw, sizeof(bme_raw));
    if (err != ESP_OK) {
        return err;
    }

    int32_t adc_P = ((int32_t)bme_raw[0] << 12) | ((int32_t)bme_raw[1] << 4) | ((int32_t)bme_raw[2] >> 4);
    int32_t adc_T = ((int32_t)bme_raw[3] << 12) | ((int32_t)bme_raw[4] << 4) | ((int32_t)bme_raw[5] >> 4);
    int32_t adc_H = ((int32_t)bme_raw[6] << 8)  | (int32_t)bme_raw[7];

    out_data->temperature_c = bme280_compensate_temp(adc_T);
    out_data->pressure_hpa  = bme280_compensate_press(adc_P);
    out_data->humidity_pct  = bme280_compensate_hum(adc_H);
    out_data->vpd_kpa       = compute_vpd_kpa(out_data->temperature_c, out_data->humidity_pct);

    return ESP_OK;
}

esp_err_t sensors_i2c_read_all(env_telemetry_t *out_data)
{
    if (!out_data) {
        return ESP_ERR_INVALID_ARG;
    }

    esp_err_t err = sensors_read_once(out_data);
    if (err == ESP_OK) {
        return ESP_OK;
    }

    ESP_LOGW(TAG, "I2C read error (%s) -> attempting GPIO%d hard power-cycle recovery",
             esp_err_to_name(err), I2C_PWR_PIN);
    err = sensors_i2c_hard_reset();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "Hard power-cycle recovery failed: %s", esp_err_to_name(err));
        return err;
    }

    return sensors_read_once(out_data);
}

esp_err_t sensors_i2c_deinit(void)
{
    if (s_bme280_dev) {
        i2c_master_bus_rm_device(s_bme280_dev);
        s_bme280_dev = NULL;
    }
    if (s_bh1750_dev) {
        i2c_master_bus_rm_device(s_bh1750_dev);
        s_bh1750_dev = NULL;
    }
    if (s_bus_handle) {
        i2c_del_master_bus(s_bus_handle);
        s_bus_handle = NULL;
    }
    return ESP_OK;
}
