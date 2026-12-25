#ifndef SENSORS_I2C_H
#define SENSORS_I2C_H

#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float temperature_c;
    float humidity_pct;
    float pressure_hpa;
    float lux;
    float vpd_kpa;
} env_telemetry_t;

esp_err_t sensors_i2c_init(void);
esp_err_t sensors_i2c_read_all(env_telemetry_t *out_data);
esp_err_t sensors_i2c_hard_reset(void);
esp_err_t sensors_i2c_deinit(void);

#ifdef __cplusplus
}
#endif

#endif // SENSORS_I2C_H