#ifndef SOIL_ADC_H
#define SOIL_ADC_H

#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif
    esp_err_t soil_adc_init(void);
    esp_err_t soil_adc_read_mv(float *out_mv);
    esp_err_t soil_adc_read_theta(float *out_theta);
    esp_err_t soil_adc_read_theta_compensated(float temp_c, float *out_theta);
#ifdef __cplusplus
}
#endif

#endif