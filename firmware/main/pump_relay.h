#ifndef PUMP_RELAY_H
#define PUMP_RELAY_H

#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

esp_err_t pump_relay_init(void);
esp_err_t pump_relay_run_ms(uint32_t duration_ms);
void      pump_relay_stop(void);
bool      pump_relay_is_running(void);

#ifdef __cplusplus
}
#endif

#endif // PUMP_RELAY_H