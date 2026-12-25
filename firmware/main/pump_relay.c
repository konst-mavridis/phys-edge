#include "pump_relay.h"

#include "esp_log.h"
#include "esp_timer.h"
#include "driver/gpio.h"

static const char *TAG = "PUMP_RELAY";

#define RELAY_GPIO_PIN          GPIO_NUM_4
#define RELAY_ACTIVE_LOW        1
#define PUMP_MAX_DURATION_MS    15000   // Hard safety cap: 15s (~130-150mL max per pulse)

#if RELAY_ACTIVE_LOW
#define RELAY_LEVEL_ON          0
#define RELAY_LEVEL_OFF         1
#else
#define RELAY_LEVEL_ON          1
#define RELAY_LEVEL_OFF         0
#endif

static esp_timer_handle_t s_cutoff_timer = NULL;
static volatile bool s_is_running = false;

static void cutoff_timer_cb(void *arg)
{
    gpio_set_level(RELAY_GPIO_PIN, RELAY_LEVEL_OFF);
    s_is_running = false;
    ESP_LOGI(TAG, "Pump stopped (cutoff timer expired)");
}

esp_err_t pump_relay_init(void)
{
    if (s_cutoff_timer != NULL) {
        return ESP_ERR_INVALID_STATE;
    }

    // Set OFF level BEFORE enabling output driver to prevent boot glitch
    gpio_set_level(RELAY_GPIO_PIN, RELAY_LEVEL_OFF);

    gpio_config_t io_cfg = {
        .pin_bit_mask = (1ULL << RELAY_GPIO_PIN),
        .mode = GPIO_MODE_OUTPUT_OD,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    esp_err_t err = gpio_config(&io_cfg);
    if (err != ESP_OK) {
        return err;
    }

    gpio_set_level(RELAY_GPIO_PIN, RELAY_LEVEL_OFF);

    esp_timer_create_args_t timer_args = {
        .callback = cutoff_timer_cb,
        .arg = NULL,
        .dispatch_method = ESP_TIMER_TASK,
        .name = "pump_safety_timer",
    };
    err = esp_timer_create(&timer_args, &s_cutoff_timer);
    if (err != ESP_OK) {
        return err;
    }

    ESP_LOGI(TAG, "Pump relay initialized on GPIO%d (Active-LOW Open-Drain, OFF state)", RELAY_GPIO_PIN);
    return ESP_OK;
}

esp_err_t pump_relay_run_ms(uint32_t duration_ms)
{
    if (!s_cutoff_timer) {
        return ESP_ERR_INVALID_STATE;
    }
    if (duration_ms == 0) {
        pump_relay_stop();
        return ESP_OK;
    }
    if (duration_ms > PUMP_MAX_DURATION_MS) {
        ESP_LOGW(TAG, "Clamping requested pump time %lu ms to safety max %d ms",
                 (unsigned long)duration_ms, PUMP_MAX_DURATION_MS);
        duration_ms = PUMP_MAX_DURATION_MS;
    }

    esp_timer_stop(s_cutoff_timer);
    s_is_running = true;
    gpio_set_level(RELAY_GPIO_PIN, RELAY_LEVEL_ON);

    esp_err_t err = esp_timer_start_once(s_cutoff_timer, (uint64_t)duration_ms * 1000ULL);
    if (err != ESP_OK) {
        pump_relay_stop();
        return err;
    }

    ESP_LOGI(TAG, "Pump ON for %lu ms", (unsigned long)duration_ms);
    return ESP_OK;
}

void pump_relay_stop(void)
{
    if (s_cutoff_timer) {
        esp_timer_stop(s_cutoff_timer);
    }
    gpio_set_level(RELAY_GPIO_PIN, RELAY_LEVEL_OFF);
    s_is_running = false;
}

bool pump_relay_is_running(void)
{
    return s_is_running;
}