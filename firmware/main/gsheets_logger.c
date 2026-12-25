#include "gsheets_logger.h"

#include <string.h>
#include <stdbool.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "freertos/event_groups.h"

#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "nvs_flash.h"
#include "esp_http_client.h"
#include "esp_crt_bundle.h"

static const char *TAG = "GSHEETS_LOG";

#define WIFI_CONNECTED_BIT          BIT0
#define GSHEETS_QUEUE_LEN           4
#define GSHEETS_MAX_JSON_LEN        384
#define GSHEETS_TASK_STACK_BYTES    8192
#define GSHEETS_TASK_PRIORITY       3
#define GSHEETS_HTTP_TIMEOUT_MS     12000

typedef struct {
    char payload[GSHEETS_MAX_JSON_LEN];
} gsheets_msg_t;

static EventGroupHandle_t s_wifi_event_group = NULL;
static QueueHandle_t s_post_queue = NULL;
static bool s_enabled = false;
static uint32_t s_disconnect_count = 0;

static bool is_wifi_configured(void)
{
    return (WIFI_SSID[0] != '\0') && (strcmp(WIFI_SSID, "YOUR_WIFI_SSID") != 0);
}

static bool is_webhook_configured(void)
{
    return (strncmp(GSHEETS_WEBHOOK_URL, "https://", 8) == 0) &&
           (strstr(GSHEETS_WEBHOOK_URL, "YOUR_DEPLOYMENT_ID") == NULL);
}

static void wifi_event_handler(void *arg, esp_event_base_t event_base,
                               int32_t event_id, void *event_data)
{
    (void)arg;
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        if (s_wifi_event_group) {
            xEventGroupClearBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
        }
        s_disconnect_count++;
        if (s_disconnect_count == 1 || (s_disconnect_count % 12U) == 0U) {
            ESP_LOGW(TAG, "Wi-Fi disconnected (retry #%lu) -> reconnecting in background",
                     (unsigned long)s_disconnect_count);
        }
        esp_wifi_connect();
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *event = (ip_event_got_ip_t *)event_data;
        s_disconnect_count = 0;
        if (s_wifi_event_group) {
            xEventGroupSetBits(s_wifi_event_group, WIFI_CONNECTED_BIT);
        }
        ESP_LOGI(TAG, "Wi-Fi connected | IP: " IPSTR, IP2STR(&event->ip_info.ip));
    }
}

static void gsheets_send_https_post(const char *json_str)
{
    if (!is_webhook_configured()) {
        ESP_LOGW(TAG, "GSHEETS_WEBHOOK_URL is placeholder; skipping HTTPS POST");
        return;
    }

    // Περίμενε έως 5s αν το Wi-Fi επανασυνδέεται εκείνη τη στιγμή
    EventBits_t bits = xEventGroupWaitBits(
        s_wifi_event_group,
        WIFI_CONNECTED_BIT,
        pdFALSE,
        pdFALSE,
        pdMS_TO_TICKS(5000)
    );
    if ((bits & WIFI_CONNECTED_BIT) == 0) {
        ESP_LOGW(TAG, "Wi-Fi offline -> skipping Google Sheets backup (USB + SPIFFS active)");
        return;
    }

    /*
     * Σημείωση για Google Apps Script Web Apps:
     * Το script.google.com εκτελεί συγχρονισμένα τη doPost(e) και εγγράφει τη γραμμή
     * στο Google Sheet ΠΡΙΝ επιστρέψει HTTP 302 redirect προς το script.googleusercontent.com.
     * Με disable_auto_redirect = true αποφεύγεται 2ο TLS handshake και σφάλμα HTTP 405 σε POST redirect.
     */
    esp_http_client_config_t http_cfg = {
        .url = GSHEETS_WEBHOOK_URL,
        .method = HTTP_METHOD_POST,
        .timeout_ms = GSHEETS_HTTP_TIMEOUT_MS,
        .crt_bundle_attach = esp_crt_bundle_attach,
        .disable_auto_redirect = true,
        .buffer_size = 2048,
        .buffer_size_tx = 1024,
    };

    esp_http_client_handle_t client = esp_http_client_init(&http_cfg);
    if (!client) {
        ESP_LOGW(TAG, "Failed to allocate HTTP client");
        return;
    }

    esp_http_client_set_header(client, "Content-Type", "application/json");
    esp_http_client_set_post_field(client, json_str, (int)strlen(json_str));

    esp_err_t err = esp_http_client_perform(client);
    if (err == ESP_OK) {
        int status = esp_http_client_get_status_code(client);
        if (status == 200 || status == 201 || status == 302) {
            ESP_LOGI(TAG, "Google Sheets backup synced (HTTP %d)", status);
        } else {
            ESP_LOGW(TAG, "Google Sheets webhook returned unexpected HTTP %d", status);
        }
    } else {
        ESP_LOGW(TAG, "Google Sheets HTTPS POST failed: %s", esp_err_to_name(err));
    }

    esp_http_client_cleanup(client);
}

static void gsheets_worker_task(void *arg)
{
    (void)arg;
    gsheets_msg_t msg;

    while (1) {
        if (xQueueReceive(s_post_queue, &msg, portMAX_DELAY) == pdTRUE) {
            gsheets_send_https_post(msg.payload);
        }
    }
}

esp_err_t gsheets_wifi_init(void)
{
    if (!is_wifi_configured()) {
        ESP_LOGW(TAG, "WIFI_SSID not set in gsheets_logger.h -> Wi-Fi backup disabled (USB + SPIFFS active)");
        s_enabled = false;
        return ESP_OK;
    }

    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "NVS init failed (%s) -> continuing without Wi-Fi", esp_err_to_name(err));
        return ESP_OK;
    }

    s_wifi_event_group = xEventGroupCreate();
    s_post_queue = xQueueCreate(GSHEETS_QUEUE_LEN, sizeof(gsheets_msg_t));
    if (!s_wifi_event_group || !s_post_queue) {
        ESP_LOGE(TAG, "Failed to create Wi-Fi queue/event group -> continuing without Wi-Fi");
        return ESP_OK;
    }

    if (esp_netif_init() != ESP_OK || esp_event_loop_create_default() != ESP_OK) {
        ESP_LOGE(TAG, "Netif/Event loop init failed -> continuing without Wi-Fi");
        return ESP_OK;
    }
    esp_netif_create_default_wifi_sta();

    wifi_init_config_t init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    if (esp_wifi_init(&init_cfg) != ESP_OK) {
        ESP_LOGE(TAG, "esp_wifi_init failed -> continuing without Wi-Fi");
        return ESP_OK;
    }

    esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL);
    esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL);

    wifi_config_t wifi_cfg = {0};
    strlcpy((char *)wifi_cfg.sta.ssid, WIFI_SSID, sizeof(wifi_cfg.sta.ssid));
    strlcpy((char *)wifi_cfg.sta.password, WIFI_PASS, sizeof(wifi_cfg.sta.password));
    wifi_cfg.sta.threshold.authmode = (WIFI_PASS[0] == '\0') ? WIFI_AUTH_OPEN : WIFI_AUTH_WPA2_PSK;
    wifi_cfg.sta.pmf_cfg.capable = true;
    wifi_cfg.sta.pmf_cfg.required = false;

    esp_wifi_set_mode(WIFI_MODE_STA);
    esp_wifi_set_config(WIFI_IF_STA, &wifi_cfg);
    esp_wifi_start();
    esp_wifi_set_ps(WIFI_PS_MIN_MODEM);

    BaseType_t task_ok = xTaskCreate(
        gsheets_worker_task,
        "gsheets_worker",
        GSHEETS_TASK_STACK_BYTES,
        NULL,
        GSHEETS_TASK_PRIORITY,
        NULL
    );
    if (task_ok != pdPASS) {
        ESP_LOGE(TAG, "Failed to spawn gsheets_worker task");
        return ESP_OK;
    }

    s_enabled = true;

    // Σύντομη μη-κρίσιμη αναμονή (έως 5s) για αρχική λήψη IP πριν το βήμα t=0
    EventBits_t bits = xEventGroupWaitBits(
        s_wifi_event_group,
        WIFI_CONNECTED_BIT,
        pdFALSE,
        pdFALSE,
        pdMS_TO_TICKS(5000)
    );
    if ((bits & WIFI_CONNECTED_BIT) == 0) {
        ESP_LOGW(TAG, "Wi-Fi still connecting to '%s' in background; control loop starting immediately",
                 WIFI_SSID);
    }

    return ESP_OK;
}

void gsheets_post_json_async_safe(const char *json_payload)
{
    if (!s_enabled || !s_post_queue || !json_payload) {
        return;
    }

    gsheets_msg_t msg = {0};
    strlcpy(msg.payload, json_payload, sizeof(msg.payload));

    if (xQueueSend(s_post_queue, &msg, 0) != pdTRUE) {
        // Αν η ουρά είναι γεμάτη (π.χ. αργό δίκτυο), αντικαθιστούμε το παλαιότερο πακέτο
        gsheets_msg_t dropped;
        xQueueReceive(s_post_queue, &dropped, 0);
        xQueueSend(s_post_queue, &msg, 0);
    }
}

bool gsheets_wifi_is_connected(void)
{
    if (!s_enabled || !s_wifi_event_group) {
        return false;
    }
    return (xEventGroupGetBits(s_wifi_event_group) & WIFI_CONNECTED_BIT) != 0;
}
