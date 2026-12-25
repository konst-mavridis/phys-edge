#ifndef GSHEETS_LOGGER_H
#define GSHEETS_LOGGER_H

#include <stdbool.h>
#include "esp_err.h"

#ifdef __cplusplus
extern "C" {
#endif

// --- Ρυθμίσεις Wi-Fi & Google Apps Script Webhook ---
// Συμπληρώστε τα παρακάτω πριν το τελικό flash (ή ορίστε τα μέσω compiler flags):
#ifndef WIFI_SSID
#define WIFI_SSID               "VODAFONE_GigaWiFiHome_0071"
#endif

#ifndef WIFI_PASS
#define WIFI_PASS               "6973693949Mx"
#endif

#ifndef GSHEETS_WEBHOOK_URL
#define GSHEETS_WEBHOOK_URL     "https://script.google.com/macros/s/AKfycbzwVoSSI9Y87D1OvptLAlrF9eFRoIHKV3Mb6UN1vJXPzDJr87h2lB7woPJSY7ZWUC-JfQ/exec"
#endif

/*
 * Ενδεικτικό Google Apps Script (Extensions -> Apps Script -> Deploy as Web App,
 * Execute as: Me, Who has access: Anyone):
 *
 * function doPost(e) {
 *   var sheet = SpreadsheetApp.getActiveSpreadsheet().getActiveSheet();
 *   if (sheet.getLastRow() === 0) {
 *     sheet.appendRow(["timestamp_iso","t_step","uptime_s","theta","temp_c","rh_pct",
 *                      "pressure_hpa","vpd_kpa","lux","light_norm","fast_res",
 *                      "cusum_score","fault_code","irr_cmd_mm","pump_ms"]);
 *   }
 *   var d = JSON.parse(e.postData.contents);
 *   sheet.appendRow([new Date().toISOString(), d.t_step, d.uptime_s, d.theta, d.temp_c,
 *                    d.rh_pct, d.pressure_hpa, d.vpd_kpa, d.lux, d.light_norm,
 *                    d.fast_res, d.cusum_score, d.fault_code, d.irr_cmd_mm, d.pump_ms]);
 *   return ContentService.createTextOutput("OK");
 * }
 */

/**
 * Αρχικοποιεί NVS, Wi-Fi Station (με αυτόματο background reconnect) και το
 * ασύγχρονο worker task για αποστολή HTTPS POST στο Google Sheets.
 * Είναι fail-safe: επιστρέφει ESP_OK ακόμη και αν το Wi-Fi δεν είναι διαθέσιμο
 * κατά την εκκίνηση, ώστε να μην μπλοκάρεται ποτέ ο έλεγχος ποτίσματος.
 */
esp_err_t gsheets_wifi_init(void);

/**
 * Προωθεί ασύγχρονα (non-blocking) ένα JSON string στην ουρά αποστολής.
 * Αν δεν υπάρχει σύνδεση Wi-Fi ή το webhook αποτύχει, η κύρια λούπα συνεχίζει απρόσκοπτα.
 */
void gsheets_post_json_async_safe(const char *json_payload);

/**
 * Επιστρέφει true αν το ESP32-S3 έχει ενεργή IP μέσω Wi-Fi.
 */
bool gsheets_wifi_is_connected(void);

#ifdef __cplusplus
}
#endif

#endif // GSHEETS_LOGGER_H
