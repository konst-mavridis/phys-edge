import csv
import datetime
import serial
import serial.tools.list_ports

# Βρίσκει αυτόματα τη θύρα USB του ESP32-S3 στο macOS (/dev/cu.usbmodem*)
ports = [p.device for p in serial.tools.list_ports.comports() if "usbmodem" in p.device or "usbserial" in p.device]
if not ports:
    raise RuntimeError("Δεν βρέθηκε συνδεδεμένο ESP32-S3. Έλεγξε το καλώδιο USB.")

PORT = ports[0]
BAUD = 115200
FILENAME = f"eucys_mint_run_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

HEADER = [
    "pc_timestamp", "t_step", "uptime_s", "theta", "temp_c", "rh_pct",
    "pressure_hpa", "vpd_kpa", "lux", "light_norm", "fast_res",
    "cusum_score", "fault_code", "irr_cmd_mm", "pump_ms"
]

print(f"Connected to {PORT} -> Saving CSV to {FILENAME}")

with serial.Serial(PORT, BAUD, timeout=2) as ser, open(FILENAME, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(HEADER)
    f.flush()

    while True:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if not line:
            continue

        if line.startswith("CSV_DATA,"):
            parts = line.split(",")[1:]
            now_str = datetime.datetime.now().isoformat(timespec="seconds")
            writer.writerow([now_str] + parts)
            f.flush()
            print(f"[SAVED {now_str}] step={parts[0]} theta={parts[2]} VPD={parts[6]} u={parts[12]}mm")
        else:
            # Εκτυπώνει και τα υπόλοιπα ESP_LOGI/W/E στην οθόνη για επίβλεψη
            print(line)