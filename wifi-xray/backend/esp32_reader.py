"""
ESP32 Real Hardware CSI Reader
================================
Replaces the simulator in server.py when you have physical ESP32-S3 boards.

HARDWARE SETUP:
  1. Buy 2x ESP32-S3 DevKit (~₹700-900 each on Amazon India)
  2. Flash ESP32 #1 (transmitter): use esp-csi/examples/csi_send firmware
  3. Flash ESP32 #2 (receiver):   use esp-csi/examples/csi_recv firmware
  4. Connect receiver ESP32 via USB to your laptop
  5. Set SERIAL_PORT below and run this alongside server.py

Firmware source: https://github.com/espressif/esp-csi

Install extras: pip install pyserial
"""

import serial
import json
import re
import threading
import queue
import numpy as np

# ── CONFIG ───────────────────────────────────────────────
SERIAL_PORT = "/dev/ttyACM0"  # ESP32-C6 USB-JTAG on Linux
BAUD_RATE   = 921600           # ESP-CSI firmware default
# ─────────────────────────────────────────────────────────

csi_queue = queue.Queue(maxsize=50)

def parse_csi_line(line: str):
    """
    Parse a CSI data line from the ESP32 serial output.
    ESP-CSI format: CSI_DATA,<mac>,<rssi>,<rate>,<noise>,<len>,[<data...>]
    """
    try:
        if "CSI_DATA" not in line:
            return None

        parts = line.strip().split(",")
        if len(parts) < 7:
            return None

        # Extract RSSI (parts[0]="CSI_DATA", parts[1]=role, parts[2]=MAC, parts[3]=RSSI)
        try:
            rssi = int(parts[3])
        except ValueError:
            rssi = -60

        # Extract raw CSI bytes from bracketed section
        bracket_match = re.search(r'\[([^\]]+)\]', line)
        if not bracket_match:
            return None

        raw = list(map(int, bracket_match.group(1).split(',')))

        # ESP32-C6 CSI: interleaved imaginary, real per subcarrier
        # HT20 on C6 = 52 active subcarriers
        n_subcarriers = min(len(raw) // 2, 52)
        amplitude = []
        phase = []

        for i in range(n_subcarriers):
            imag = raw[i * 2]
            real = raw[i * 2 + 1]
            amp = np.sqrt(real**2 + imag**2)
            ph  = np.arctan2(imag, real)
            amplitude.append(float(amp))
            phase.append(float(ph))

        # Normalize amplitude to 0-1
        max_amp = max(amplitude) if amplitude else 1
        amplitude = [a / max_amp for a in amplitude]
        # Normalize phase to -1..1
        phase = [p / np.pi for p in phase]

        # Pad to 52 if fewer subcarriers received
        while len(amplitude) < 52:
            amplitude.append(0.0)
            phase.append(0.0)

        return {
            "amplitude": amplitude[:52],
            "phase":     phase[:52],
            "rssi":      rssi,
            "raw_len":   len(raw),
        }

    except Exception as e:
        return None


def serial_reader_thread():
    """Runs in background, continuously reads from ESP32 serial port."""
    print(f"Connecting to ESP32 on {SERIAL_PORT} at {BAUD_RATE} baud...")
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print("ESP32 connected!")
        while True:
            try:
                line = ser.readline().decode("utf-8", errors="ignore")
                parsed = parse_csi_line(line)
                if parsed:
                    if not csi_queue.full():
                        csi_queue.put(parsed)
            except Exception:
                pass
    except serial.SerialException as e:
        print(f"Serial error: {e}")
        print("Check SERIAL_PORT setting and ensure ESP32 is connected.")


def start_esp32_reader():
    """Call this to start the background serial reader thread."""
    t = threading.Thread(target=serial_reader_thread, daemon=True)
    t.start()
    return t


def get_latest_csi():
    """Get the most recent CSI reading (non-blocking)."""
    latest = None
    while not csi_queue.empty():
        latest = csi_queue.get_nowait()
    return latest


# ─── Motion detection from CSI ───────────────────────────────────────────────
class MotionDetector:
    """
    Simple variance-based motion detector.
    When a person moves, CSI amplitude variance spikes across subcarriers.
    """

    def __init__(self, window=30, threshold=0.008):
        self.window = window
        self.threshold = threshold
        self.history = []  # rolling buffer of amplitude arrays

    def update(self, amplitude: list) -> dict:
        self.history.append(amplitude)
        if len(self.history) > self.window:
            self.history.pop(0)

        if len(self.history) < 5:
            return {"motion": False, "score": 0.0, "direction": None}

        arr = np.array(self.history)  # shape: (window, 56)
        variance = np.var(arr, axis=0)  # variance per subcarrier
        mean_var = float(np.mean(variance))

        # Find which subcarriers are most disturbed (helps with direction)
        peak_idx = int(np.argmax(variance))
        direction = "left" if peak_idx < 28 else "right"

        return {
            "motion": mean_var > self.threshold,
            "score": round(min(mean_var / self.threshold, 1.0), 3),
            "direction": direction if mean_var > self.threshold else None,
            "variance_profile": variance.tolist(),
        }


# ─── Integration instructions ────────────────────────────────────────────────
INTEGRATION_GUIDE = """
HOW TO SWAP SIMULATOR → REAL ESP32 IN server.py
================================================

1. Import this module in server.py:
       from esp32_reader import start_esp32_reader, get_latest_csi, MotionDetector

2. At startup, call:
       start_esp32_reader()
       detector = MotionDetector()

3. In the WebSocket loop, replace:
       csi = csi_sim.get_csi(has_motion)
   with:
       raw = get_latest_csi()
       if raw:
           motion_info = detector.update(raw["amplitude"])
           csi = raw
       else:
           csi = csi_sim.get_csi(False)  # fallback

4. Change SOURCE_MODE = "esp32"

That's it! The frontend receives the same JSON format either way.
"""

if __name__ == "__main__":
    print(INTEGRATION_GUIDE)
