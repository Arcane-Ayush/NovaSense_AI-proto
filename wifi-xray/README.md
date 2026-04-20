# WiFi X-Ray — Through-Wall Human Detection
### Hackathon Project | WiFi CSI Sensing

---

## What This Does
Detects and visualizes human movement through walls using only WiFi signals.
No cameras. No special sensors. Just a ~₹700 ESP32 board and your router.

**Tech stack:** ESP32-S3 → CSI data → Python signal processing → WebSocket → Live web dashboard

---

## Quick Start (Simulated Mode — No Hardware Needed)

### 1. Install Python dependencies
```bash
cd backend
pip install fastapi uvicorn websockets numpy scipy
```

### 2. Start the server
```bash
python server.py
```
You should see:
```
WiFi X-Ray Server
WebSocket: ws://localhost:8000/ws
Open frontend/index.html in your browser
```

### 3. Open the dashboard
Open `frontend/index.html` in Chrome or Firefox.
The dashboard connects automatically and shows a simulated person moving through a room.

---

## Project Structure
```
wifi-xray/
├── backend/
│   ├── server.py          ← Main server (FastAPI + WebSocket)
│   └── esp32_reader.py    ← ESP32 hardware reader (when you get boards)
├── frontend/
│   └── index.html         ← Full dashboard UI
├── ml/
│   └── signal_processing.py  ← CSI filtering + feature extraction
└── README.md
```

---

## Switching to Real Hardware (ESP32)

### Hardware needed
- 2× ESP32-S3 DevKit (~₹700–900 each on Amazon India, search "ESP32-S3 DevKit")
- USB cable (Type-C)
- That's it!

### Step 1: Flash the ESP32 firmware
```bash
# Install ESP-IDF or use Arduino IDE
git clone https://github.com/espressif/esp-csi
cd esp-csi/examples/csi_recv
# Set your WiFi SSID/password in menuconfig
idf.py build flash monitor
```

### Step 2: Connect receiver ESP32 to laptop via USB

### Step 3: Update server.py
Open `backend/server.py` and follow the integration instructions in `esp32_reader.py`.
Change `SOURCE_MODE = "esp32"` and set your serial port.

### Step 4: Run
```bash
python server.py
```
The dashboard now shows real CSI data from your ESP32!

---

## How It Works (For Judges)

```
WiFi Router
    │  (2.4 GHz radio waves fill the room)
    │
    ▼
Person in room
    │  (body reflects & absorbs signals differently when moving)
    │
    ▼
ESP32-S3 receiver
    │  (reads Channel State Information: 56 subcarriers × amplitude + phase @ 20Hz)
    │
    ▼
Signal Processing (Python)
    │  (bandpass filter 0.1–3Hz → PCA denoising → feature extraction)
    │
    ▼
ML / Rule-based classifier
    │  (motion score + dominant frequency → activity label)
    │  (maps to 17 body keypoints via pose estimation)
    │
    ▼
WebSocket → Dashboard
    │  (real-time skeleton, heatmap, CSI signal graph)
    └─ (updates at 20 FPS)
```

---

## Key Talking Points for Judges

**"Why not just use a camera?"**
→ Privacy! WiFi sensing detects presence without recording video or identifying faces.
  No GDPR issues, works in bathrooms/changing rooms where cameras can't go.

**"What are real applications?"**
→ Elderly fall detection, smart home automation, hospital patient monitoring,
  search & rescue, anti-intrusion without CCTV

**"What's the physics?"**
→ When a person moves, they scatter WiFi waves (multipath effect). The receiver
  sees the channel change — like a shadow moving across a flashlight beam.
  We analyze 56 frequency channels simultaneously to extract motion patterns.

**"Can it see through any wall?"**
→ Yes for drywall/wood (2.4GHz penetrates easily). Concrete reduces range but
  motion is still detectable up to ~5 meters.

---

## Calibration (For Real Hardware)

Before demo, run 2-minute calibration:
1. Keep the room empty for 30s (baseline capture)
2. Walk around for 30s (motion signature)
3. Stand still for 30s (static presence)
4. Sit down for 30s (seated detection)

The system automatically adjusts thresholds.

---

## Hackathon Demo Script

1. Show the empty room view on screen
2. Have a team member walk BEHIND a cardboard wall or door
3. Watch the skeleton appear on screen in real time
4. Show the CSI signal graph spiking during movement
5. Show the heatmap filling up where they walked
6. Demo different activities: walking → standing → waving

**Time: 3 minutes. Guaranteed wow moment.**

---

## Academic References

- Fei Wang et al., "WiFi Sensing with Channel State Information" (ACM Computing Surveys, 2019)
- Yuan et al., "DensePose from WiFi" (Meta AI Research, 2022)
- ESPectre project: github.com/francescopace/espectre
- esp-csi official: github.com/espressif/esp-csi

---

## Team

Built for [Your College] Hackathon 2024
