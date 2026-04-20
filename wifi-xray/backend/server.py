import asyncio
import json
import math
import random
import time
import os
from typing import Optional
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import onnxruntime as ort

# Import your new signal processor
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'ml')))
from signal_processing import CSIFeatureExtractor

# Import the real hardware reader
from esp32_reader import start_esp32_reader, get_latest_csi

app = FastAPI(title="WiFi X-Ray API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── ML Model Setup ────────────────────────────────────────────────────────
# Load the trained model once at startup. 
# If it doesn't exist yet, we fall back to a "waiting" state.
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'csi_model.onnx')
try:
    ort_session = ort.InferenceSession(MODEL_PATH)
    ML_ENABLED = True
    print(f"SUCCESS: Loaded AI Brain from {MODEL_PATH}")
except Exception as e:
    ort_session = None
    ML_ENABLED = False
    print(f"WARNING: Could not load {MODEL_PATH}. Train your model first!")

# People-count class labels (must match training order in train_model.py)
PEOPLE_CLASSES = ["0 people", "1 person", "2 people", "3+ people"]

def classify_occupancy_ml(features: dict, action_history: list) -> str:
    """Run ONNX inference and return a people-count label."""
    if not ML_ENABLED or not features:
        return "unknown"

    # Build the 58-feature vector: motion_score, dominant_freq, amp_var_0…51
    current_frame = (
        [features.get("motion_score", 0), features.get("dominant_freq", 0)]
        + features.get("amp_var", [0] * 52)
    )
    action_history.append(current_frame)

    # Need a full 10-frame window for the LSTM
    if len(action_history) < 10:
        return "gathering_data..."
    if len(action_history) > 10:
        action_history.pop(0)

    # Input tensor: (1 batch, 10 seq_len, 58 features)
    input_data = np.array([action_history], dtype=np.float32)
    ort_inputs = {ort_session.get_inputs()[0].name: input_data}
    ort_outs   = ort_session.run(None, ort_inputs)

    predicted_idx = int(np.argmax(ort_outs[0]))
    return PEOPLE_CLASSES[predicted_idx]


# ─── Body keypoints (COCO format, 17 joints) ───────────────────────────────
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

SKELETON_EDGES = [
    (0,1),(0,2),(1,3),(2,4),           # face
    (5,6),                              # shoulders
    (5,7),(7,9),(6,8),(8,10),          # arms
    (5,11),(6,12),(11,12),             # torso
    (11,13),(13,15),(12,14),(14,16),   # legs
]

class PersonSimulator:
    """Simulates the visual skeleton. Now takes direction from the AI."""
    def __init__(self, room_w=800, room_h=500):
        self.room_w = room_w
        self.room_h = room_h
        self.t = 0
        self.base_x = room_w * 0.5
        self.base_y = room_h * 0.5
        self.walk_phase = 0
        self.direction = random.uniform(0, 2 * math.pi)
        self.speed = 1.2
        self.person_height = 140

    def update(self, ai_predicted_action: str):
        self.t += 1
        
        # Move base position based on what the AI thinks is happening
        if ai_predicted_action == "walking":
            self.walk_phase += 0.15
            self.base_x += math.cos(self.direction) * self.speed
            self.base_y += math.sin(self.direction) * self.speed * 0.4
            margin = 80
            if self.base_x < margin or self.base_x > self.room_w - margin:
                self.direction = math.pi - self.direction + random.uniform(-0.3, 0.3)
            if self.base_y < margin or self.base_y > self.room_h - margin:
                self.direction = -self.direction + random.uniform(-0.3, 0.3)
            self.base_x = max(margin, min(self.room_w - margin, self.base_x))
            self.base_y = max(margin, min(self.room_h - margin, self.base_y))
        elif ai_predicted_action == "waving":
            self.walk_phase += 0.05
        else:
            self.walk_phase += 0.02

        return self.get_keypoints(ai_predicted_action)

    def get_keypoints(self, a: str):
        cx, cy, h, wp = self.base_x, self.base_y, self.person_height, self.walk_phase
        bob = math.sin(wp * 2) * (4 if a == "walking" else 0.5)
        pts = {}

        # Head & Shoulders
        pts[0]  = (cx, cy - h*0.5 + bob)
        pts[1]  = (cx - 6, cy - h*0.52 + bob)
        pts[2]  = (cx + 6, cy - h*0.52 + bob)
        pts[3]  = (cx - 10, cy - h*0.48 + bob)
        pts[4]  = (cx + 10, cy - h*0.48 + bob)
        pts[5]  = (cx - h*0.18, cy - h*0.3 + bob)
        pts[6]  = (cx + h*0.18, cy - h*0.3 + bob)

        # Arms
        arm_swing = math.sin(wp) * (15 if a == "walking" else 0)
        wave_r = math.sin(wp * 3) * (30 if a == "waving" else 0)
        pts[7]  = (cx - h*0.25 + arm_swing, cy - h*0.12)
        pts[8]  = (cx + h*0.25 - arm_swing, cy - h*0.12)
        pts[9]  = (cx - h*0.28 + arm_swing*1.5, cy)
        pts[10] = (cx + h*0.28 - arm_swing*1.5 + wave_r, cy - h*0.2 + wave_r * 0.5)

        # Torso & Legs
        pts[11] = (cx - h*0.1, cy + h*0.1 + bob)
        pts[12] = (cx + h*0.1, cy + h*0.1 + bob)
        leg_l = math.sin(wp) * (12 if a == "walking" else 0)
        leg_r = math.sin(wp + math.pi) * (12 if a == "walking" else 0)
        sit_offset = h*0.15 if a == "sitting" else 0
        pts[13] = (cx - h*0.12 + leg_l, cy + h*0.28 + sit_offset)
        pts[14] = (cx + h*0.12 + leg_r, cy + h*0.28 + sit_offset)
        pts[15] = (cx - h*0.14 + leg_l*1.5, cy + h*0.46 + sit_offset)
        pts[16] = (cx + h*0.14 + leg_r*1.5, cy + h*0.46 + sit_offset)

        return [{"x": float(pts[i][0]), "y": float(pts[i][1]), "name": KEYPOINT_NAMES[i], "confidence": 0.95} for i in range(17)]


class CSISimulator:
    """
    Simulates raw CSI amplitude / phase data.
    Cycles through occupancy counts 0 → 1 → 2 → 3 to demo all classes.
    """
    def __init__(self):
        self.t            = 0
        self.baseline     = np.random.uniform(0.3, 0.7, 56)
        self.n_people     = 1          # start with 1 person
        self.scene_timer  = 150        # frames until next scene change
        # Each "person" gets a persistent random frequency
        self.person_freqs = [random.uniform(0.2, 2.5) for _ in range(4)]

    def get_csi(self):
        self.t           += 1
        self.scene_timer -= 1

        # Cycle occupancy count for demo purposes
        if self.scene_timer <= 0:
            self.n_people    = (self.n_people % 4)  # 0 → 1 → 2 → 3 → 0 …
            self.n_people   += 1 if self.n_people < 3 else -self.n_people
            self.n_people    = max(0, min(3, self.n_people))
            self.scene_timer = random.randint(80, 200)

        noise  = np.random.normal(0, 0.015 + 0.01 * self.n_people, 56)
        motion = np.zeros(56)

        for p in range(self.n_people):
            freq   = self.person_freqs[p]
            center = int(14 + p * 10 + 8 * math.sin(self.t * 0.04 + p))
            center = max(0, min(55, center))
            for i in range(56):
                dist      = abs(i - center)
                motion[i] += 0.12 * math.exp(-dist * 0.08) * math.sin(self.t * freq * 0.3 + i * 0.2)

        amplitude = np.clip(self.baseline + noise + motion, 0, 1).tolist()
        phase     = [math.sin(self.t * 0.1 + i * 0.3 + self.n_people * 0.5) for i in range(56)]
        return {"amplitude": amplitude, "phase": phase, "n_people_sim": self.n_people}

# ─── Global state ────────────────────────────────────────────────────────────
simulator          = PersonSimulator()
csi_sim            = CSISimulator()
feature_extractor  = CSIFeatureExtractor()
connected_clients: list[WebSocket] = []

print("\n=== NovaSense Server Setup ===")
print("1. [Demo] Simulated Math Waves (Fake data, flawless demo)")
print("2. [Hack] ESP32 Live Physics Override (Real waves, simple rule-based counting)")
print("3. [AI]   ESP32 Trained Neural Network (Real waves, Custom AI brain)")
_choice = input("Select operation mode (1/2/3) [Default 3]: ").strip()

if _choice == "1":
    SOURCE_MODE = "simulated"
    USE_OVERRIDE = False
elif _choice == "2":
    SOURCE_MODE = "esp32"
    USE_OVERRIDE = True
else:
    SOURCE_MODE = "esp32"
    USE_OVERRIDE = False

if SOURCE_MODE == "esp32":
    print("Starting ESP32 Hardware Reader...")
    start_esp32_reader()

# ─── WebSocket endpoint ───────────────────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    connected_clients.append(ws)
    action_history = [] 
    
    print(f"Client connected. Total: {len(connected_clients)}")
    
    # Calibration for visualizer
    calib_buffer = []
    baseline = None
    
    try:
        while True:
            # 1. Get raw radio waves (simulated or real ESP32)
            if SOURCE_MODE == "esp32":
                csi = get_latest_csi()
                if not csi:
                    await asyncio.sleep(0.01)
                    continue
                
                # --- Create a flat-line visualizer like csi_reader.py ---
                amp = np.array(csi["amplitude"])
                if len(calib_buffer) < 60:
                    calib_buffer.append(amp)
                    csi["display_amplitude"] = amp.tolist()
                else:
                    if baseline is None:
                        baseline = np.mean(calib_buffer, axis=0)
                    # Absolute difference from empty room, scaled up for the UI
                    diff = np.abs(amp - baseline) * 4.0
                    csi["display_amplitude"] = np.clip(diff, 0, 1).tolist()
            else:
                csi = csi_sim.get_csi()
                csi["display_amplitude"] = csi["amplitude"]

            # 2. Extract signal features
            feature_extractor.push(csi["amplitude"], csi["phase"])
            features = feature_extractor.get_features()

            # 3. AI people-count prediction
            if SOURCE_MODE == "simulated":
                sim_count = min(3, csi.get("n_people_sim", 0))
                people_count = PEOPLE_CLASSES[sim_count]
            else:
                if USE_OVERRIDE:
                    score = features.get("motion_score", 0)
                    if score < 0.0015:   people_count = "0 people"
                    elif score < 0.008:  people_count = "1 person"
                    elif score < 0.025:  people_count = "2 people"
                    else:                people_count = "3+ people"
                else:
                    if ML_ENABLED:
                        people_count = classify_occupancy_ml(features, action_history)
                    else:
                        people_count = "TRAIN_MODEL_FIRST"

            # Numeric count for the frontend gauge (0/1/2/3)
            count_map = {"0 people": 0, "1 person": 1, "2 people": 2, "3+ people": 3,
                         "gathering_data...": -1, "unknown": -1, "TRAIN_MODEL_FIRST": -1}
            count_num = count_map.get(people_count, -1)

            # 4. Update visual skeleton
            keypoints = simulator.update("walking" if count_num > 0 else "standing")

            # 5. Push payload to frontend
            payload = {
                "timestamp":      time.time(),
                "source":         SOURCE_MODE,
                "people_count":   people_count,    # human-readable label
                "count_num":      count_num,        # integer 0-3 (or -1 if unknown)
                "action":         people_count,     # kept for backward compat
                "person": {
                    "detected":    count_num > 0,
                    "confidence":  0.94 if ML_ENABLED else 0.0,
                    "x_room":      float(simulator.base_x),
                    "y_room":      float(simulator.base_y),
                    "keypoints":   keypoints,
                    "edges":       SKELETON_EDGES,
                },
                "csi":            csi,
                "signal_strength": round(random.uniform(-65, -45), 1),
                "fps":            20,
            }
            await ws.send_json(payload)
            await asyncio.sleep(1 / 20)

    except WebSocketDisconnect:
        connected_clients.remove(ws)


if __name__ == "__main__":
    print("\nNovaSense — People Counter Server")
    print("  WebSocket:  ws://localhost:8000/ws")
    print("  Dashboard:  open frontend/index.html")
    print("  ML Model:  ", "LOADED ✓" if ML_ENABLED else "NOT FOUND — train first")
    print()
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")