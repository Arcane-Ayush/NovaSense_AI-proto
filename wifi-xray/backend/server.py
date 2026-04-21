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
PEOPLE_CLASSES = ["0 people", "1 person", "2 people", "3 people", "4+ people"]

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

    # Input tensor: (1 batch, 10 seq_len, 54 features)
    input_data = np.array([action_history], dtype=np.float32)
    ort_inputs = {ort_session.get_inputs()[0].name: input_data}
    ort_outs   = ort_session.run(None, ort_inputs)

    # Calculate real confidence using Softmax
    logits = ort_outs[0][0] # first batch
    exp_logits = np.exp(logits - np.max(logits)) # stability
    probabilities = exp_logits / np.sum(exp_logits)
    
    predicted_idx = int(np.argmax(probabilities))
    confidence = float(np.max(probabilities))
    
    return PEOPLE_CLASSES[predicted_idx], confidence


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
            confidence = 0.0
            if SOURCE_MODE == "simulated":
                sim_count = min(4, csi.get("n_people_sim", 0))
                people_count = PEOPLE_CLASSES[sim_count]
                confidence = 0.99
            else:
                if USE_OVERRIDE:
                    score = features.get("motion_score", 0)
                    if score < 0.0015:   people_count = "0 people"
                    elif score < 0.008:  people_count = "1 person"
                    elif score < 0.025:  people_count = "2 people"
                    elif score < 0.050:  people_count = "3 people"
                    else:                people_count = "4+ people"
                    confidence = 0.85 # Arbitrary high confidence for override
                else:
                    if ML_ENABLED:
                        res = classify_occupancy_ml(features, action_history)
                        if isinstance(res, tuple):
                            people_count, confidence = res
                        else:
                            people_count = res
                            confidence = 0.0
                    else:
                        people_count = "TRAIN_MODEL_FIRST"
                        confidence = 0.0

            # Numeric count for the frontend gauge (0-4)
            count_map = {
                "0 people": 0, "1 person": 1, "2 people": 2, "3 people": 3, 
                "4+ people": 4,
                "gathering_data...": -1, "unknown": -1, "TRAIN_MODEL_FIRST": -1
            }
            count_num = count_map.get(people_count, -1)

            # 4. Push payload to frontend
            payload = {
                "timestamp":      time.time(),
                "source":         SOURCE_MODE,
                "people_count":   people_count,    
                "count_num":      count_num,        
                "motion_score":   float(features.get("motion_score", 0)),
                "person": {
                    "detected":    count_num > 0,
                    "confidence":  confidence,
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