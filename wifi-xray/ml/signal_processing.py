"""
WiFi CSI Signal Processing Module
===================================
Converts raw CSI amplitude/phase arrays into motion features.
Used by server.py between raw data collection and the ML model.

Install: pip install numpy scipy
"""

import numpy as np
from collections import deque
import math



# ─── Feature extractor ────────────────────────────────────────────────────────
class CSIFeatureExtractor:
    """
    Maintains a rolling window of CSI samples and extracts features
    for the ML model on each new sample.
    """

    def __init__(self, window_size=60, n_subcarriers=52, fs=20.0):
        self.window_size = window_size
        self.n = n_subcarriers
        self.fs = fs
        # Rolling buffers: one per subcarrier
        self.amp_history = deque(maxlen=window_size)
        self.phase_history = deque(maxlen=window_size)

    def push(self, amplitude: list, phase: list):
        """Add a new CSI sample."""
        self.amp_history.append(amplitude[:self.n])
        self.phase_history.append(phase[:self.n])

    def get_features(self) -> dict:
        """
        Extract a feature vector from the current window.
        Returns dict of named features used by the ML model.
        """
        if len(self.amp_history) < 10:
            return {}

        amp = np.array(self.amp_history)    # (T, 56)
        phase = np.array(self.phase_history) # (T, 56)

        # 1. Variance across time per subcarrier — key motion indicator
        amp_var = np.var(amp, axis=0)           # (56,)
        phase_var = np.var(phase, axis=0)       # (56,)

        # 2. Mean per subcarrier
        amp_mean = np.mean(amp, axis=0)

        # 3. Rate of change (diff)
        amp_diff = np.diff(amp, axis=0)
        diff_energy = np.mean(amp_diff ** 2, axis=0)  # (56,)

        # 4. FFT of the most variable subcarrier
        peak_sub = int(np.argmax(amp_var))
        fft_vals = np.abs(np.fft.rfft(amp[:, peak_sub]))
        freqs = np.fft.rfftfreq(len(amp[:, peak_sub]), d=1.0 / self.fs)
        # Dominant frequency in motion band
        motion_mask = (freqs >= 0.1) & (freqs <= 3.0)
        if motion_mask.any():
            dom_freq = float(freqs[motion_mask][np.argmax(fft_vals[motion_mask])])
        else:
            dom_freq = 0.0

        # 5. Overall motion score
        motion_score = float(np.mean(amp_var))

        return {
            "amp_var": amp_var.tolist(),
            "phase_var": phase_var.tolist(),
            "amp_mean": amp_mean.tolist(),
            "diff_energy": diff_energy.tolist(),
            "motion_score": round(motion_score, 5),
            "dominant_freq": round(dom_freq, 3),
            "has_motion": motion_score > 0.005,
            "peak_subcarrier": peak_sub,
        }



# ─── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import random

    extractor = CSIFeatureExtractor()
    features = extractor.get_features()

    print(f"Motion score:    {features.get('motion_score'):.5f}")
    print(f"Dominant freq:   {features.get('dominant_freq')} Hz")
    print(f"Has motion:      {features.get('has_motion')}")
    print("\nSignal processing module OK.")
