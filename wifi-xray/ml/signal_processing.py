"""
WiFi CSI Signal Processing Module
===================================
Converts raw CSI amplitude/phase arrays into motion features.
Used by server.py between raw data collection and the ML model.

Install: pip install numpy scipy
"""

import numpy as np
from collections import deque
from scipy.signal import butter, filtfilt
import math


# ─── Butterworth bandpass filter ─────────────────────────────────────────────
def bandpass_filter(data: list, lowcut=0.1, highcut=3.0, fs=20.0, order=3):
    """
    Filter CSI amplitude to the human motion frequency range.
    Humans move at 0.1 - 3 Hz (walking ~1Hz, breathing ~0.3Hz, waving ~2Hz).
    Removes static multipath (DC) and high-frequency electronic noise.

    Args:
        data:    1D array of CSI amplitude values over time
        lowcut:  Lower frequency bound (Hz)
        highcut: Upper frequency bound (Hz)
        fs:      Sampling rate (Hz) — ESP32 CSI is ~20Hz
        order:   Filter order (higher = sharper cutoff)

    Returns:
        Filtered array of same length
    """
    nyq = fs / 2.0
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    if len(data) < (order * 3 + 1):
        return data  # not enough samples yet
    return filtfilt(b, a, data).tolist()


# ─── PCA-based noise reduction ────────────────────────────────────────────────
def pca_denoise(csi_matrix: np.ndarray, n_components=5):
    """
    Reduce noise in CSI data using PCA.
    The first N principal components capture human motion,
    the rest are noise. We reconstruct from only those N components.

    Args:
        csi_matrix: shape (T, 56) — T timesteps × 56 subcarriers
        n_components: how many PCA components to keep

    Returns:
        Denoised matrix of same shape
    """
    if csi_matrix.shape[0] < n_components + 1:
        return csi_matrix

    mean = csi_matrix.mean(axis=0)
    centered = csi_matrix - mean
    U, S, Vt = np.linalg.svd(centered, full_matrices=False)
    # Keep only top N components
    U_r = U[:, :n_components]
    S_r = np.diag(S[:n_components])
    Vt_r = Vt[:n_components, :]
    reconstructed = U_r @ S_r @ Vt_r + mean
    return reconstructed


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


# ─── Direction estimator ─────────────────────────────────────────────────────
class DirectionEstimator:
    """
    Estimates whether a person is moving left or right based on
    which side of the subcarrier spectrum is most disturbed.
    Lower subcarriers are biased toward one antenna orientation.
    """

    def __init__(self):
        self.history = deque(maxlen=20)

    def update(self, amp_var: list) -> str:
        """Returns 'left', 'right', or 'stationary'."""
        left_energy = sum(amp_var[:26])
        right_energy = sum(amp_var[26:])
        ratio = left_energy / (right_energy + 1e-9)
        self.history.append(ratio)
        mean_ratio = sum(self.history) / len(self.history)

        if sum(amp_var) < 0.1:
            return "stationary"
        elif mean_ratio > 1.15:
            return "left"
        elif mean_ratio < 0.87:
            return "right"
        else:
            return "center"


# ─── Activity classifier ──────────────────────────────────────────────────────
def classify_activity(features: dict) -> str:
    """
    Rule-based activity classifier from CSI features.
    Replace this with your trained ML model for better accuracy.

    Thresholds are empirically tuned — adjust after calibration.
    """
    if not features:
        return "unknown"

    score = features.get("motion_score", 0)
    freq  = features.get("dominant_freq", 0)

    if score < 0.003:
        return "standing"
    elif freq < 0.5:
        return "sitting"
    elif 0.5 <= freq < 1.2:
        return "walking"
    elif 1.2 <= freq < 2.5:
        return "waving"
    else:
        return "running"


# ─── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import random

    extractor = CSIFeatureExtractor()
    direction_est = DirectionEstimator()

    print("Simulating 100 CSI samples...")
    for i in range(100):
        amp = [random.gauss(0.5 + 0.1 * math.sin(i * 0.3 + j * 0.1), 0.02) for j in range(56)]
        phase = [random.gauss(0, 0.1) for _ in range(56)]
        extractor.push(amp, phase)

    features = extractor.get_features()
    activity = classify_activity(features)
    direction = direction_est.update(features.get("amp_var", [0]*56))

    print(f"Motion score:    {features.get('motion_score'):.5f}")
    print(f"Dominant freq:   {features.get('dominant_freq')} Hz")
    print(f"Detected action: {activity}")
    print(f"Direction:       {direction}")
    print(f"Has motion:      {features.get('has_motion')}")
    print("\nSignal processing module OK.")
