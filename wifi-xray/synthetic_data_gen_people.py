"""
NovaSense — People Count Synthetic Data Generator
===================================================
Generates realistic CSI training data for the people-counting task.

Physics intuition:
  0 people  → near-zero variance, flat waveform (only electronic noise)
  1 person  → single dominant frequency 0.3–1.5 Hz, moderate subcarrier variance
  2 people  → two overlapping frequencies, higher broadband variance,
               cross-subcarrier interference patterns
  3+ people → high broadband variance, multi-frequency chaos, no clear peak

Output (saved in wifi-xray/ root, same as old datasets):
  dataset_0_people.csv
  dataset_1_person.csv
  dataset_2_people.csv
  dataset_3plus_people.csv

Each CSV row:  label, motion_score, dominant_freq, amp_var_0 … amp_var_55
"""

import csv
import math
import random
import numpy as np

NUM_SAMPLES = 1200   # rows per class  (~60 s of data at 20 Hz)
SUBCARRIERS = 52     # ESP32-C6 HT20 = 52 active subcarriers
FS = 20.0            # sampling rate (Hz)

# ── Per-class signal profiles ────────────────────────────────────────────────
PROFILES = {
    "0_people": {
        "freqs": [],               # no human-motion frequencies
        "noise_level": 0.008,      # tiny electronic noise only
        "base_variance": 0.002,
        "spatial_coupling": 0.0,   # no spatial correlation
    },
    "1_person": {
        "freqs": [None],           # one freq, sampled per-sample (0.3–1.5 Hz)
        "noise_level": 0.04,
        "base_variance": 0.05,
        "spatial_coupling": 0.35,
    },
    "2_people": {
        "freqs": [None, None],     # two independent people
        "noise_level": 0.07,
        "base_variance": 0.12,
        "spatial_coupling": 0.55,
    },
    "3_people": {
        "freqs": [None, None, None],
        "noise_level": 0.10,
        "base_variance": 0.18,
        "spatial_coupling": 0.70,
    },
    "4plus_people": {
        "freqs": [None, None, None, None],
        "noise_level": 0.13,
        "base_variance": 0.24,
        "spatial_coupling": 0.85,
    },
}

# ── Per-person frequency bands ───────────────────────────────────────────────
def random_person_freq():
    """
    Draw a plausible human-motion frequency for one person:
      breathing:  0.15–0.4 Hz
      sitting:    0.3–0.6 Hz
      standing:   0.2–0.5 Hz  (micro-movement)
      walking:    0.8–1.5 Hz
      waving:     1.5–2.5 Hz
    """
    bands = [
        (0.15, 0.40),   # breathing / very still
        (0.30, 0.70),   # seated motion
        (0.80, 1.50),   # walking
        (1.50, 2.50),   # waving / gesturing
    ]
    lo, hi = random.choice(bands)
    return random.uniform(lo, hi)


def generate_row(t: int, label: str, profile: dict, person_freqs: list):
    """
    Simulate one CSI measurement frame.
    Returns (label, motion_score, dominant_freq, amp_var_0…55)
    """
    time_sec = t / FS
    amp_vars = []

    for sub_idx in range(SUBCARRIERS):
        val = 0.0

        # Sum contributions from each person
        for pf in person_freqs:
            # Each person disturbs a slightly different part of the spectrum
            # (multipath from different body positions)
            center = (hash((sub_idx, id(pf))) % 28) + 14  # deterministic per person
            dist = abs(sub_idx - center)
            spatial_weight = math.exp(-dist * 0.08)

            # Sinusoidal motion component at person's frequency
            motion = (
                spatial_weight
                * profile["spatial_coupling"]
                * math.sin(2 * math.pi * pf * time_sec + sub_idx * 0.18)
            )
            val += motion

        # Add broadband noise
        val += random.gauss(0, profile["noise_level"])

        # Base environmental variance (multipath reflections)
        val += random.gauss(0, profile["base_variance"])

        amp_vars.append(round(abs(val), 6))

    # Aggregate motion score = mean variance across subcarriers
    motion_score = round(float(np.mean(amp_vars)), 6)

    # Dominant frequency: use the first person's freq if any, else 0
    dominant_freq = round(person_freqs[0], 3) if person_freqs else 0.0

    return [label, motion_score, dominant_freq] + amp_vars


def generate_all():
    print("NovaSense — People Count Synthetic Data Engine")
    print("=" * 50)

    headers = ["label", "motion_score", "dominant_freq"] + [f"amp_var_{i}" for i in range(SUBCARRIERS)]

    for label, profile in PROFILES.items():
        filename = f"dataset_{label}.csv"
        print(f"Generating: {label.upper():20s}  →  {filename}")

        # Assign stable per-sample person frequencies (drift slowly over time)
        n_people = len(profile["freqs"])

        with open(filename, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)

            # Initialise person frequencies (they drift slightly sample-to-sample)
            person_freqs = [random_person_freq() for _ in range(n_people)]

            for t in range(NUM_SAMPLES):
                # Slowly drift each person's frequency (they change activity)
                if t > 0 and t % 100 == 0:
                    person_freqs = [
                        max(0.1, min(2.8, pf + random.gauss(0, 0.05)))
                        for pf in person_freqs
                    ]

                row = generate_row(t, label, profile, person_freqs)
                writer.writerow(row)

        print(f"  ✓ {NUM_SAMPLES} samples written")

    print()
    print("Dataset generation complete!")
    print("Next step → cd ml && python train_model.py")


if __name__ == "__main__":
    generate_all()
