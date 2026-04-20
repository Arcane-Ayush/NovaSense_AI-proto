import csv
import numpy as np
import math
import random

# Number of samples to generate per action (~50 seconds of data at 20Hz)
NUM_SAMPLES = 1000 
SUBCARRIERS = 56

def generate_synthetic_csi():
    actions = {
        "waving": {"base_freq": 2.0, "noise_level": 0.05, "variance_mult": 0.8},
        "walking": {"base_freq": 1.0, "noise_level": 0.08, "variance_mult": 1.5},
        "sitting": {"base_freq": 0.3, "noise_level": 0.02, "variance_mult": 0.1},
        "empty": {"base_freq": 0.0, "noise_level": 0.01, "variance_mult": 0.01}
    }

    for action, profile in actions.items():
        filename = f"dataset_{action}.csv"
        print(f"Generating synthetic data for: {action.upper()}...")
        
        with open(filename, mode="w", newline="") as file:
            writer = csv.writer(file)
            # Write CSV Headers
            writer.writerow(["label", "motion_score", "dominant_freq"] + [f"amp_var_{i}" for i in range(SUBCARRIERS)])
            
            for t in range(NUM_SAMPLES):
                time_sec = t / 20.0 # Simulating 20Hz sampling rate
                
                # Simulate dominant frequency
                freq = profile["base_freq"] + random.gauss(0, 0.1) if profile["base_freq"] > 0 else 0
                
                # Simulate variance across 56 subcarriers
                amp_vars = []
                for sub_idx in range(SUBCARRIERS):
                    # Create a wave pattern across subcarriers (simulating spatial multipath)
                    spatial_wave = math.sin(sub_idx * 0.2 + time_sec * freq) 
                    
                    # Add random noise based on the action type
                    noise = random.gauss(0, profile["noise_level"])
                    
                    # Calculate final simulated variance for this subcarrier
                    variance = abs(spatial_wave * profile["variance_mult"] + noise)
                    amp_vars.append(round(variance, 5))
                
                # Simulate overall motion score
                motion_score = round(np.mean(amp_vars), 5)
                
                # Write row to CSV
                row = [action, motion_score, round(freq, 3)] + amp_vars
                writer.writerow(row)
                
        print(f"Saved {NUM_SAMPLES} samples to {filename}")

if __name__ == "__main__":
    print("Initializing WiFi X-Ray Synthetic Data Engine...")
    generate_synthetic_csi()
    print("\nDataset generation complete. Ready for ML training!")