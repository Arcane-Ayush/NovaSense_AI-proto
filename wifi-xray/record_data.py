import csv
import time
import os
import sys

# ─── Fix Python Path for Subfolders ───
# This tells Python it is allowed to look inside the backend and ml folders
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

# Corrected imports pointing to the right folders!
from backend.esp32_reader import start_esp32_reader, get_latest_csi
from ml.signal_processing import CSIFeatureExtractor

def record_training_data():
    print("=== NovaSense Dataset Recorder ===")
    print("Classes:")
    print("  0: 0_people (Empty Room)")
    print("  1: 1_person")
    print("  2: 2_people")
    print("  3: 3_people")
    print("  4: 4plus_people")
    
    choice = input("\nEnter the number of the class you want to record (0-4): ").strip()
    class_map = {
        "0": "0_people", "1": "1_person", "2": "2_people", 
        "3": "3_people", "4": "4plus_people"
    }
    
    if choice not in class_map:
        print("Invalid choice. Exiting.")
        return
        
    CURRENT_LABEL = class_map[choice]
    
    # ─── Ask for recording duration ───
    dur_input = input("How many seconds to record? (Default: 60): ").strip()
    duration = int(dur_input) if dur_input.isdigit() else 60

    start_esp32_reader()
    extractor = CSIFeatureExtractor()
    
    filename = f"dataset_{CURRENT_LABEL}.csv"
    with open(filename, mode="w", newline="") as file:
        writer = csv.writer(file)
        # Write headers
        writer.writerow(["label", "motion_score", "dominant_freq"] + [f"amp_var_{i}" for i in range(52)])
        
        print(f"\nRecording {CURRENT_LABEL} into {filename} in 3 seconds. Get in position!")
        time.sleep(3)
        print(f"Recording for {duration} seconds...")
        
        start_time = time.time()
        samples_recorded = 0
        
        while (time.time() - start_time) < duration:
            raw = get_latest_csi()
            if raw:
                extractor.push(raw["amplitude"], raw["phase"])
                features = extractor.get_features()
                
                if features:
                    # Flatten the features for the CSV
                    row = [
                        CURRENT_LABEL, 
                        features["motion_score"], 
                        features["dominant_freq"]
                    ] + features["amp_var"]
                    writer.writerow(row)
                    samples_recorded += 1
                    
            # Print progress every second
            elapsed = time.time() - start_time
            sys.stdout.write(f"\rTime left: {max(0, duration - elapsed):.1f}s | Samples: {samples_recorded}")
            sys.stdout.flush()
            
            time.sleep(0.05) # ~20Hz polling
            
    print("Recording complete!")

if __name__ == "__main__":
    record_training_data()