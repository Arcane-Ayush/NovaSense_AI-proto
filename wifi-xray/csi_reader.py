import serial
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

# --- CONFIGURATION (ESP32-C6 on Linux) ---
COM_PORT    = '/dev/ttyACM0'   # ESP32-C6 uses USB-JTAG → ttyACM0
BAUD_RATE   = 921600            # ESP-CSI default baud
SUBCARRIERS = 52                # ESP32-C6 HT20 = 52 subcarriers

# --- SECURITY AI SETTINGS ---
# Measuring the *CHANGE* between frames (delta detection).
# Will auto-calibrate from first 60 frames of empty room.
ALARM_THRESHOLD = 15.0           # overwritten by auto-calibration below
CALIBRATION_FRAMES = 60
_calib_buffer = []
baseline_wave = None
noise_threshold = 0.0

# --- SETUP THE RADAR GRAPH UI ---
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(10, 6))
fig.canvas.manager.set_window_title('NovaSense Security System')

ax.set_title("NovaSense Wi-Fi X-Ray Radar", fontsize=16, color='cyan', pad=30)
ax.set_xlabel("Wi-Fi Subcarrier Index (Frequencies)", color='lightgrey')
ax.set_ylabel("Wave Amplitude Difference (Scaled)", color='lightgrey')
ax.set_ylim(0, 60) # Increased upper bound to fit taller spikes
ax.grid(True, color='#333333', linestyle='--')

line, = ax.plot(np.zeros(SUBCARRIERS), color='#39ff14', linewidth=2)
ax.set_xlim(0, SUBCARRIERS)

security_status = ax.text(SUBCARRIERS/2, 50, "SYSTEM ARMED", 
                         fontsize=24, color='white', 
                         ha='center', va='center', weight='bold')

try:
    print(f"Connecting to ESP32 on {COM_PORT}...")
    esp32 = serial.Serial(COM_PORT, BAUD_RATE, timeout=0.05) 
    print("NovaSense Security System Online.\n")
except serial.SerialException:
    print(f"\n[ERROR] Could not open {COM_PORT}.")
    exit()

# We need to remember the last wave to compare it to the new one!
previous_wave = None 

def update_graph(frame):
    global previous_wave
    latest_wave = None
    
    while esp32.in_waiting > 0:
        try:
            raw_line = esp32.readline().decode('utf-8', errors='ignore').strip()
            
            if raw_line and raw_line.startswith("CSI_DATA"):
                parts = raw_line.split(',"[')
                if len(parts) == 2:
                    wave_string = parts[1].replace(']"', '')
                    raw_vals = [int(x) for x in wave_string.split(',')]
                    # ESP32 outputs pairs of [imaginary, real]
                    amp_vals = []
                    for i in range(len(raw_vals) // 2):
                        imag = raw_vals[i * 2]
                        real = raw_vals[i * 2 + 1]
                        # True amplitude is the Pythagorean magnitude
                        amp_vals.append(np.sqrt(imag**2 + real**2))
                    latest_wave = np.array(amp_vals)
        except Exception:
            pass 
            
    if latest_wave is not None:
        if len(latest_wave) != len(line.get_xdata()):
            line.set_xdata(np.arange(len(latest_wave)))
            ax.set_xlim(0, len(latest_wave))
            
        global baseline_wave, noise_threshold, ALARM_THRESHOLD
        
        # --- CALIBRATION PHASE ---
        if len(_calib_buffer) < CALIBRATION_FRAMES:
            _calib_buffer.append(latest_wave)
            security_status.set_text(f"CALIBRATING... Please stand clear ({len(_calib_buffer)}/{CALIBRATION_FRAMES})")
            security_status.set_color("yellow")
            return line, security_status
            
        elif baseline_wave is None:
            # Calculate the static environment baseline and natural noise
            baseline_wave = np.mean(_calib_buffer, axis=0)
            
            # The baseline noise is the average deviation from the mean
            avg_noise = np.mean(np.std(_calib_buffer, axis=0))
            # Set a dynamic threshold based on the scaled visual wave we will create later
            ALARM_THRESHOLD = max(15.0, avg_noise * 20.0) 
            print(f"Calibration complete! Natural noise floor: {avg_noise:.2f}, Threshold: {ALARM_THRESHOLD:.2f}")

        # --- THE TRUE DELTA DETECTION LOGIC ---
        # Instead of frame-to-frame (which is chaotic), compare to the empty room baseline
        wave_difference = np.abs(latest_wave - baseline_wave)
        
        # Apply a simple moving average smoothing to the wave graph to make it flat
        if previous_wave is not None:
            wave_difference = 0.7 * wave_difference + 0.3 * previous_wave
        
        # Scale up the visual wave by 3.5x so the spikes look dramatic and huge on the screen!
        visual_wave = wave_difference * 3.5
        line.set_ydata(visual_wave)
        
        # Calculate the score based on the HUGE visual wave so the math matches what you see
        movement_score = np.mean(visual_wave)
        
        if movement_score > ALARM_THRESHOLD:
            security_status.set_text(f"⚠️ MOVEMENT DETECTED (Score: {movement_score:.1f}) ⚠️")
            security_status.set_color("red")
            line.set_color("red")
            ax.spines['bottom'].set_color('red')
            ax.spines['top'].set_color('red')
            ax.spines['right'].set_color('red')
            ax.spines['left'].set_color('red')
        else:
            security_status.set_text(f"ROOM EMPTY (Score: {movement_score:.1f} / {ALARM_THRESHOLD:.1f})")
            security_status.set_color("#39ff14") 
            line.set_color("#39ff14")
            ax.spines['bottom'].set_color('white')
            ax.spines['top'].set_color('white')
            ax.spines['right'].set_color('white')
            ax.spines['left'].set_color('white')
        
        # Save the current smoothed wave
        previous_wave = wave_difference
            
    return line, security_status

ani = animation.FuncAnimation(fig, update_graph, interval=50, blit=False, cache_frame_data=False)

try:
    plt.show() 
except KeyboardInterrupt:
    print("\nSystem Disarmed.")
finally:
    if esp32.is_open:
        esp32.close()
