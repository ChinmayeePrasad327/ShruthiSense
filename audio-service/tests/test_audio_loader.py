
import numpy as np
import matplotlib.pyplot as plt

from app.core.audio_loader import load_audio

audio = load_audio("samples/test.mp4")

waveform = audio["waveform"]
sr = audio["sample_rate"]

print("Sample rate:", sr)
print("Duration:", audio["duration"])
print("Total samples:", audio["total_samples"])

print("Minimum amplitude:", np.min(waveform))
print("Maximum amplitude:", np.max(waveform))
print("Non-zero samples:", np.count_nonzero(waveform))

# Generate time values for every sample
time = np.arange(len(waveform)) / sr

# Plot the waveform
plt.figure(figsize=(12, 4))
plt.plot(time, waveform)
plt.title("ShrutiSense - Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.tight_layout()
plt.show()
