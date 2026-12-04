
import numpy as np
import matplotlib.pyplot as plt

from app.core.audio_loader import load_audio
from app.core.preprocessing import preprocess_audio


audio = load_audio("samples/test.mp4")

original = audio["waveform"]
sr = audio["sample_rate"]

processed = preprocess_audio(original, sr)

cleaned = processed["waveform"]

print("Original duration:",
      processed["original_duration"])

print("Processed duration:",
      processed["processed_duration"])

print("Removed duration:",
      processed["removed_duration"])

print("Original peak:",
      np.max(np.abs(original)))

print("Processed peak:",
      np.max(np.abs(cleaned)))

print("Start time:",
      processed["start_time"])

print("End time:",
      processed["end_time"])


# Generate time axes
original_time = np.arange(len(original)) / sr

processed_time = (
    np.arange(len(cleaned)) / sr
    + processed["start_time"]
)


# Compare both signals
plt.figure(figsize=(12, 7))

plt.subplot(2, 1, 1)
plt.plot(original_time, original)
plt.title("Original Audio")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.ylim(-1.05, 1.05)
plt.xlim(0, audio["duration"])
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(processed_time, cleaned)
plt.title("Preprocessed Audio")
plt.xlabel("Original recording time (seconds)")
plt.ylabel("Amplitude")
plt.ylim(-1.05, 1.05)
plt.xlim(0, audio["duration"])
plt.grid(True)

plt.tight_layout()
plt.show()
