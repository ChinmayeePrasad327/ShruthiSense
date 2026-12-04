
import numpy as np

from app.core.pitch_detector import detect_pitch


sr = 22050
duration = 3
frequency = 196.0

time = np.arange(int(sr * duration)) / sr

# Reproducible random noise
rng = np.random.default_rng(42)


# 1. Pure sine wave
pure = np.sin(
    2 * np.pi * frequency * time
)


# 2. Signal containing harmonics
harmonic = (
    np.sin(2 * np.pi * frequency * time)
    + 0.5 * np.sin(2 * np.pi * 2 * frequency * time)
    + 0.3 * np.sin(2 * np.pi * 3 * frequency * time)
    + 0.2 * np.sin(2 * np.pi * 4 * frequency * time)
)


# 3. Weak fundamental, strong harmonics
weak_fundamental = (
    0.1 * np.sin(2 * np.pi * frequency * time)
    + np.sin(2 * np.pi * 2 * frequency * time)
    + 0.6 * np.sin(2 * np.pi * 3 * frequency * time)
)


# 4. Add different levels of noise
def add_noise(signal, snr_db):

    signal_power = np.mean(signal ** 2)

    noise_power = signal_power / (
        10 ** (snr_db / 10)
    )

    noise = rng.normal(
        0,
        np.sqrt(noise_power),
        len(signal)
    )

    return signal + noise


tests = {
    "Pure sine wave": pure,
    "Harmonic signal": harmonic,
    "Weak fundamental": weak_fundamental,
    "Noise - 20 dB SNR": add_noise(harmonic, 20),
    "Noise - 10 dB SNR": add_noise(harmonic, 10),
    "Noise - 0 dB SNR": add_noise(harmonic, 0)
}


print("\n----- Pitch Robustness Test -----")

for name, waveform in tests.items():

    # Normalize amplitude
    waveform = waveform / np.max(
        np.abs(waveform)
    )

    waveform = waveform.astype(np.float32)

    result = detect_pitch(waveform, sr)

    detected = result["statistics"]["median_pitch"]

    print(f"\nTest: {name}")

    print(
        f"Voiced percentage: "
        f"{result['voiced_percentage']:.2f}%"
    )

    if detected is None:

        print("Pitch not detected")
        print("Result: FAIL")
        continue

    error_cents = 1200 * np.log2(
        detected / frequency
    )

    print(f"Expected: {frequency:.2f} Hz")
    print(f"Detected: {detected:.2f} Hz")
    print(f"Error: {error_cents:.2f} cents")

    if (
        abs(error_cents) <= 10
        and result["voiced_percentage"] >= 90
    ):
        print("Result: PASS")
    else:
        print("Result: FAIL")
