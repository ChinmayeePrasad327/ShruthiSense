from pathlib import Path

import numpy as np
import soundfile as sf


ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    ROOT / "samples"
    / "controlled"
    / "accompaniment.wav"
)

SAMPLE_RATE = 44100
DURATION = 20
TONIC = 194.0


def generate_drone(frequency, t):

    signal = np.zeros_like(t)

    # Generate harmonic components
    for harmonic in range(1, 9):

        amplitude = 1 / harmonic ** 1.5

        signal += amplitude * np.sin(
            2 * np.pi * frequency * harmonic * t
        )

    return signal


def main():

    t = np.arange(
        int(SAMPLE_RATE * DURATION)
    ) / SAMPLE_RATE

    # Tambura-inspired tuning
    frequencies = [
        TONIC * 1.5,  # Pa
        TONIC,        # Sa
        TONIC,        # Sa
        TONIC / 2     # Lower Sa
    ]

    accompaniment = np.zeros_like(t)

    # Repeated string plucking
    pluck_interval = 1.2
    decay = 0.9

    for i, start in enumerate(
        np.arange(0, DURATION, pluck_interval)
    ):

        frequency = frequencies[
            i % len(frequencies)
        ]

        start_sample = int(
            start * SAMPLE_RATE
        )

        local_t = t[:len(t) - start_sample]

        # Smooth attack and exponential decay
        envelope = (
            (1 - np.exp(-local_t / 0.01))
            * np.exp(-local_t / decay)
        )

        string = (
            generate_drone(frequency, local_t)
            * envelope
        )

        accompaniment[start_sample:] += string

    # Peak normalization
    peak = np.max(np.abs(accompaniment))

    accompaniment = (
        0.8 * accompaniment / peak
    )

    # Stereo conversion
    stereo = np.column_stack([
        accompaniment,
        accompaniment
    ])

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    sf.write(
        OUTPUT_PATH,
        stereo,
        SAMPLE_RATE,
        subtype="FLOAT"
    )

    print("Synthetic accompaniment generated!")
    print("Tonic:", TONIC, "Hz")
    print("Duration:", DURATION, "seconds")
    print("Sample rate:", SAMPLE_RATE)
    print("String frequencies:", frequencies)
    print("Shape:", stereo.shape)
    print("Peak:", np.max(np.abs(stereo)))
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()