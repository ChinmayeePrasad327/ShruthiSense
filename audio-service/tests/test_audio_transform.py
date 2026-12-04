
import numpy as np

from app.core.audio_transform import (
    shift_pitch,
    stretch_time,
    transform_audio
)


SAMPLE_RATE = 22050
FREQUENCY = 194.0
DURATION = 3.0


def generate_signal():

    t = np.arange(
        int(SAMPLE_RATE * DURATION)
    ) / SAMPLE_RATE

    return (
        0.5 * np.sin(
            2 * np.pi * FREQUENCY * t
        )
    ).astype(np.float32)


def dominant_frequency(signal):

    signal = np.asarray(signal)

    # Exclude boundary artifacts.

    start = len(signal) // 4
    end = 3 * len(signal) // 4

    signal = signal[start:end]

    windowed = (
        signal * np.hanning(len(signal))
    )

    n_fft = 8 * len(windowed)

    spectrum = np.abs(
        np.fft.rfft(
            windowed,
            n=n_fft
        )
    )

    frequencies = np.fft.rfftfreq(
        n_fft,
        d=1 / SAMPLE_RATE
    )

    return float(
        frequencies[np.argmax(spectrum)]
    )


def cents_error(actual, expected):

    return float(
        1200 * np.log2(
            actual / expected
        )
    )


def main():

    signal = generate_signal()

    # Test 1: Identity pitch shift

    result = shift_pitch(
        signal, SAMPLE_RATE, 0
    )

    assert np.array_equal(
        signal, result
    )

    print("PASS: Identity pitch shift")

    # Test 2: Identity tempo

    result = stretch_time(
        signal, SAMPLE_RATE, 1
    )

    assert np.array_equal(
        signal, result
    )

    print("PASS: Identity tempo")

    # Test 3: Pitch shifting

    for semitones in [-5, -2, 2, 5, 12]:

        result = shift_pitch(
            signal,
            SAMPLE_RATE,
            semitones
        )

        expected = FREQUENCY * (
            2 ** (semitones / 12)
        )

        actual = dominant_frequency(result)

        error = cents_error(
            actual, expected
        )

        assert len(result) == len(signal)

        assert abs(error) < 15

        print(
            f"PASS: Pitch shift {semitones:+} "
            f"semitones | "
            f"Expected={expected:.2f} Hz | "
            f"Actual={actual:.2f} Hz | "
            f"Error={error:.2f} cents"
        )

    # Test 4: Fractional semitone shift

    result = shift_pitch(
        signal,
        SAMPLE_RATE,
        0.5
    )

    expected = FREQUENCY * (
        2 ** (0.5 / 12)
    )

    actual = dominant_frequency(result)

    assert abs(
        cents_error(actual, expected)
    ) < 15

    print("PASS: Fractional pitch shift")

    # Test 5: Time stretching

    for rate in [0.5, 0.75, 1.5, 2.0]:

        result = stretch_time(
            signal,
            SAMPLE_RATE,
            rate
        )

        expected_length = round(
            len(signal) / rate
        )

        actual_frequency = (
            dominant_frequency(result)
        )

        error = cents_error(
            actual_frequency,
            FREQUENCY
        )

        assert abs(
            len(result) - expected_length
        ) <= 1

        assert abs(error) < 15

        print(
            f"PASS: Tempo {rate}x | "
            f"Duration="
            f"{len(result)/SAMPLE_RATE:.3f}s | "
            f"Frequency="
            f"{actual_frequency:.2f} Hz | "
            f"Error={error:.2f} cents"
        )

    # Test 6: Combined transformation

    result = transform_audio(
        signal,
        SAMPLE_RATE,
        semitones=3,
        tempo=0.75
    )

    expected_frequency = FREQUENCY * (
        2 ** (3 / 12)
    )

    actual_frequency = dominant_frequency(
        result["waveform"]
    )

    assert abs(
        cents_error(
            actual_frequency,
            expected_frequency
        )
    ) < 15

    assert abs(
        result["transformed_duration"] - 4.0
    ) < 1 / SAMPLE_RATE

    print("PASS: Combined transformation")

    # Test 7: Stereo processing

    stereo = np.column_stack([
        signal,
        0.5 * signal
    ])

    result = transform_audio(
        stereo,
        SAMPLE_RATE,
        semitones=2,
        tempo=1.5
    )

    assert result["channels"] == 2

    assert result["waveform"].shape == (
        round(len(signal) / 1.5),
        2
    )

    print("PASS: Stereo transformation")

    # Test 8: Invalid parameters

    invalid_cases = [
        {"semitones": 20},
        {"semitones": -20},
        {"tempo": 0},
        {"tempo": -1},
        {"tempo": 3},
        {"tempo": np.nan}
    ]

    for params in invalid_cases:

        try:
            transform_audio(
                signal,
                SAMPLE_RATE,
                **params
            )

        except ValueError:
            continue

        raise AssertionError(
            f"Invalid parameters accepted: {params}"
        )

    print("PASS: Parameter validation")

    # Test 9: Clipping prevention

    result = transform_audio(
        signal * 4,
        SAMPLE_RATE
    )

    assert result["output_peak"] <= 1.0

    assert result["applied_gain"] < 1.0

    print("PASS: Clipping prevention")

    # Test 10: Finite output

    assert np.isfinite(
        result["waveform"]
    ).all()

    print("PASS: Finite output")

    print("\nAll transformation tests passed.")


if __name__ == "__main__":
    main()
