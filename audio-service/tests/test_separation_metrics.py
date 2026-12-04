
import numpy as np

from app.core.separation_metrics import (
    si_sdr,
    reconstruction_error,
    pitch_agreement
)


def main():

    sr = 22050

    t = np.arange(sr * 2) / sr

    vocals = np.sin(
        2 * np.pi * 194 * t
    )

    accompaniment = 0.5 * np.sin(
        2 * np.pi * 291 * t
    )

    mixture = vocals + accompaniment

    # Test 1: Perfect estimation

    score = si_sdr(vocals, vocals)

    assert np.isposinf(score)

    print("PASS: Perfect estimation")

    # Test 2: Scale invariance

    score = si_sdr(vocals, 0.5 * vocals)

    assert np.isposinf(score)

    print("PASS: Scale invariance")

    # Test 3: Known mixture ratio

    score = si_sdr(vocals, mixture)

    expected = 20 * np.log10(2)

    assert abs(score - expected) < 1e-6

    print("PASS: Known SI-SDR")
    print("SI-SDR:", score)

    # Test 4: Improved separation

    estimated = vocals + 0.1 * accompaniment

    improvement = (
        si_sdr(vocals, estimated)
        - si_sdr(vocals, mixture)
    )

    assert abs(improvement - 20) < 1e-6

    print("PASS: SI-SDR improvement")
    print("Improvement:", improvement)

    # Test 5: Reconstruction

    result = reconstruction_error(
        mixture,
        vocals,
        accompaniment
    )

    assert result["relative_error"] < 1e-10

    print("PASS: Reconstruction consistency")

    # Test 6: Octave errors

    reference = np.array([
        194, 194, 194, np.nan
    ])

    estimate = np.array([
        194, 388, 97, np.nan
    ])

    result = pitch_agreement(
        reference, estimate
    )

    assert np.isclose(
        result["raw_pitch_accuracy"],
        100 / 3
    )

    assert np.isclose(
        result["raw_chroma_accuracy"],
        100
    )

    print("PASS: Octave error detection")

    # Test 7: Missing voiced frames

    result = pitch_agreement(
        [194, 194, 194],
        [194, np.nan, 194]
    )

    assert np.isclose(
        result["voiced_recall"],
        200 / 3
    )

    print("PASS: Voiced recall")

    # Test 8: False voiced detection

    result = pitch_agreement(
        [194, np.nan, np.nan],
        [194, 194, np.nan]
    )

    assert result["false_voiced_rate"] == 50

    print("PASS: False voiced detection")

    print("\nAll 8 metric tests passed.")


if __name__ == "__main__":
    main()
