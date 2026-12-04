
import numpy as np

from app.core.stem_mixer import mix_stems


def main():

    sr = 22050

    t = np.arange(sr * 2) / sr

    vocals = (
        0.4 * np.sin(2 * np.pi * 194 * t)
    ).astype(np.float32)

    accompaniment = (
        0.3 * np.sin(2 * np.pi * 291 * t)
    ).astype(np.float32)

    # Test 1: Default mixture

    result = mix_stems(
        vocals, accompaniment, sr
    )

    assert np.allclose(
        result["waveform"],
        vocals + accompaniment
    )

    print("PASS: Default mixture")

    # Test 2: Vocal isolation

    result = mix_stems(
        vocals,
        accompaniment,
        sr,
        mute_accompaniment=True
    )

    assert np.allclose(
        result["waveform"],
        vocals
    )

    print("PASS: Vocal isolation")

    # Test 3: Karaoke mode

    result = mix_stems(
        vocals,
        accompaniment,
        sr,
        mute_vocals=True
    )

    assert np.allclose(
        result["waveform"],
        accompaniment
    )

    print("PASS: Karaoke mode")

    # Test 4: Independent gains

    result = mix_stems(
        vocals,
        accompaniment,
        sr,
        vocal_gain=0.5,
        accompaniment_gain=0.25
    )

    expected = (
        0.5 * vocals
        + 0.25 * accompaniment
    )

    assert np.allclose(
        result["waveform"],
        expected
    )

    print("PASS: Independent gain control")

    # Test 5: Both stems muted

    result = mix_stems(
        vocals,
        accompaniment,
        sr,
        mute_vocals=True,
        mute_accompaniment=True
    )

    assert np.all(
        result["waveform"] == 0
    )

    print("PASS: Complete mute")

    # Test 6: Clipping prevention

    loud = np.full(
        sr,
        0.8,
        dtype=np.float32
    )

    result = mix_stems(
        loud,
        loud,
        sr
    )

    assert result["clipping_prevented"]

    assert (
        result["peak_after_safety"] <= 1.0
    )

    assert result["safety_gain"] < 1.0

    print("PASS: Clipping prevention")

    # Test 7: Stereo support

    stereo_vocals = np.column_stack([
        vocals, vocals
    ])

    stereo_accompaniment = np.column_stack([
        accompaniment, accompaniment
    ])

    result = mix_stems(
        stereo_vocals,
        stereo_accompaniment,
        sr
    )

    assert result["channels"] == 2

    assert (
        result["waveform"].shape
        == stereo_vocals.shape
    )

    print("PASS: Stereo mixing")

    # Test 8: Shape mismatch

    try:

        mix_stems(
            vocals,
            accompaniment[:-1],
            sr
        )

    except ValueError:
        print("PASS: Shape validation")

    else:
        raise AssertionError(
            "Mismatched shapes accepted."
        )

    # Test 9: Invalid gains

    for gain in [-1, 2, np.nan, np.inf]:

        try:

            mix_stems(
                vocals,
                accompaniment,
                sr,
                vocal_gain=gain
            )

        except ValueError:
            continue

        raise AssertionError(
            f"Invalid gain accepted: {gain}"
        )

    print("PASS: Gain validation")

    # Test 10: Original arrays unchanged

    original_vocals = vocals.copy()

    original_accompaniment = (
        accompaniment.copy()
    )

    mix_stems(
        vocals,
        accompaniment,
        sr,
        vocal_gain=0.5
    )

    assert np.array_equal(
        vocals,
        original_vocals
    )

    assert np.array_equal(
        accompaniment,
        original_accompaniment
    )

    print("PASS: Non-destructive mixing")

    print("\nAll 10 stem mixer tests passed.")


if __name__ == "__main__":
    main()
