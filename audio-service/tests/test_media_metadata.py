
import tempfile

from pathlib import Path

import numpy as np
import soundfile as sf

from app.core.media_metadata import (
    extract_media_metadata,
    optional_float,
    optional_int
)


def expect_error(error_type, operation):

    try:

        operation()

    except error_type:

        return

    raise AssertionError(
        f"Expected {error_type.__name__}"
    )


def main():

    passed = 0

    def success(message):

        nonlocal passed

        passed += 1

        print(f"PASS: {message}")

    with tempfile.TemporaryDirectory() as temp:

        directory = Path(temp)

        # Generate stereo audio at 48 kHz.

        sample_rate = 48000

        duration = 2.0

        t = np.arange(
            int(sample_rate * duration)
        ) / sample_rate

        left = 0.3 * np.sin(
            2 * np.pi * 196 * t
        )

        right = 0.3 * np.sin(
            2 * np.pi * 220 * t
        )

        stereo = np.column_stack(
            [left, right]
        )

        stereo_path = directory / "stereo.wav"

        sf.write(
            stereo_path,
            stereo,
            sample_rate,
            subtype="PCM_16"
        )

        metadata = extract_media_metadata(
            stereo_path
        )

        # TEST 1

        assert metadata["sample_rate"] == 48000

        success("Original sample rate")

        # TEST 2

        assert metadata["channels"] == 2

        success("Stereo channel detection")

        # TEST 3

        assert abs(
            metadata["duration"] - 2.0
        ) < 0.05

        success("Media duration extraction")

        # TEST 4

        assert metadata["codec"] == "pcm_s16le"

        success("Audio codec identification")

        # TEST 5

        assert metadata["format"] == "wav"

        success("Container identification")

        # TEST 6

        assert metadata["size_bytes"] == (
            stereo_path.stat().st_size
        )

        success("Physical file size")

        # TEST 7

        assert metadata["audio_bitrate"] == (
            48000 * 2 * 16
        )

        success("PCM bitrate extraction")

        # TEST 8: Mono recording

        mono_path = directory / "mono.wav"

        sf.write(
            mono_path,
            left,
            sample_rate,
            subtype="PCM_16"
        )

        mono = extract_media_metadata(
            mono_path
        )

        assert mono["channels"] == 1

        success("Mono channel detection")

        # TEST 9: FLAC

        flac_path = directory / "test.flac"

        sf.write(
            flac_path,
            stereo,
            sample_rate,
            format="FLAC"
        )

        flac = extract_media_metadata(
            flac_path
        )

        assert flac["codec"] == "flac"

        assert flac["channels"] == 2

        success("FLAC metadata extraction")

        # TEST 10: Missing file

        expect_error(
            FileNotFoundError,
            lambda: extract_media_metadata(
                directory / "missing.wav"
            )
        )

        success("Missing file handling")

        # TEST 11: Invalid media

        invalid_path = directory / "fake.wav"

        invalid_path.write_bytes(
            b"This is not audio."
        )

        expect_error(
            ValueError,
            lambda: extract_media_metadata(
                invalid_path
            )
        )

        success("Invalid media rejection")

        # TEST 12: Empty file

        empty_path = directory / "empty.wav"

        empty_path.touch()

        expect_error(
            ValueError,
            lambda: extract_media_metadata(
                empty_path
            )
        )

        success("Empty media rejection")

        # TEST 13: Missing numeric metadata

        assert optional_float("N/A") is None
        assert optional_float(None) is None
        assert optional_float("nan") is None
        assert optional_float("inf") is None

        assert optional_int("N/A") is None
        assert optional_int(None) is None
        assert optional_int("-1") is None

        success("Defensive metadata parsing")

        print("\nExtracted stereo metadata:")

        for key, value in metadata.items():

            print(f"{key}: {value}")

    print("\n" + "=" * 50)

    print(
        f"Media metadata tests passed: {passed}/13"
    )

    print("=" * 50)


if __name__ == "__main__":

    main()
