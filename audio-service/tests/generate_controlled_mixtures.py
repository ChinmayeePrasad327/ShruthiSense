
from pathlib import Path
import json

import numpy as np
import soundfile as sf
import librosa


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent

SAMPLE_RATE = 44100
RATIOS_DB = [10, 0, -5]

VOCAL_PATH = (
    PROJECT_ROOT
    / "storage"
    / "separations"
    / "0286309bdbc24ee2af96a6f670bf8bf6"
    / "input.wav"
)

ACCOMPANIMENT_PATH = (
    ROOT / "samples"
    / "controlled"
    / "accompaniment.wav"
)

OUTPUT_DIR = (
    ROOT / "samples"
    / "controlled"
    / "mixtures"
)


def rms(signal):
    return float(np.sqrt(np.mean(signal ** 2)))


def load_stereo(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    audio, _ = librosa.load(
        str(path),
        sr=SAMPLE_RATE,
        mono=False
    )

    if audio.ndim == 1:
        audio = np.stack([audio, audio])

    if audio.shape[0] != 2:
        raise ValueError("Expected mono or stereo audio.")

    audio = audio.T.astype(np.float64)

    if not np.isfinite(audio).all():
        raise ValueError("Invalid audio values.")

    return audio


def main():

    print("Loading reference signals...")

    vocals = load_stereo(VOCAL_PATH)
    accompaniment = load_stereo(ACCOMPANIMENT_PATH)

    length = len(vocals)

    if len(accompaniment) < length:
        raise ValueError("Accompaniment is too short.")

    accompaniment = accompaniment[:length]

    vocal_rms = rms(vocals)
    accompaniment_rms = rms(accompaniment)

    if min(vocal_rms, accompaniment_rms) < 1e-8:
        raise ValueError("Silent reference signal.")

    print("Vocal duration:", length / SAMPLE_RATE)
    print("Vocal RMS:", vocal_rms)
    print("Accompaniment RMS:", accompaniment_rms)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = []

    for ratio_db in RATIOS_DB:

        target_ratio = 10 ** (ratio_db / 20)

        gain = vocal_rms / (
            accompaniment_rms * target_ratio
        )

        vocal_reference = vocals.copy()
        accompaniment_reference = accompaniment * gain

        mixture = vocal_reference + accompaniment_reference

        # Shared normalization prevents clipping
        # without changing the mixing ratio.

        peak = max(
            np.max(np.abs(mixture)),
            np.max(np.abs(vocal_reference)),
            np.max(np.abs(accompaniment_reference))
        )

        shared_gain = min(
            1.0,
            0.95 / max(peak, 1e-12)
        )

        vocal_reference *= shared_gain
        accompaniment_reference *= shared_gain
        mixture *= shared_gain

        experiment_dir = (
            OUTPUT_DIR / f"ratio_{ratio_db:+d}db"
        )

        experiment_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        signals = {
            "mixture": mixture,
            "reference_vocals": vocal_reference,
            "reference_accompaniment": accompaniment_reference
        }

        for name, signal in signals.items():

            sf.write(
                experiment_dir / f"{name}.wav",
                signal,
                SAMPLE_RATE,
                subtype="FLOAT"
            )

        actual_ratio = 20 * np.log10(
            rms(vocal_reference)
            / rms(accompaniment_reference)
        )

        residual = rms(
            mixture
            - vocal_reference
            - accompaniment_reference
        )

        assert abs(actual_ratio - ratio_db) < 1e-6
        assert residual < 1e-10

        metadata.append({
            "target_ratio_db": ratio_db,
            "actual_ratio_db": float(actual_ratio),
            "accompaniment_gain": float(gain),
            "shared_gain": float(shared_gain),
            "duration_seconds": length / SAMPLE_RATE,
            "sample_rate": SAMPLE_RATE,
            "reconstruction_residual": residual,
            "directory": str(experiment_dir)
        })

        print(f"\nGenerated {ratio_db:+d} dB mixture")
        print(f"Actual ratio: {actual_ratio:.4f} dB")
        print(f"Residual: {residual:.10f}")

    metadata_path = OUTPUT_DIR / "metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8"
    )

    print("\nAll controlled mixtures generated.")
    print("Saved:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
