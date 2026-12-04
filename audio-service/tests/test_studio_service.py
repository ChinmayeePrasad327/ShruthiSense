
from pathlib import Path
import json

import pandas as pd
import numpy as np
import soundfile as sf

from app.services.studio_service import (
    StudioService
)

from app.core.serialization import to_json_safe
from app.core.audio_loader import load_audio


ROOT = Path(__file__).resolve().parents[1]

PROJECT_ROOT = ROOT.parent

RESULTS_PATH = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
    / "controlled_separation"
    / "separation_results.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
    / "studio"
)


def find_stems():

    results = pd.read_csv(
        RESULTS_PATH
    )

    row = results[
        results["ratio_db"] == 0
    ].iloc[0]

    job_id = str(row["job_id"])

    stem_dir = (
        PROJECT_ROOT
        / "storage"
        / "separations"
        / job_id
        / "htdemucs"
        / "input"
    )

    vocals = stem_dir / "vocals.wav"

    accompaniment = (
        stem_dir / "no_vocals.wav"
    )

    if not vocals.is_file():
        raise FileNotFoundError(vocals)

    if not accompaniment.is_file():
        raise FileNotFoundError(
            accompaniment
        )

    return vocals, accompaniment


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    vocals, accompaniment = find_stems()

    print("Vocal stem:", vocals)

    print(
        "Accompaniment stem:",
        accompaniment
    )

    service = StudioService()

    experiments = [
        (
            "original_mix",
            {"audio_format": "wav"}
        ),

        (
            "vocals_only",
            {
                "mute_accompaniment": True,
                "audio_format": "wav_float"
            }
        ),

        (
            "karaoke",
            {
                "mute_vocals": True,
                "audio_format": "mp3"
            }
        ),

        (
            "slow_practice",
            {
                "tempo": 0.75,
                "accompaniment_gain": 0.4,
                "audio_format": "wav"
            }
        ),

        (
            "custom_shruti",
            {
                "semitones": 2,
                "tempo": 0.75,
                "accompaniment_gain": 0.5,
                "audio_format": "flac"
            }
        ),

        (
            "silent_mix",
            {
                "mute_vocals": True,
                "mute_accompaniment": True,
                "audio_format": "wav"
            }
        )
    ]

    records = []

    for name, settings in experiments:

        print(f"\nRendering: {name}")

        result = service.render(
            vocals,
            accompaniment,
            **settings
        )

        exported = result["export"]

        path = Path(exported["path"])

        assert path.is_file()

        assert exported["size_bytes"] > 0

        # Decode the actual exported file.

        decoded = load_audio(path)

        assert np.isfinite(
            decoded["waveform"]
        ).all()

        assert abs(
            decoded["duration"]
            - exported["duration"]
        ) < 0.1

        if name == "silent_mix":

            assert np.max(
                np.abs(decoded["waveform"])
            ) < 1e-8

        if exported["format"] != "mp3":

            saved_audio, saved_sr = sf.read(
                path,
                always_2d=True
            )

            assert (
                saved_sr
                == exported["sample_rate"]
            )

            assert (
                saved_audio.shape[1]
                == exported["channels"]
            )

        records.append({
            "experiment": name,
            **result
        })

        print("Format:", exported["format"])

        print(
            "Duration:",
            round(exported["duration"], 3)
        )

        print(
            "Size:",
            round(exported["size_mb"], 3),
            "MB"
        )

        print(
            "Processing time:",
            round(
                result["timings"]["total_seconds"],
                3
            ),
            "seconds"
        )

        print("Saved:", path)

    results_file = (
        OUTPUT_DIR / "studio_results.json"
    )

    results_file.write_text(
        json.dumps(
            to_json_safe(records),
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\nAll 6 studio experiments passed.")

    print("Results:", results_file)


if __name__ == "__main__":
    main()
