
import argparse

from app.core.audio_loader import load_audio

from app.core.preprocessing import (
    preprocess_audio
)

from app.core.pitch_detector import (
    detect_pitch
)

from app.services.music_service import (
    MusicService
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("audio_path")

    parser.add_argument(
        "--tonic",
        type=float,
        required=True
    )

    parser.add_argument(
        "--raga",
        default=None
    )

    args = parser.parse_args()

    audio = load_audio(args.audio_path)

    processed = preprocess_audio(
        audio["waveform"],
        audio["sample_rate"]
    )

    pitch = detect_pitch(
        processed["waveform"],
        processed["sample_rate"],
        fmin=100,
        fmax=800,
        start_time=processed["start_time"]
    )

    service = MusicService()

    result = service.analyze(
        frequencies=pitch["frequencies"],
        timestamps=pitch["timestamps"],
        tonic=args.tonic,
        target_raga=args.raga
    )

    print("\n----- Musical Intelligence -----")

    print("Mode:", result["mode"])
    print("Tonic:", result["tonic"])

    conservative = (
        result["conservative_analysis"]
    )

    melodic = result["melodic_analysis"]

    print(
        "Conservative coverage:",
        round(
            conservative["stable_coverage"] * 100,
            2
        )
    )

    print(
        "Melodic coverage:",
        round(
            melodic["stable_coverage"] * 100,
            2
        )
    )

    print("\n----- Scale Compatibility -----")

    scale = result["scale_analysis"]

    for rank, item in enumerate(
        scale["predictions"][:5],
        start=1
    ):

        print(
            f"{rank}. {item['raga']} | "
            f"{item['compatibility'] * 100:.2f}%"
        )

    sequence = result["sequence_analysis"]

    if (
        sequence is not None
        and sequence["status"] == "success"
    ):

        print("\n----- Practice Feedback -----")

        print("Target:", sequence["raga"])

        print(
            "Expected sequence:",
            sequence["expected_sequence"]
        )

        print(
            "Observed sequence:",
            sequence["observed_sequence"]
        )

        print(
            "Sequence similarity:",
            round(
                sequence["similarity"] * 100,
                2
            )
        )

        print(
            "Alignment operations:",
            sequence["operation_counts"]
        )

    print("\n----- Warnings -----")

    for warning in result["warnings"]:

        print("-", warning)


if __name__ == "__main__":
    main()
