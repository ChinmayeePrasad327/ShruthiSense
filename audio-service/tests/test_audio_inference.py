
import argparse
import json

from app.services.raga_service import RagaService


def main():

    parser = argparse.ArgumentParser(
        description="ShrutiSense audio inference"
    )

    parser.add_argument(
        "audio_path",
        type=str
    )

    parser.add_argument(
        "--tonic",
        type=float,
        required=True
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5
    )

    args = parser.parse_args()

    service = RagaService()

    result = service.analyze_audio(
        args.audio_path,
        tonic_frequency=args.tonic,
        top_k=args.top_k
    )

    print("\n----- Audio Information -----")

    for key, value in result["audio"].items():
        print(key, ":", value)

    print("\n----- Pitch Information -----")

    for key, value in result["pitch"].items():
        print(key, ":", value)

    print("\n----- Raga Predictions -----")

    for prediction in result["raga"]["predictions"]:

        print(
            f'{prediction["rank"]}. '
            f'{prediction["raga"]}: '
            f'{prediction["score_percentage"]:.2f}%'
        )

    print("\n----- Feature Diagnostics -----")

    print(
        json.dumps(
            result["raga"]["diagnostics"],
            indent=4,
            ensure_ascii=False
        )
    )

    print("\n----- Processing Times -----")

    for key, value in result["timings"].items():
        print(key, ":", round(value, 3))

    print("\n----- Warnings -----")

    for warning in result["warnings"]:
        print("-", warning)


if __name__ == "__main__":
    main()
