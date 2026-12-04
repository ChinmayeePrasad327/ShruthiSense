
import argparse
import numpy as np

from app.core.audio_loader import load_audio
from app.core.preprocessing import preprocess_audio
from app.core.pitch_detector import detect_pitch

from app.core.automatic_tonic import (
    estimate_tonic_candidates
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("audio_path")

    parser.add_argument(
        "--reference",
        type=float,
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
        fmax=800
    )

    result = estimate_tonic_candidates(
        pitch["frequencies"],
        pitch["voiced_probability"]
    )

    print("\n----- Automatic Tonic Estimation -----")

    print("Status:", result["status"])

    print(
        "Valid frames:",
        result["valid_frames"]
    )

    if result["status"] != "success":
        return

    print(
        "Score margin:",
        result["score_margin"]
    )

    print("\n----- Ranked Candidates -----")

    for rank, item in enumerate(
        result["candidates"],
        start=1
    ):

        print(f"\nCandidate {rank}")

        print(
            "Frequency options:",
            [
                round(f, 3)
                for f in item["frequency_options"]
            ]
        )

        print(
            "Heuristic score:",
            round(item["score"], 4)
        )

        print(
            "Sa prominence:",
            round(item["sa_prominence"], 4)
        )

        print(
            "Pa prominence:",
            round(item["pa_prominence"], 4)
        )

        print(
            "Pitch alignment:",
            round(item["pitch_alignment"], 4)
        )

        if args.reference is not None:

            error = min(

                abs(
                    1200 * np.log2(
                        f / args.reference
                    )
                )

                for f in item["frequency_options"]
            )

            print(
                "Reference error:",
                round(error, 3),
                "cents"
            )

    print(
        "\nNote: Candidate scores are heuristic "
        "scores, not calibrated probabilities."
    )


if __name__ == "__main__":
    main()
