
import argparse
import json

from app.services.audio_analysis_service import (
    AudioAnalysisService
)

from app.ml.dataset_loader import PROJECT_ROOT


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

    parser.add_argument(
        "--no-contour",
        action="store_true"
    )

    args = parser.parse_args()

    service = AudioAnalysisService()

    result = service.analyze_audio(
        file_path=args.audio_path,
        tonic_frequency=args.tonic,
        target_raga=args.raga,
        include_contour=not args.no_contour
    )

    print("\n----- Unified Audio Analysis -----")

    print("Status:", result["status"])
    print("Mode:", result["mode"])

    print("\n----- Audio -----")

    for key, value in result["audio"].items():
        print(key, ":", value)

    print("\n----- Pitch -----")

    for key, value in result["pitch"].items():
        print(key, ":", value)

    raga = result["raga_analysis"]

    print("\n----- Statistical Predictions -----")

    for item in raga["statistical"]["predictions"]:
        print(item)

    print("\n----- Musical Predictions -----")

    for item in raga["musical"].get(
        "predictions", []
    )[:5]:

        print(
            item["raga"],
            f"{item['compatibility'] * 100:.2f}%"
        )

    print("\n----- Evidence Aggregation -----")

    evidence = raga["evidence"]

    print("Status:", evidence["status"])
    print("Agreement:", evidence["agreement"])

    print(
        "ML leader:",
        evidence.get("ml_leader")
    )

    print(
        "Musical leaders:",
        evidence.get("musical_leaders", [])
    )

    print("\n----- Swara Analysis -----")

    swara = result["swara_analysis"]

    print(
        "Conservative coverage:",
        round(
            swara["conservative"]["stable_coverage"]
            * 100,
            2
        )
    )

    print(
        "Melodic coverage:",
        round(
            swara["melodic"]["stable_coverage"]
            * 100,
            2
        )
    )

    practice = result["practice_analysis"]

    if (
        practice is not None
        and practice["status"] == "success"
    ):

        print("\n----- Practice Analysis -----")

        print("Target:", practice["raga"])

        print(
            "Similarity:",
            round(practice["similarity"] * 100, 2)
        )

        print(
            "Operations:",
            practice["operation_counts"]
        )

    print("\n----- Movement Analysis -----")

    movement = result["movement_analysis"]

    if isinstance(movement, dict):
        print("Available fields:", list(movement))

    elif isinstance(movement, list):
        print("Movement regions:", len(movement))

    print("\n----- Processing Times -----")

    for key, value in result["timings"].items():
        print(key, ":", value)

    print("\n----- Warnings -----")

    for warning in result["warnings"]:
        print("-", warning)

    # Validate strict JSON compatibility.

    serialized = json.dumps(
        result,
        ensure_ascii=False,
        indent=2,
        allow_nan=False
    )

    output_dir = (
        PROJECT_ROOT
        / "research"
        / "evaluation"
        / "unified_analysis"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir
        / f"{result['mode']}_analysis.json"
    )

    output_file.write_text(
        serialized,
        encoding="utf-8"
    )

    print("\nJSON validation: PASSED")

    print(
        "Response size:",
        round(
            len(serialized.encode("utf-8")) / 1024,
            2
        ),
        "KB"
    )

    print("Saved:", output_file)


if __name__ == "__main__":
    main()
