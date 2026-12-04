
import argparse
import json

from pathlib import Path

import numpy as np

from app.services.audio_analysis_service import (
    AudioAnalysisService
)

from app.core.automatic_tonic import (
    estimate_tonic_candidates
)

from app.core.serialization import to_json_safe


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
    / "separation_analysis"
)


def summarize(result, reference_tonic):

    pitch = result["pitch"]

    statistical = result[
        "raga_analysis"
    ]["statistical"]

    musical = result[
        "raga_analysis"
    ]["musical"]

    contour = result["pitch_contour"]

    frequencies = np.asarray(
        contour["frequencies"],
        dtype=float
    )

    probabilities = np.asarray(
        contour["voiced_probability"],
        dtype=float
    )

    tonic_result = estimate_tonic_candidates(
        frequencies,
        voiced_probability=probabilities
    )

    candidates = tonic_result["candidates"]

    tonic_error = None

    if candidates:

        tonic_error = min(

            abs(
                (
                    1200 * np.log2(
                        f / reference_tonic
                    ) + 600
                ) % 1200 - 600
            )

            for f in candidates[0][
                "frequency_options"
            ]
        )

    practice = result.get(
        "practice_analysis"
    )

    return {

        "voiced_percentage":
            pitch["voiced_percentage"],

        "median_frequency":
            pitch["median_frequency"],

        "minimum_frequency":
            pitch["minimum_frequency"],

        "maximum_frequency":
            pitch["maximum_frequency"],

        "statistical_predictions":
            statistical["predictions"],

        "musical_predictions":
            musical["predictions"],

        "conservative_coverage":
            result["swara_analysis"][
                "conservative"
            ]["stable_coverage"],

        "melodic_coverage":
            result["swara_analysis"][
                "melodic"
            ]["stable_coverage"],

        "practice_similarity": (
            practice["similarity"]
            if practice
            and practice["status"] == "success"
            else None
        ),

        "tonic_candidates": candidates,

        "tonic_error_cents": tonic_error,

        "warnings": result["warnings"]
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("job_id")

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

    job_dir = (
        PROJECT_ROOT
        / "storage"
        / "separations"
        / args.job_id
    )

    original_path = job_dir / "input.wav"

    vocals_path = (
        job_dir
        / "htdemucs"
        / "input"
        / "vocals.wav"
    )

    for path in [original_path, vocals_path]:

        if not path.is_file():

            raise FileNotFoundError(path)

    service = AudioAnalysisService()

    results = {}

    for name, path in [
        ("original", original_path),
        ("vocals", vocals_path)
    ]:

        print(f"\nAnalyzing {name}...")

        analysis = service.analyze_audio(
            file_path=path,
            tonic_frequency=args.tonic,
            target_raga=args.raga,
            top_k=5,
            fmin=100,
            fmax=800,
            include_contour=True
        )

        results[name] = summarize(
            analysis,
            args.tonic
        )

    print("\n----- Comparison -----")

    metrics = [
        "voiced_percentage",
        "median_frequency",
        "minimum_frequency",
        "maximum_frequency",
        "conservative_coverage",
        "melodic_coverage",
        "practice_similarity",
        "tonic_error_cents"
    ]

    print(
        f"{'Metric':<28}"
        f"{'Original':>15}"
        f"{'Vocals':>15}"
    )

    for metric in metrics:

        original = results["original"][metric]

        vocals = results["vocals"][metric]

        if original is None or vocals is None:
            continue

        print(
            f"{metric:<28}"
            f"{original:>15.4f}"
            f"{vocals:>15.4f}"
        )

    for name, result in results.items():

        print(f"\n----- {name.upper()} -----")

        print("\nStatistical predictions:")

        for prediction in result[
            "statistical_predictions"
        ]:

            print(
                prediction["raga"],
                round(
                    prediction["score_percentage"],
                    2
                )
            )

        print("\nMusical predictions:")

        for prediction in result[
            "musical_predictions"
        ][:5]:

            print(
                prediction["raga"],
                round(
                    prediction["compatibility"] * 100,
                    2
                )
            )

        print("\nTonic candidates:")

        for candidate in result[
            "tonic_candidates"
        ][:3]:

            print(
                candidate["frequency_options"],
                round(candidate["score"], 4)
            )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR
        / f"{args.job_id}_comparison.json"
    )

    output_path.write_text(
        json.dumps(
            to_json_safe(results),
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
