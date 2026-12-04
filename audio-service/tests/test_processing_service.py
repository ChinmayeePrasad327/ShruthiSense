
from pathlib import Path
import json

from app.services.processing_service import ProcessingService


ROOT = Path(__file__).resolve().parents[1]

PROJECT_ROOT = ROOT.parent

OUTPUT_DIR = (
    PROJECT_ROOT
    / "research"
    / "evaluation"
    / "processing"
)

SOLO_PATH = (
    ROOT
    / "samples"
    / "mohanam_test.mp4"
)

ACCOMPANIED_PATH = (
    ROOT
    / "samples"
    / "controlled"
    / "mixtures"
    / "ratio_+0db"
    / "mixture.wav"
)


def save_result(name, result):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = OUTPUT_DIR / f"{name}.json"

    output_path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("Saved:", output_path)


def run_experiment(
    service,
    name,
    path,
    recording_mode
):

    print(f"\n{'=' * 50}")
    print(name)
    print(f"{'=' * 50}")

    # Stage 1: Prepare recording

    prepared = service.prepare_analysis(
        path,
        recording_mode=recording_mode
    )

    assert prepared["status"] == (
        "awaiting_tonic_confirmation"
    )

    assert prepared["separation_applied"] == (
        recording_mode == "accompanied"
    )

    print(
        "Separation applied:",
        prepared["separation_applied"]
    )

    print(
        "Analysis path:",
        prepared["analysis_path"]
    )

    print("\nTonic candidates:")

    print(
        json.dumps(
            prepared["tonic_candidates"],
            indent=2,
            ensure_ascii=False
        )
    )

    save_result(
        f"{name}_preparation",
        prepared
    )

    # Stage 2: Simulate user confirmation

    result = service.complete_analysis(
        prepared,
        tonic_frequency=194,
        target_raga="Mōhanaṁ",
        top_k=5,
        include_contour=False
    )

    assert result["status"] == "completed"

    assert result["confirmed_tonic"] == 194

    assert result["preparation_id"] == (
        prepared["preparation_id"]
    )

    assert result["analysis_path"] == (
        prepared["analysis_path"]
    )

    print("\nAnalysis completed.")

    print("Timings:", result["timings"])

    save_result(name, result)

    return result


def main():

    service = ProcessingService()

    # Test 1: Solo recording

    solo_result = run_experiment(
        service,
        "solo_analysis",
        SOLO_PATH,
        "solo"
    )

    assert not solo_result["separation_applied"]

    print("PASS: Solo processing workflow")

    # Test 2: Accompanied recording

    accompanied_result = run_experiment(
        service,
        "accompanied_analysis",
        ACCOMPANIED_PATH,
        "accompanied"
    )

    assert accompanied_result["separation_applied"]

    print("PASS: Accompanied processing workflow")

    # Test 3: Invalid recording mode

    try:

        service.prepare_analysis(
            SOLO_PATH,
            recording_mode="invalid"
        )

    except ValueError:

        print(
            "PASS: Invalid recording mode rejected"
        )

    else:

        raise AssertionError(
            "Invalid mode accepted."
        )

    # Test 4: Invalid preparation state

    try:

        service.complete_analysis(
            {"status": "invalid"},
            tonic_frequency=194
        )

    except ValueError:

        print(
            "PASS: Invalid preparation state rejected"
        )

    else:

        raise AssertionError(
            "Invalid preparation accepted."
        )

    print(
        "\nAll processing orchestration tests passed."
    )


if __name__ == "__main__":
    main()
