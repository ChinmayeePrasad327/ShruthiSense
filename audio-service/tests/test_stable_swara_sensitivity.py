
import argparse
import numpy as np
import pandas as pd

from app.core.audio_loader import load_audio
from app.core.preprocessing import preprocess_audio
from app.core.pitch_detector import detect_pitch

from app.music.stable_swara import (
    extract_stable_swaras
)

from app.music.scale_matcher import (
    rank_raga_scales
)

from app.ml.dataset_loader import PROJECT_ROOT


SWARAS = [
    "S", "R1", "R2/G1", "R3/G2",
    "G3", "M1", "M2", "P",
    "D1", "D2/N1", "D3/N2", "N3"
]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("audio_path")

    parser.add_argument(
        "--tonic",
        type=float,
        required=True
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

    configurations = [
        ("strict", 0.12, 250),
        ("shorter", 0.08, 250),
        ("moderate", 0.08, 500),
        ("relaxed", 0.06, 750),
        ("high_motion", 0.06, 1000)
    ]

    results = []
    all_events = []

    for name, duration, velocity in configurations:

        stable = extract_stable_swaras(
            pitch["frequencies"],
            pitch["timestamps"],
            args.tonic,
            min_duration=duration,
            tolerance_cents=45,
            max_velocity=velocity
        )

        events = stable["events"]

        result = rank_raga_scales(events)

        print("\n" + "=" * 50)
        print("Configuration:", name)

        print(
            "Stable coverage:",
            round(stable["stable_coverage"] * 100, 2)
        )

        print("Total events:", len(events))

        for event in events:

            swara = SWARAS[event["pitch_class"]]

            print(
                f"{event['start_time']:.2f}s | "
                f"{swara:6} | "
                f"Octave={event['octave']} | "
                f"Duration={event['duration']:.3f}s"
            )

            all_events.append({
                "configuration": name,
                "swara": swara,
                **event
            })

        if result["status"] != "success":
            continue

        predictions = result["predictions"]

        best_score = predictions[0]["compatibility"]

        leaders = [
            item["raga"]
            for item in predictions
            if np.isclose(
                item["compatibility"],
                best_score
            )
        ]

        observed = result["observed_pitch_classes"]

        print("Observed pitch classes:", observed)
        print("Joint leaders:", leaders)

        for item in predictions[:3]:

            print(
                item["raga"],
                round(item["compatibility"] * 100, 2)
            )

        results.append({
            "configuration": name,
            "min_duration": duration,
            "max_velocity": velocity,
            "stable_coverage":
                stable["stable_coverage"] * 100,
            "total_events": len(events),
            "unique_pitch_classes": len(observed),
            "observed_pitch_classes": str(observed),
            "joint_leaders": ", ".join(leaders),
            "best_compatibility": best_score * 100
        })

    output_dir = (
        PROJECT_ROOT
        / "research"
        / "evaluation"
        / "stable_swara"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    df = pd.DataFrame(results)

    df.to_csv(
        output_dir / "sensitivity.csv",
        index=False
    )

    pd.DataFrame(all_events).to_csv(
        output_dir / "detected_events.csv",
        index=False
    )

    print("\n----- Summary -----")
    print(df.round(3).to_string(index=False))

    print("\nResults saved:", output_dir)


if __name__ == "__main__":
    main()
