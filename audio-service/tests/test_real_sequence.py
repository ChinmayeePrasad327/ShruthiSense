
import argparse

from app.core.audio_loader import load_audio
from app.core.preprocessing import preprocess_audio
from app.core.pitch_detector import detect_pitch

from app.music.stable_swara import (
    extract_stable_swaras
)

from app.music.raga_knowledge import get_raga

from app.music.sequence_matcher import (
    evaluate_scale_sequence
)


parser = argparse.ArgumentParser()

parser.add_argument("audio_path")

parser.add_argument(
    "--tonic",
    type=float,
    required=True
)

parser.add_argument(
    "--raga",
    default="Mōhanaṁ"
)

parser.add_argument(
    "--min-duration",
    type=float,
    default=0.08
)

parser.add_argument(
    "--max-velocity",
    type=float,
    default=500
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

stable = extract_stable_swaras(
    pitch["frequencies"],
    pitch["timestamps"],
    args.tonic,
    min_duration=args.min_duration,
    max_velocity=args.max_velocity
)

raga = get_raga(args.raga)

result = evaluate_scale_sequence(
    stable["events"],
    raga
)

SWARAS = [
    "S", "R1", "R2/G1", "R3/G2",
    "G3", "M1", "M2", "P",
    "D1", "D2/N1", "D3/N2", "N3"
]


def format_note(note):

    if note is None:
        return "---"

    return f"{SWARAS[note % 12]}({note // 12})"


print("\n----- Practice Analysis -----")

print("Raga:", raga.name)

print(
    "Stable coverage:",
    round(stable["stable_coverage"] * 100, 2)
)

if result["status"] != "success":

    print("Insufficient evidence")

else:

    print(
        "Expected:",
        " ".join(
            map(
                format_note,
                result["expected_sequence"]
            )
        )
    )

    print(
        "Detected:",
        " ".join(
            map(
                format_note,
                result["observed_sequence"]
            )
        )
    )

    print(
        "Edit distance:",
        result["edit_distance"]
    )

    print(
        "Sequence similarity:",
        round(result["similarity"] * 100, 2)
    )

    print("\n----- Alignment -----")

    for item in result["alignment"]:

        print(
            f"{format_note(item['expected']):12}"
            f" | "
            f"{format_note(item['observed']):12}"
            f" | "
            f"{item['operation']}"
        )

    print(
        "\nOperation counts:",
        result["operation_counts"]
    )
