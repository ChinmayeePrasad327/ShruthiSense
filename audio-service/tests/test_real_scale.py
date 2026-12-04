
import argparse

from app.core.audio_loader import load_audio

from app.core.preprocessing import (
    preprocess_audio
)

from app.core.pitch_detector import (
    detect_pitch
)

from app.music.stable_swara import (
    extract_stable_swaras
)

from app.music.scale_matcher import (
    rank_raga_scales
)


parser = argparse.ArgumentParser()

parser.add_argument("audio_path")

parser.add_argument(
    "--tonic",
    type=float,
    required=True
)

parser.add_argument(
    "--fmin",
    type=float,
    default=100
)

parser.add_argument(
    "--fmax",
    type=float,
    default=800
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
    fmin=args.fmin,
    fmax=args.fmax,
    start_time=processed["start_time"]
)

stable = extract_stable_swaras(
    pitch["frequencies"],
    pitch["timestamps"],
    args.tonic
)

SWARAS = [
    "S", "R1", "R2/G1", "R3/G2",
    "G3", "M1", "M2", "P",
    "D1", "D2/N1", "D3/N2", "N3"
]

print("\n----- Stable Swara Events -----")

for event in stable["events"]:

    name = SWARAS[event["pitch_class"]]

    print(
        f"{event['start_time']:.2f}s - "
        f"{event['end_time']:.2f}s | "
        f"{name:6} | "
        f"Octave={event['octave']} | "
        f"Frequency="
        f"{event['median_frequency']:.2f} Hz | "
        f"Deviation="
        f"{event['deviation_cents']:.2f} cents"
    )

print(
    "\nTotal stable events:",
    stable["total_events"]
)

print(
    "Stable coverage:",
    round(stable["stable_coverage"] * 100, 2),
    "%"
)

result = rank_raga_scales(
    stable["events"]
)

print("\n----- Musical Compatibility -----")

if result["status"] != "success":

    print("Insufficient stable swara evidence")

else:

    for rank, item in enumerate(
        result["predictions"], start=1
    ):

        print(
            f"{rank}. {item['raga']} | "
            f"Compatibility="
            f"{item['compatibility'] * 100:.2f}% | "
            f"Precision="
            f"{item['duration_precision'] * 100:.2f}% | "
            f"Completeness="
            f"{item['scale_completeness'] * 100:.2f}%"
        )

        print(
            "   Unexpected pitch classes:",
            item["unexpected_pitch_classes"]
        )

        print(
            "   Missing pitch classes:",
            item["missing_pitch_classes"]
        )
