
import numpy as np
from pathlib import Path


def load_pitch_file(file_path: str):

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(file_path)

    data = np.loadtxt(
        path,
        dtype=np.float64,
        ndmin=2
    )

    if data.shape[1] != 2:
        raise ValueError(
            "Expected timestamp and frequency columns"
        )

    timestamps = data[:, 0]
    frequencies = data[:, 1]

    if len(timestamps) < 2:
        raise ValueError("Insufficient pitch data")

    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Invalid timestamps")

    if np.any(np.diff(timestamps) <= 0):
        raise ValueError(
            "Timestamps must be increasing"
        )

    # Identify valid voiced frames
    voiced_mask = (
        np.isfinite(frequencies)
        & (frequencies > 0)
    )

    # Standardize unvoiced frames to NaN
    frequencies = np.where(
        voiced_mask,
        frequencies,
        np.nan
    )

    hop_duration = float(
        np.median(np.diff(timestamps))
    )

    return {
        "timestamps": timestamps,
        "frequencies": frequencies,
        "voiced_mask": voiced_mask,
        "total_frames": len(timestamps),
        "voiced_frames": int(voiced_mask.sum()),
        "voiced_percentage": float(
            voiced_mask.mean() * 100
        ),
        "duration": float(
            timestamps[-1] - timestamps[0]
        ),
        "hop_duration": hop_duration,
        "frame_rate": 1 / hop_duration
    }


def load_tonic_file(file_path: str):

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(file_path)

    tonic = float(
        path.read_text(encoding="utf-8").strip()
    )

    if not np.isfinite(tonic) or tonic <= 0:
        raise ValueError("Invalid tonic frequency")

    return tonic
