import numpy as np
import librosa

def detect_pitch(waveform: np.ndarray, 
                 sample_rate: int,
                 fmin: float = 65.0,
                 fmax: float = 1500.0,
                 frame_length: int = 2048,
                 hop_length: int = 256,
                 start_time: float = 0.0):
    if waveform.ndim !=1:
        raise ValueError("Expected mono audio")
    if waveform.size == 0:
        raise ValueError("Empty waveform")
    if not np.all(np.isfinite(waveform)):
        raise ValueError("Invalid audio samples")
    if not 0 < fmin < fmax < sample_rate/2:
        raise ValueError("Invalid frequency range")

    # Estimate fundamental frequency
    f0, voiced_flag, voiced_prob = librosa.pyin(
        waveform, fmin=fmin, fmax = fmax, sr = sample_rate,
        frame_length = frame_length, hop_length = hop_length, fill_na = np.nan

    )

    #Generate time stamps
    timestamps = librosa.times_like(f0, sr=sample_rate, hop_length=hop_length) + start_time

    # Extract valid voiced frequencies
    valid_mask = voiced_flag & np.isfinite(f0)
    valid_frequencies = f0[valid_mask]

    # Calculate pitch statistics
    statistics = {
        "mean_pitch": None,
        "median_pitch": None,
        "min_pitch": None,
        "max_pitch": None
    }
    if valid_frequencies.size > 0:

        statistics = {
            "mean_pitch": float(
                np.mean(valid_frequencies)
            ),
            "median_pitch": float(
                np.median(valid_frequencies)
            ),
            "min_pitch": float(
                np.min(valid_frequencies)
            ),
            "max_pitch": float(
                np.max(valid_frequencies)
            )
        }

    return {
        "frequencies": f0,
        "timestamps": timestamps,
        "voiced_flag": voiced_flag,
        "voiced_probability": voiced_prob,
        "total_frames": len(f0),
        "voiced_frames": int(np.sum(valid_mask)),
        "voiced_percentage": float(
            np.mean(valid_mask) * 100
        ),
        "statistics": statistics
    }

