
import numpy as np

from scipy.signal import (
    savgol_filter,
    find_peaks
)

from app.ml.raga_features import normalize_pitch


DESCRIPTOR_NAMES = [
    "excursion",
    "pitch_std",
    "mean_abs_velocity",
    "p90_abs_velocity",
    "rms_acceleration",
    "net_change",
    "total_movement",
    "direction_consistency",
    "peak_rate",
    "trough_rate",
    "stable_ratio",
    "reversal_rate"
]

STAT_NAMES = [
    "mean",
    "std",
    "median",
    "p10",
    "p90"
]

FEATURE_NAMES = [
    f"continuous_{name}_{stat}"
    for name in DESCRIPTOR_NAMES
    for stat in STAT_NAMES
]


def extract_window_descriptors(
    cents,
    sample_rate,
    prominence=30.0,
    stable_velocity=100.0
):

    cents = np.asarray(cents, dtype=float)

    dt = 1.0 / sample_rate

    duration = len(cents) * dt

    velocity = np.gradient(cents, dt)

    acceleration = np.gradient(
        velocity, dt
    )

    absolute_velocity = np.abs(velocity)

    movement = np.sum(
        np.abs(np.diff(cents))
    )

    net_change = cents[-1] - cents[0]

    direction_consistency = (
        abs(net_change) / movement
        if movement > 1e-8 else 0.0
    )

    min_peak_distance = max(
        1,
        round(0.06 * sample_rate)
    )

    peaks, _ = find_peaks(
        cents,
        prominence=prominence,
        distance=min_peak_distance
    )

    troughs, _ = find_peaks(
        -cents,
        prominence=prominence,
        distance=min_peak_distance
    )

    # Ignore near-zero velocity when
    # detecting movement reversals.

    moving_velocity = velocity[
        absolute_velocity >= stable_velocity
    ]

    directions = np.sign(moving_velocity)

    reversals = np.count_nonzero(
        np.diff(directions) != 0
    )

    return np.array([
        np.ptp(cents),
        np.std(cents),
        np.mean(absolute_velocity),
        np.percentile(absolute_velocity, 90),
        np.sqrt(np.mean(acceleration ** 2)),
        net_change,
        movement,
        direction_consistency,
        len(peaks) / duration,
        len(troughs) / duration,
        np.mean(
            absolute_velocity < stable_velocity
        ),
        reversals / duration
    ], dtype=float)


def extract_continuous_features(
    frequencies,
    timestamps,
    tonic,
    analysis_rate=100,
    window_seconds=0.5,
    hop_seconds=0.25,
    smoothing_seconds=0.05,
    prominence=30.0,
    stable_velocity=100.0,
    gap_factor=1.5
):

    frequencies = np.asarray(
        frequencies, dtype=float
    )

    timestamps = np.asarray(
        timestamps, dtype=float
    )

    if frequencies.ndim != 1:
        raise ValueError("Expected 1D frequencies")

    if timestamps.ndim != 1:
        raise ValueError("Expected 1D timestamps")

    if len(frequencies) != len(timestamps):
        raise ValueError("Pitch timestamp mismatch")

    if len(timestamps) < 2:
        raise ValueError("Insufficient frames")

    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Invalid timestamps")

    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Timestamps must increase")

    if analysis_rate <= 0:
        raise ValueError("Invalid analysis rate")

    if not 0 < hop_seconds <= window_seconds:
        raise ValueError("Invalid window settings")

    if smoothing_seconds <= 0:
        raise ValueError("Invalid smoothing duration")

    if prominence <= 0 or stable_velocity <= 0:
        raise ValueError("Invalid movement thresholds")

    if gap_factor <= 1:
        raise ValueError("Invalid gap factor")

    cents = normalize_pitch(
        frequencies, tonic
    )

    valid = np.isfinite(cents)

    original_hop = np.median(
        np.diff(timestamps)
    )

    window_size = round(
        window_seconds * analysis_rate
    )

    hop_size = round(
        hop_seconds * analysis_rate
    )

    if window_size < 5 or hop_size < 1:
        raise ValueError("Invalid window dimensions")

    # Split at silence and timestamp gaps.

    boundaries = np.flatnonzero(
        (valid[1:] != valid[:-1])
        |
        (
            np.diff(timestamps)
            > gap_factor * original_hop
        )
    ) + 1

    starts = np.concatenate(
        ([0], boundaries)
    )

    ends = np.concatenate(
        (boundaries, [len(cents)])
    )

    window_records = []
    voiced_regions = 0
    resampled_frames = 0

    smoothing_window = max(
        5,
        round(
            smoothing_seconds * analysis_rate
        )
    )

    if smoothing_window % 2 == 0:
        smoothing_window += 1

    for start, end in zip(starts, ends):

        if not valid[start]:
            continue

        if end - start < 2:
            continue

        voiced_regions += 1

        region_t = timestamps[start:end]

        region_c = cents[start:end]

        # Uniform temporal sampling without
        # crossing unvoiced regions.

        count = int(
            np.floor(
                (region_t[-1] - region_t[0])
                * analysis_rate
                + 1e-9
            )
        ) + 1

        if count < window_size:
            continue

        new_t = (
            region_t[0]
            + np.arange(count) / analysis_rate
        )

        new_c = np.interp(
            new_t,
            region_t,
            region_c
        )

        resampled_frames += len(new_c)

        # Smooth the entire voiced region
        # before calculating local windows.

        if len(new_c) >= smoothing_window:

            new_c = savgol_filter(
                new_c,
                window_length=smoothing_window,
                polyorder=2
            )

        for i in range(
            0,
            len(new_c) - window_size + 1,
            hop_size
        ):

            window = new_c[
                i:i + window_size
            ]

            descriptors = (
                extract_window_descriptors(
                    window,
                    analysis_rate,
                    prominence=prominence,
                    stable_velocity=stable_velocity
                )
            )

            window_records.append(descriptors)

    if not window_records:

        return {
            "feature_vector": np.zeros(60),
            "feature_names": FEATURE_NAMES,
            "window_descriptors":
                np.empty((0, 12)),
            "total_windows": 0,
            "voiced_regions": voiced_regions,
            "resampled_frames": resampled_frames,
            "has_valid_windows": False
        }

    matrix = np.vstack(window_records)

    # Aggregate the window-level descriptors
    # into a fixed-length recording vector.

    aggregated = np.column_stack([
        np.mean(matrix, axis=0),
        np.std(matrix, axis=0),
        np.median(matrix, axis=0),
        np.percentile(matrix, 10, axis=0),
        np.percentile(matrix, 90, axis=0)
    ])

    vector = aggregated.flatten()

    if vector.shape != (60,):
        raise RuntimeError("Invalid feature dimensions")

    if not np.all(np.isfinite(vector)):
        raise RuntimeError("Non-finite features")

    return {
        "feature_vector": vector,
        "feature_names": FEATURE_NAMES,
        "window_descriptors": matrix,
        "total_windows": len(matrix),
        "voiced_regions": voiced_regions,
        "resampled_frames": resampled_frames,
        "has_valid_windows": True
    }
