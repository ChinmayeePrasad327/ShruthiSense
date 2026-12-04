

import numpy as np

from scipy.signal import savgol_filter


def analyze_pitch_contour(
    frequencies: np.ndarray,
    timestamps: np.ndarray,
    tonic: float,
    window_length: int = 7,
    polyorder: int = 2
):

    frequencies = np.asarray(
        frequencies, dtype=float
    )

    timestamps = np.asarray(
        timestamps, dtype=float
    )

    # 1. Validate input
    if frequencies.ndim != 1 or timestamps.ndim != 1:
        raise ValueError("Expected one-dimensional arrays")

    if len(frequencies) != len(timestamps):
        raise ValueError("Pitch and timestamp mismatch")

    if len(timestamps) < 2:
        raise ValueError("Insufficient pitch frames")

    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Invalid timestamps")

    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("Timestamps must be increasing")

    if not np.isfinite(tonic) or tonic <= 0:
        raise ValueError("Invalid tonic frequency")

    if (
        window_length < 3
        or window_length % 2 == 0
        or polyorder < 1
        or polyorder >= window_length
    ):
        raise ValueError("Invalid smoothing parameters")

    # 2. Identify valid pitch frames
    valid = (
        np.isfinite(frequencies)
        & (frequencies > 0)
    )

    # 3. Convert frequency to relative cents
    cents = np.full(
        frequencies.shape,
        np.nan
    )

    cents[valid] = 1200 * np.log2(
        frequencies[valid] / tonic
    )

    # 4. Initialize output arrays
    smoothed = np.full_like(cents, np.nan)
    velocity = np.full_like(cents, np.nan)
    acceleration = np.full_like(cents, np.nan)

    # 5. Find contiguous voiced regions
    valid_indices = np.flatnonzero(valid)

    hop_duration = np.median(
        np.diff(timestamps)
    )

    if valid_indices.size > 0:

        breaks = np.where(
            (np.diff(valid_indices) > 1)
            | (
                np.diff(timestamps[valid_indices])
                > 1.5 * hop_duration
            )
        )[0] + 1

        regions = np.split(
            valid_indices,
            breaks
        )

        # 6. Process each voiced region separately
        for region in regions:

            values = cents[region]
            region_time = timestamps[region]

            if len(region) >= window_length:

                filtered = savgol_filter(
                    values,
                    window_length=window_length,
                    polyorder=polyorder
                )

            else:

                filtered = values.copy()

            smoothed[region] = filtered

            # First derivative
            if len(region) >= 2:

                velocity[region] = np.gradient(
                    filtered,
                    region_time
                )

            # Second derivative
            if len(region) >= 3:

                acceleration[region] = np.gradient(
                    velocity[region],
                    region_time
                )

    return {
        "timestamps": timestamps,
        "raw_cents": cents,
        "smoothed_cents": smoothed,
        "velocity": velocity,
        "acceleration": acceleration,
        "valid_frames": int(np.sum(valid))
    }
