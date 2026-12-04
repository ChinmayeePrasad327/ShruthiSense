
import numpy as np

from scipy.signal import find_peaks


def extract_gamaka_features(
    contour: dict,
    prominence: float = 30.0,
    min_peak_interval: float = 0.08,
    min_region_duration: float = 0.15
):

    timestamps = contour["timestamps"]
    cents = contour["smoothed_cents"]
    velocity = contour["velocity"]
    acceleration = contour["acceleration"]

    if len(timestamps) < 2:
        return []

    hop_duration = float(
        np.median(np.diff(timestamps))
    )

    # Minimum distance between detected peaks
    peak_distance = max(
        1,
        int(np.ceil(
            min_peak_interval / hop_duration
        ))
    )

    # Identify valid pitch regions
    valid_indices = np.flatnonzero(
        np.isfinite(cents)
    )

    if valid_indices.size == 0:
        return []

    # Preserve silence and timestamp gaps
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

    results = []

    for region in regions:

        if len(region) < 3:
            continue

        region_time = timestamps[region]
        region_pitch = cents[region]

        duration = (
            region_time[-1]
            - region_time[0]
            + hop_duration
        )

        if duration < min_region_duration:
            continue

        region_velocity = velocity[region]
        region_acceleration = acceleration[region]

        # Detect local maxima
        peaks, _ = find_peaks(
            region_pitch,
            prominence=prominence,
            distance=peak_distance
        )

        # Detect local minima
        troughs, _ = find_peaks(
            -region_pitch,
            prominence=prominence,
            distance=peak_distance
        )

        # Estimate oscillation frequency
        oscillation_rate = None

        if len(peaks) >= 2:

            periods = np.diff(
                region_time[peaks]
            )

            oscillation_rate = float(
                1 / np.median(periods)
            )

        # Pitch excursion
        excursion = float(
            np.max(region_pitch)
            - np.min(region_pitch)
        )

        # Overall direction of movement
        net_change = float(
            region_pitch[-1]
            - region_pitch[0]
        )

        total_movement = float(
            np.sum(
                np.abs(np.diff(region_pitch))
            )
        )

        direction_consistency = (
            abs(net_change) / total_movement
            if total_movement > 1e-8
            else 0.0
        )

        valid_velocity = region_velocity[
            np.isfinite(region_velocity)
        ]

        valid_acceleration = region_acceleration[
            np.isfinite(region_acceleration)
        ]

        features = {
            "start_time": float(region_time[0]),
            "end_time": float(
                region_time[-1] + hop_duration
            ),
            "duration": float(duration),

            "median_pitch_cents": float(
                np.median(region_pitch)
            ),

            "pitch_excursion_cents": excursion,

            "pitch_std_cents": float(
                np.std(region_pitch)
            ),

            "mean_absolute_velocity": float(
                np.mean(np.abs(valid_velocity))
            ) if valid_velocity.size else None,

            "max_absolute_velocity": float(
                np.max(np.abs(valid_velocity))
            ) if valid_velocity.size else None,

            "rms_acceleration": float(
                np.sqrt(
                    np.mean(valid_acceleration ** 2)
                )
            ) if valid_acceleration.size else None,

            "peak_count": len(peaks),
            "trough_count": len(troughs),

            "oscillation_rate_hz": oscillation_rate,

            "net_pitch_change_cents": net_change,

            "direction_consistency": float(
                direction_consistency
            ),

            "peak_timestamps": (
                region_time[peaks].tolist()
            ),

            "trough_timestamps": (
                region_time[troughs].tolist()
            )
        }

        results.append(features)

    return results
