
import numpy as np

from scipy.signal import savgol_filter


def extract_stable_swaras(
    frequencies,
    timestamps,
    tonic,
    min_duration=0.12,
    tolerance_cents=45.0,
    max_velocity=250.0
):

    frequencies = np.asarray(
        frequencies, dtype=float
    )

    timestamps = np.asarray(
        timestamps, dtype=float
    )

    if (
        frequencies.ndim != 1
        or timestamps.ndim != 1
        or len(frequencies) != len(timestamps)
        or len(timestamps) < 2
    ):
        raise ValueError("Invalid pitch contour")

    if (
        not np.isfinite(tonic)
        or tonic <= 0
    ):
        raise ValueError("Invalid tonic")

    if (
        not np.all(np.isfinite(timestamps))
        or np.any(np.diff(timestamps) <= 0)
    ):
        raise ValueError("Invalid timestamps")

    if (
        min_duration <= 0
        or not 0 < tolerance_cents <= 50
        or max_velocity <= 0
    ):
        raise ValueError("Invalid thresholds")

    hop = np.median(
        np.diff(timestamps)
    )

    valid = (
        np.isfinite(frequencies)
        & (frequencies > 0)
    )

    cents = np.full(
        len(frequencies), np.nan
    )

    cents[valid] = (
        1200 * np.log2(
            frequencies[valid] / tonic
        )
    )

    smoothed = cents.copy()

    velocity = np.full(
        len(frequencies), np.nan
    )

    # Preserve unvoiced regions and time gaps.

    boundaries = np.flatnonzero(
        (valid[1:] != valid[:-1])
        | (np.diff(timestamps) > 1.5 * hop)
    ) + 1

    regions = np.split(
        np.arange(len(frequencies)),
        boundaries
    )

    for region in regions:

        if (
            len(region) < 2
            or not valid[region[0]]
        ):
            continue

        values = cents[region]

        window = max(
            5, round(0.05 / hop)
        )

        if window % 2 == 0:
            window += 1

        if len(region) >= window:

            values = savgol_filter(
                values,
                window_length=window,
                polyorder=2
            )

        smoothed[region] = values

        velocity[region] = np.gradient(
            values,
            timestamps[region]
        )

    semitones = np.zeros(
        len(frequencies), dtype=int
    )

    semitones[valid] = np.rint(
        smoothed[valid] / 100
    ).astype(int)

    deviation = (
        smoothed - semitones * 100
    )

    stable = (
        valid
        & np.isfinite(velocity)
        & (np.abs(velocity) <= max_velocity)
        & (np.abs(deviation) <= tolerance_cents)
    )

    boundaries = np.flatnonzero(
        (stable[1:] != stable[:-1])
        | (semitones[1:] != semitones[:-1])
        | (np.diff(timestamps) > 1.5 * hop)
    ) + 1

    segments = np.split(
        np.arange(len(frequencies)),
        boundaries
    )

    events = []

    for segment in segments:

        if not stable[segment[0]]:
            continue

        duration = (
            timestamps[segment[-1]]
            - timestamps[segment[0]]
            + hop
        )

        if duration + 1e-9 < min_duration:
            continue

        note = int(
            semitones[segment[0]]
        )

        events.append({
            "semitone": note,
            "pitch_class": note % 12,
            "octave": note // 12,
            "start_time": float(
                timestamps[segment[0]]
            ),
            "end_time": float(
                timestamps[segment[-1]] + hop
            ),
            "duration": float(duration),
            "median_frequency": float(
                np.median(frequencies[segment])
            ),
            "deviation_cents": float(
                np.median(deviation[segment])
            ),
            "frames": len(segment)
        })

    accepted_frames = sum(
        event["frames"] for event in events
    )

    return {
        "events": events,
        "total_events": len(events),
        "voiced_frames": int(valid.sum()),
        "accepted_frames": accepted_frames,
        "stable_coverage": (
            accepted_frames / valid.sum()
            if valid.any()
            else 0.0
        )
    }
