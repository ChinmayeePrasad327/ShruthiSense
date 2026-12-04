
import numpy as np


def segment_swaras(
    swara_results: list,
    hop_duration: float = 256 / 22050,
    min_duration: float = 0.15
):

    if hop_duration <= 0 or min_duration < 0:
        raise ValueError("Invalid duration parameters")

    segments = []
    current_frames = []

    def finalize_segment(frames):

        if not frames:
            return

        start_time = frames[0]["timestamp"]

        end_time = (
            frames[-1]["timestamp"]
            + hop_duration
        )

        duration = end_time - start_time

        frequencies = [
            frame["frequency"]
            for frame in frames
        ]

        deviations = [
            frame["deviation_cents"]
            for frame in frames
        ]

        segments.append({
            "swara": frames[0]["swara"],
            "octave": frames[0]["octave"],
            "start_time": float(start_time),
            "end_time": float(end_time),
            "duration": float(duration),
            "median_frequency": float(
                np.median(frequencies)
            ),
            "mean_deviation_cents": float(
                np.mean(deviations)
            ),
            "frame_count": len(frames),
            "type": (
                "stable_candidate"
                if duration >= min_duration
                else "short_event"
            )
        })

    for frame in swara_results:

        # Unvoiced frames terminate a segment
        if frame is None:

            finalize_segment(current_frames)
            current_frames = []
            continue

        if not current_frames:

            current_frames.append(frame)
            continue

        previous = current_frames[-1]

        same_swara = (
            frame["swara"] == previous["swara"]
            and frame["octave"] == previous["octave"]
        )

        continuous = (
            0 < frame["timestamp"]
            - previous["timestamp"]
            <= 1.5 * hop_duration
        )

        if same_swara and continuous:

            current_frames.append(frame)

        else:

            finalize_segment(current_frames)
            current_frames = [frame]

    # Preserve the final segment
    finalize_segment(current_frames)

    return segments
