
import numpy as np

from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks


REFERENCE_FREQUENCY = 55.0


def circular_distance(a, b, period=1200):

    return np.abs(
        (a - b + period / 2)
        % period
        - period / 2
    )


def estimate_tonic_candidates(
    frequencies,
    voiced_probability=None,
    min_probability=0.5,
    min_tonic=100,
    max_tonic=400,
    bins=240,
    top_k=5
):

    frequencies = np.asarray(
        frequencies,
        dtype=float
    )

    if frequencies.ndim != 1:

        raise ValueError(
            "Frequencies must be one-dimensional."
        )

    if not 0 < min_tonic < max_tonic:

        raise ValueError(
            "Invalid tonic frequency range."
        )

    if bins < 120 or top_k < 1:

        raise ValueError(
            "Invalid histogram configuration."
        )

    valid = (
        np.isfinite(frequencies)
        & (frequencies > 0)
    )

    if voiced_probability is not None:

        probability = np.asarray(
            voiced_probability,
            dtype=float
        )

        if probability.shape != frequencies.shape:

            raise ValueError(
                "Probability and pitch shapes differ."
            )

        valid &= (
            np.isfinite(probability)
            & (probability >= min_probability)
            & (probability <= 1)
        )

        weights = probability[valid]

    else:

        weights = np.ones(
            np.count_nonzero(valid)
        )

    pitch = frequencies[valid]

    if len(pitch) < 20 or weights.sum() <= 0:

        return {
            "status": "insufficient_evidence",
            "candidates": [],
            "valid_frames": len(pitch)
        }

    # Convert to octave-independent cents.

    cents = (
        1200
        * np.log2(
            pitch / REFERENCE_FREQUENCY
        )
    ) % 1200

    bin_width = 1200 / bins

    positions = cents / bin_width

    lower = np.floor(
        positions
    ).astype(int) % bins

    upper = (lower + 1) % bins

    fraction = positions - np.floor(positions)

    histogram = np.zeros(bins)

    np.add.at(
        histogram,
        lower,
        weights * (1 - fraction)
    )

    np.add.at(
        histogram,
        upper,
        weights * fraction
    )

    histogram /= histogram.sum()

    # Circular smoothing preserves octave boundaries.

    smoothed = gaussian_filter1d(
        histogram,
        sigma=15 / bin_width,
        mode="wrap"
    )

    # Find peaks across the circular boundary.

    extended = np.concatenate([
        smoothed,
        smoothed,
        smoothed
    ])

    peaks, _ = find_peaks(
        extended,
        distance=max(
            1,
            round(50 / bin_width)
        )
    )

    peaks = peaks[
        (peaks >= bins)
        & (peaks < 2 * bins)
    ] - bins

    if len(peaks) == 0:

        peaks = np.array([
            np.argmax(smoothed)
        ])

    maximum = smoothed.max()

    candidates = []

    grid = np.arange(bins) * bin_width

    # Score each possible tonic pitch class.

    for peak in peaks:

        tonic_cents = peak * bin_width

        sa_score = (
            smoothed[peak] / maximum
        )

        fifth_distance = circular_distance(
            grid,
            (tonic_cents + 701.955) % 1200
        )

        fifth_index = np.argmin(
            fifth_distance
        )

        pa_score = (
            smoothed[fifth_index] / maximum
        )

        relative = (
            cents - tonic_cents
        ) % 1200

        deviation = np.abs(
            (relative + 50) % 100 - 50
        )

        alignment = np.average(
            np.exp(
                -0.5 * (deviation / 25) ** 2
            ),
            weights=weights
        )

        score = (
            0.55 * sa_score
            + 0.25 * pa_score
            + 0.20 * alignment
        )

        base_frequency = (
            REFERENCE_FREQUENCY
            * 2 ** (tonic_cents / 1200)
        )

        # Enumerate octave-equivalent tonic values.

        octave_options = []

        for octave in range(-4, 8):

            frequency = (
                base_frequency * 2 ** octave
            )

            if min_tonic <= frequency <= max_tonic:

                octave_options.append(
                    float(frequency)
                )

        if not octave_options:
            continue

        candidates.append({
            "pitch_class_cents": float(
                tonic_cents
            ),

            "frequency_options":
                octave_options,

            "score": float(score),

            "sa_prominence": float(
                sa_score
            ),

            "pa_prominence": float(
                pa_score
            ),

            "pitch_alignment": float(
                alignment
            )
        })

    candidates.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    candidates = candidates[:top_k]

    margin = None

    if len(candidates) >= 2:

        margin = (
            candidates[0]["score"]
            - candidates[1]["score"]
        )

    return {
        "status": (
            "success"
            if candidates
            else "insufficient_evidence"
        ),

        "method":
            "pitch_class_relationship_heuristic",

        "valid_frames": len(pitch),

        "candidates": candidates,

        "score_margin": margin,

        "histogram": histogram,

        "smoothed_histogram": smoothed,

        "bin_width_cents": bin_width
    }
