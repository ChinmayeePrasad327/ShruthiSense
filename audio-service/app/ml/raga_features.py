
import numpy as np


def normalize_pitch(
    frequencies: np.ndarray,
    tonic: float
):

    frequencies = np.asarray(
        frequencies,
        dtype=float
    )

    if not np.isfinite(tonic) or tonic <= 0:
        raise ValueError("Invalid tonic")

    valid_mask = (
        np.isfinite(frequencies)
        & (frequencies > 0)
    )

    cents = np.full(
        frequencies.shape,
        np.nan
    )

    cents[valid_mask] = (
        1200 * np.log2(
            frequencies[valid_mask] / tonic
        )
    )

    return cents


def extract_pitch_histogram(
    frequencies: np.ndarray,
    tonic: float,
    bins: int = 120
):

    if bins <= 0:
        raise ValueError("Invalid bin count")

    cents = normalize_pitch(
        frequencies,
        tonic
    )

    valid_cents = cents[np.isfinite(cents)]

    if valid_cents.size == 0:
        raise ValueError("No valid pitch frames")

    # Fold all octaves into one octave
    folded_cents = np.mod(
        valid_cents,
        1200
    )

    bin_width = 1200 / bins

    positions = folded_cents / bin_width

    left_bins = (
        np.floor(positions).astype(int)
    )

    right_bins = (left_bins + 1) % bins

    right_weights = positions - left_bins
    left_weights = 1 - right_weights

    histogram = np.zeros(
        bins,
        dtype=float
    )

    np.add.at(
        histogram,
        left_bins % bins,
        left_weights
    )

    np.add.at(
        histogram,
        right_bins,
        right_weights
    )

    # Normalize into a probability distribution
    histogram /= histogram.sum()

    return histogram
