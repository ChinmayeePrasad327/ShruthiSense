
import numpy as np

from app.ml.continuous_features import (
    extract_continuous_features,
    FEATURE_NAMES
)


TONIC = 196.0

FRAME_RATE = 225

timestamps = np.arange(
    0, 3, 1 / FRAME_RATE
)


def cents_to_frequency(cents, tonic=TONIC):

    return tonic * (
        2.0 ** (np.asarray(cents) / 1200)
    )


def analyze(cents, tonic=TONIC):

    frequencies = cents_to_frequency(
        cents, tonic
    )

    result = extract_continuous_features(
        frequencies,
        timestamps,
        tonic
    )

    features = dict(zip(
        FEATURE_NAMES,
        result["feature_vector"]
    ))

    assert result["feature_vector"].shape == (60,)

    assert np.all(
        np.isfinite(result["feature_vector"])
    )

    assert result["has_valid_windows"]

    return result, features


# Test 1: Stable pitch

stable = np.full(
    len(timestamps), 200.0
)

stable_result, stable_features = analyze(
    stable
)

assert stable_features[
    "continuous_excursion_mean"
] < 1e-6

assert stable_features[
    "continuous_mean_abs_velocity_mean"
] < 1e-6

assert stable_features[
    "continuous_stable_ratio_mean"
] > 0.99

print("Stable pitch: PASSED")


# Test 2: Oscillatory pitch

oscillation = (
    200
    + 100 * np.sin(
        2 * np.pi * 4 * timestamps
    )
)

osc_result, osc_features = analyze(
    oscillation
)

assert osc_features[
    "continuous_excursion_mean"
] > 180

assert osc_features[
    "continuous_peak_rate_mean"
] > 0

assert osc_features[
    "continuous_direction_consistency_mean"
] < 0.2

print("Oscillatory movement: PASSED")


# Test 3: Ascending glide

ascending = 200 + 200 * timestamps

asc_result, asc_features = analyze(
    ascending
)

assert asc_features[
    "continuous_net_change_mean"
] > 0

assert asc_features[
    "continuous_direction_consistency_mean"
] > 0.99

print("Ascending glide: PASSED")


# Test 4: Descending glide

descending = 800 - 200 * timestamps

desc_result, desc_features = analyze(
    descending
)

assert desc_features[
    "continuous_net_change_mean"
] < 0

assert desc_features[
    "continuous_direction_consistency_mean"
] > 0.99

print("Descending glide: PASSED")


# Test 5: Tonic invariance

shifted_result, _ = analyze(
    oscillation,
    tonic=261.63
)

assert np.allclose(
    osc_result["feature_vector"],
    shifted_result["feature_vector"],
    atol=1e-5,
    rtol=1e-5
)

print("Tonic invariance: PASSED")


# Test 6: Silence must not be interpolated

frequencies = np.full(
    len(timestamps), TONIC
)

frequencies[
    (timestamps >= 1.0)
    & (timestamps < 2.0)
] = 0

silent_result = extract_continuous_features(
    frequencies,
    timestamps,
    TONIC
)

assert silent_result["voiced_regions"] == 2

assert silent_result["total_windows"] < (
    stable_result["total_windows"]
)

assert np.max(
    np.abs(
        silent_result["window_descriptors"][:, 0]
    )
) < 1e-6

print("Silence handling: PASSED")


# Test 7: Insufficient voiced duration

short_t = np.arange(
    0, 0.1, 1 / FRAME_RATE
)

short_f = np.full(
    len(short_t), TONIC
)

short_result = extract_continuous_features(
    short_f,
    short_t,
    TONIC
)

assert short_result["total_windows"] == 0

assert not short_result["has_valid_windows"]

assert np.all(
    short_result["feature_vector"] == 0
)

print("Insufficient duration handling: PASSED")


# Test 8: Timestamp discontinuity

gap_t = timestamps.copy()

gap_t[300:] += 1.0

gap_result = extract_continuous_features(
    np.full(len(gap_t), TONIC),
    gap_t,
    TONIC
)

assert gap_result["voiced_regions"] == 2

print("Timestamp gap handling: PASSED")


# Test 9: Sampling-rate robustness

t_low = np.arange(0, 3, 1 / 86.1328125)

c_low = (
    200
    + 100 * np.sin(
        2 * np.pi * 4 * t_low
    )
)

low_result = extract_continuous_features(
    cents_to_frequency(c_low),
    t_low,
    TONIC
)

low_features = dict(zip(
    FEATURE_NAMES,
    low_result["feature_vector"]
))

for feature in [
    "continuous_excursion_mean",
    "continuous_mean_abs_velocity_mean"
]:

    reference = osc_features[feature]

    measured = low_features[feature]

    relative_error = (
        abs(reference - measured)
        / abs(reference)
    )

    print(
        feature,
        "| Relative difference:",
        round(relative_error * 100, 3),
        "%"
    )

    assert relative_error < 0.10

print("Sampling-rate robustness: PASSED")


print("\nAll continuous feature tests PASSED")

print("\n----- Synthetic Descriptor Comparison -----")

for name, features in [
    ("Stable", stable_features),
    ("Oscillation", osc_features),
    ("Ascending", asc_features),
    ("Descending", desc_features)
]:

    print(f"\n{name}")

    for feature in [
        "continuous_excursion_mean",
        "continuous_mean_abs_velocity_mean",
        "continuous_rms_acceleration_mean",
        "continuous_direction_consistency_mean",
        "continuous_peak_rate_mean",
        "continuous_stable_ratio_mean"
    ]:

        print(
            feature,
            round(features[feature], 4)
        )
