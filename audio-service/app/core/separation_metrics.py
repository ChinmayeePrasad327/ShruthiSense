
import numpy as np


def rms(signal):

    signal = np.asarray(signal, dtype=np.float64)

    return float(
        np.sqrt(np.mean(signal ** 2))
    )


def si_sdr(reference, estimate, eps=1e-12):

    reference = np.asarray(
        reference,
        dtype=np.float64
    )

    estimate = np.asarray(
        estimate,
        dtype=np.float64
    )

    if reference.shape != estimate.shape:
        raise ValueError("Signal shapes must match.")

    if reference.size == 0:
        raise ValueError("Empty signal.")

    if not (
        np.isfinite(reference).all()
        and np.isfinite(estimate).all()
    ):
        raise ValueError("Non-finite audio values.")

    # Remove DC offset independently per channel.

    reference = reference - np.mean(
        reference, axis=0, keepdims=True
    )

    estimate = estimate - np.mean(
        estimate, axis=0, keepdims=True
    )

    reference = reference.ravel()
    estimate = estimate.ravel()

    reference_energy = np.dot(
        reference, reference
    )

    estimate_energy = np.dot(
        estimate, estimate
    )

    if reference_energy < eps:
        raise ValueError("Silent reference signal.")

    if estimate_energy < eps:
        return -np.inf

    # Project estimated signal onto reference.

    alpha = (
        np.dot(estimate, reference)
        / reference_energy
    )

    target = alpha * reference

    distortion = estimate - target

    target_energy = np.dot(target, target)

    distortion_energy = np.dot(
        distortion, distortion
    )

    if target_energy < eps:
        return -np.inf

    if distortion_energy < eps:
        return np.inf

    return float(
        10 * np.log10(
            target_energy / distortion_energy
        )
    )


def reconstruction_error(
    mixture,
    vocals,
    accompaniment
):

    mixture = np.asarray(
        mixture, dtype=np.float64
    )

    vocals = np.asarray(
        vocals, dtype=np.float64
    )

    accompaniment = np.asarray(
        accompaniment, dtype=np.float64
    )

    if not (
        mixture.shape
        == vocals.shape
        == accompaniment.shape
    ):
        raise ValueError("Signal shapes must match.")

    residual = mixture - (
        vocals + accompaniment
    )

    original_rms = rms(mixture)

    if original_rms < 1e-12:
        raise ValueError("Silent mixture.")

    residual_rms = rms(residual)

    return {
        "residual_rms": residual_rms,
        "relative_error": (
            residual_rms / original_rms
        ),
        "error_percentage": (
            100 * residual_rms / original_rms
        )
    }


def pitch_agreement(
    reference,
    estimate,
    tolerance_cents=50
):

    reference = np.asarray(
        reference, dtype=float
    )

    estimate = np.asarray(
        estimate, dtype=float
    )

    if reference.shape != estimate.shape:
        raise ValueError("Pitch shapes must match.")

    ref_voiced = (
        np.isfinite(reference)
        & (reference > 0)
    )

    est_voiced = (
        np.isfinite(estimate)
        & (estimate > 0)
    )

    both_voiced = ref_voiced & est_voiced

    ref_count = int(ref_voiced.sum())

    if ref_count == 0:
        raise ValueError("No voiced reference frames.")

    errors = 1200 * np.log2(
        estimate[both_voiced]
        / reference[both_voiced]
    )

    absolute_errors = np.abs(errors)

    chroma_errors = np.abs(
        (errors + 600) % 1200 - 600
    )

    correct_pitch = int(
        (absolute_errors <= tolerance_cents).sum()
    )

    correct_chroma = int(
        (chroma_errors <= tolerance_cents).sum()
    )

    ref_unvoiced = ~ref_voiced

    unvoiced_count = int(
        ref_unvoiced.sum()
    )

    false_voiced = int(
        (ref_unvoiced & est_voiced).sum()
    )

    return {
        "reference_voiced_frames": ref_count,

        "jointly_voiced_frames":
            int(both_voiced.sum()),

        "raw_pitch_accuracy":
            100 * correct_pitch / ref_count,

        "raw_chroma_accuracy":
            100 * correct_chroma / ref_count,

        "voiced_recall":
            100 * both_voiced.sum() / ref_count,

        "false_voiced_rate": (
            100 * false_voiced / unvoiced_count
            if unvoiced_count > 0
            else None
        ),

        "median_absolute_error_cents": (
            float(np.median(absolute_errors))
            if len(absolute_errors) > 0
            else None
        )
    }
