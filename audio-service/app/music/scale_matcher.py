
from app.music.raga_knowledge import (
    list_ragas
)


def rank_raga_scales(events):

    if not events:
        return {
            "status": "insufficient_evidence",
            "predictions": []
        }

    observed = {}

    for event in events:

        pitch_class = event["pitch_class"]
        duration = event["duration"]

        observed[pitch_class] = (
            observed.get(pitch_class, 0.0)
            + duration
        )

    total_duration = sum(
        observed.values()
    )

    if total_duration <= 0:
        return {
            "status": "insufficient_evidence",
            "predictions": []
        }

    observed_classes = set(observed)

    predictions = []

    for raga in list_ragas():

        expected = set(
            raga.pitch_classes
        )

        matched = (
            observed_classes & expected
        )

        unexpected = (
            observed_classes - expected
        )

        missing = (
            expected - observed_classes
        )

        matched_duration = sum(
            observed[note]
            for note in matched
        )

        precision = (
            matched_duration / total_duration
        )

        recall = (
            len(matched) / len(expected)
        )

        # Exploratory harmonic-mean score.

        score = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        predictions.append({
            "raga": raga.name,
            "compatibility": score,
            "duration_precision": precision,
            "scale_completeness": recall,
            "matched_pitch_classes":
                sorted(matched),
            "unexpected_pitch_classes":
                sorted(unexpected),
            "missing_pitch_classes":
                sorted(missing)
        })

    predictions.sort(
        key=lambda item: item["compatibility"],
        reverse=True
    )

    return {
        "status": "success",
        "observed_pitch_classes":
            sorted(observed_classes),
        "observed_durations": observed,
        "total_stable_duration":
            total_duration,
        "predictions": predictions
    }
