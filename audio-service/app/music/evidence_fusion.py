
import numpy as np


def aggregate_evidence(
    ml_predictions,
    scale_result,
    tie_tolerance=1e-6
):

    ml_predictions = list(ml_predictions)

    if scale_result.get("status") != "success":

        return {
            "status": "insufficient_musical_evidence",
            "ml_predictions": ml_predictions,
            "musical_predictions": [],
            "agreement": None,
            "candidates": []
        }

    musical_predictions = (
        scale_result["predictions"]
    )

    if not musical_predictions:

        return {
            "status": "insufficient_musical_evidence",
            "ml_predictions": ml_predictions,
            "musical_predictions": [],
            "agreement": None,
            "candidates": []
        }

    best_score = (
        musical_predictions[0]["compatibility"]
    )

    musical_leaders = [
        item["raga"]
        for item in musical_predictions
        if np.isclose(
            item["compatibility"],
            best_score,
            atol=tie_tolerance,
            rtol=0
        )
    ]

    musical_lookup = {
        item["raga"]: item
        for item in musical_predictions
    }

    ml_lookup = {
        item["raga"]: {
            "rank": rank,
            **item
        }
        for rank, item in enumerate(
            ml_predictions, start=1
        )
    }

    candidate_names = list(
        dict.fromkeys(
            list(ml_lookup)
            + list(musical_lookup)
        )
    )

    candidates = []

    for name in candidate_names:

        ml = ml_lookup.get(name)

        musical = musical_lookup.get(name)

        candidates.append({
            "raga": name,

            "ml_rank": (
                ml["rank"]
                if ml is not None
                else None
            ),

            "ml_evidence": ml,

            "musical_evidence": musical,

            "knowledge_available": (
                musical is not None
            ),

            "musical_leader": (
                name in musical_leaders
            )
        })

    ml_leader = (
        ml_predictions[0]["raga"]
        if ml_predictions
        else None
    )

    if ml_leader is None:

        agreement = None

        status = "ml_evidence_unavailable"

    elif ml_leader not in musical_lookup:

        agreement = None

        status = "knowledge_base_incomplete"

    elif ml_leader in musical_leaders:

        agreement = True

        status = (
            "agreement"
            if len(musical_leaders) == 1
            else "ambiguous_agreement"
        )

    else:

        agreement = False

        status = "engine_disagreement"

    return {
        "status": status,
        "agreement": agreement,
        "ml_leader": ml_leader,
        "musical_leaders": musical_leaders,
        "ml_predictions": ml_predictions,
        "musical_predictions": musical_predictions,
        "candidates": candidates
    }
