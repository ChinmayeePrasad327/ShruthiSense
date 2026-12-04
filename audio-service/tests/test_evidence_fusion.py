
from app.music.evidence_fusion import (
    aggregate_evidence
)


scale_result = {
    "status": "success",
    "predictions": [
        {
            "raga": "Mōhanaṁ",
            "compatibility": 1.0
        },
        {
            "raga": "Varāḷi",
            "compatibility": 0.6
        }
    ]
}


# Test 1: Agreement

result = aggregate_evidence(
    [
        {"raga": "Mōhanaṁ", "score": 0.8},
        {"raga": "Varāḷi", "score": 0.2}
    ],
    scale_result
)

assert result["agreement"] is True
assert result["status"] == "agreement"

print("Engine agreement: PASSED")


# Test 2: Disagreement

result = aggregate_evidence(
    [
        {"raga": "Varāḷi", "score": 0.8},
        {"raga": "Mōhanaṁ", "score": 0.2}
    ],
    scale_result
)

assert result["agreement"] is False

assert (
    result["status"]
    == "engine_disagreement"
)

print("Engine disagreement: PASSED")


# Test 3: Incomplete knowledge base

result = aggregate_evidence(
    [
        {"raga": "Unknown Raga", "score": 0.8}
    ],
    scale_result
)

assert result["agreement"] is None

assert (
    result["status"]
    == "knowledge_base_incomplete"
)

print("Incomplete knowledge base: PASSED")


# Test 4: Missing musical evidence

result = aggregate_evidence(
    [
        {"raga": "Mōhanaṁ", "score": 0.8}
    ],
    {
        "status": "insufficient_evidence",
        "predictions": []
    }
)

assert result["agreement"] is None

print("Missing evidence: PASSED")


# Test 5: Tied musical leaders

result = aggregate_evidence(
    [
        {"raga": "Mōhanaṁ", "score": 0.8}
    ],
    {
        "status": "success",
        "predictions": [
            {
                "raga": "Mōhanaṁ",
                "compatibility": 1.0
            },
            {
                "raga": "Śuddha sāvēri",
                "compatibility": 1.0
            }
        ]
    }
)

assert result["status"] == "ambiguous_agreement"

assert len(result["musical_leaders"]) == 2

print("Ambiguous musical evidence: PASSED")

print("\nAll evidence aggregation tests PASSED")
