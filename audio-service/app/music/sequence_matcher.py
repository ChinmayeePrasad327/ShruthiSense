
import numpy as np


def align_sequences(expected, observed):

    expected = list(expected)
    observed = list(observed)

    m = len(expected)
    n = len(observed)

    dp = np.zeros(
        (m + 1, n + 1),
        dtype=int
    )

    dp[:, 0] = np.arange(m + 1)
    dp[0, :] = np.arange(n + 1)

    # Build dynamic programming matrix.

    for i in range(1, m + 1):

        for j in range(1, n + 1):

            cost = int(
                expected[i - 1] != observed[j - 1]
            )

            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + cost
            )

    # Traceback to recover alignment.

    alignment = []

    i, j = m, n

    while i > 0 or j > 0:

        if i > 0 and j > 0:

            cost = int(
                expected[i - 1] != observed[j - 1]
            )

            if (
                dp[i, j]
                == dp[i - 1, j - 1] + cost
            ):

                alignment.append({
                    "expected": expected[i - 1],
                    "observed": observed[j - 1],
                    "operation": (
                        "match"
                        if cost == 0
                        else "substitution"
                    )
                })

                i -= 1
                j -= 1

                continue

        if (
            i > 0
            and dp[i, j] == dp[i - 1, j] + 1
        ):

            alignment.append({
                "expected": expected[i - 1],
                "observed": None,
                "operation": "deletion"
            })

            i -= 1

        else:

            alignment.append({
                "expected": None,
                "observed": observed[j - 1],
                "operation": "insertion"
            })

            j -= 1

    alignment.reverse()

    distance = int(dp[m, n])

    counts = {
        operation: sum(
            item["operation"] == operation
            for item in alignment
        )
        for operation in [
            "match",
            "substitution",
            "deletion",
            "insertion"
        ]
    }

    similarity = (
        1 - distance / max(m, n)
        if max(m, n) > 0
        else 1.0
    )

    return {
        "edit_distance": distance,
        "similarity": similarity,
        "alignment": alignment,
        "operation_counts": counts,
        "expected_length": m,
        "observed_length": n
    }


def events_to_sequence(events):

    # Collapse consecutive duplicate candidates.
    # Preserve octave information.

    sequence = []

    for event in events:

        note = int(event["semitone"])

        if not sequence or sequence[-1] != note:
            sequence.append(note)

    return sequence


def evaluate_scale_sequence(events, raga):

    expected = (
        raga.arohana
        + raga.avarohana[1:]
    )

    observed = events_to_sequence(events)

    if not observed:

        return {
            "status": "insufficient_evidence",
            "raga": raga.name
        }

    result = align_sequences(
        expected,
        observed
    )

    return {
        "status": "success",
        "raga": raga.name,
        "expected_sequence": list(expected),
        "observed_sequence": observed,
        **result
    }
