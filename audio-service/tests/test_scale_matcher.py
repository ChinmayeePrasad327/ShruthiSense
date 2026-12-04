
import numpy as np

from app.music.raga_knowledge import (
    RAGA_KNOWLEDGE
)

from app.music.stable_swara import (
    extract_stable_swaras
)

from app.music.scale_matcher import (
    rank_raga_scales
)


def generate_scale(
    notes,
    tonic=196.0,
    frame_rate=100,
    note_duration=0.6,
    silence_duration=0.08
):

    frequencies = []

    for note in notes:

        frequency = (
            tonic * 2 ** (note / 12)
        )

        frequencies.extend(
            [frequency] *
            round(frame_rate * note_duration)
        )

        frequencies.extend(
            [np.nan] *
            round(frame_rate * silence_duration)
        )

    frequencies = np.asarray(frequencies)

    timestamps = (
        np.arange(len(frequencies))
        / frame_rate
    )

    return frequencies, timestamps


def main():

    for name, raga in RAGA_KNOWLEDGE.items():

        notes = (
            raga.arohana
            + raga.avarohana[1:]
        )

        frequencies, timestamps = (
            generate_scale(notes)
        )

        stable = extract_stable_swaras(
            frequencies,
            timestamps,
            tonic=196
        )

        result = rank_raga_scales(
            stable["events"]
        )

        assert result["status"] == "success"

        predicted = result["predictions"][0]

        print("\nExpected:", name)
        print("Predicted:", predicted["raga"])

        print(
            "Compatibility:",
            round(
                predicted["compatibility"] * 100,
                2
            )
        )

        assert predicted["raga"] == name

        assert np.isclose(
            predicted["compatibility"], 1.0
        )

        print("PASSED")

    empty = rank_raga_scales([])

    assert (
        empty["status"]
        == "insufficient_evidence"
    )

    print("\nEmpty evidence: PASSED")

    print("\nAll scale tests PASSED")


if __name__ == "__main__":
    main()
