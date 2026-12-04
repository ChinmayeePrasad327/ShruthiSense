
from dataclasses import dataclass


@dataclass(frozen=True)
class RagaDefinition:

    name: str
    arohana: tuple[int, ...]
    avarohana: tuple[int, ...]
    swara_names: tuple[str, ...]

    @property
    def pitch_classes(self):

        return frozenset(
            note % 12
            for note in (
                self.arohana + self.avarohana
            )
        )


RAGA_KNOWLEDGE = {

    "Mōhanaṁ": RagaDefinition(
        name="Mōhanaṁ",
        arohana=(0, 2, 4, 7, 9, 12),
        avarohana=(12, 9, 7, 4, 2, 0),
        swara_names=("S", "R2", "G3", "P", "D2")
    ),

    "Haṁsadhvani": RagaDefinition(
        name="Haṁsadhvani",
        arohana=(0, 2, 4, 7, 11, 12),
        avarohana=(12, 11, 7, 4, 2, 0),
        swara_names=("S", "R2", "G3", "P", "N3")
    ),

    "Madhyamāvati": RagaDefinition(
        name="Madhyamāvati",
        arohana=(0, 2, 5, 7, 10, 12),
        avarohana=(12, 10, 7, 5, 2, 0),
        swara_names=("S", "R2", "M1", "P", "N2")
    ),

    "Śuddha sāvēri": RagaDefinition(
        name="Śuddha sāvēri",
        arohana=(0, 2, 5, 7, 9, 12),
        avarohana=(12, 9, 7, 5, 2, 0),
        swara_names=("S", "R2", "M1", "P", "D2")
    ),

    "Hindōḷaṁ": RagaDefinition(
        name="Hindōḷaṁ",
        arohana=(0, 3, 5, 8, 10, 12),
        avarohana=(12, 10, 8, 5, 3, 0),
        swara_names=("S", "G2", "M1", "D1", "N2")
    ),

    "Kalyāṇi": RagaDefinition(
        name="Kalyāṇi",
        arohana=(0, 2, 4, 6, 7, 9, 11, 12),
        avarohana=(12, 11, 9, 7, 6, 4, 2, 0),
        swara_names=(
            "S", "R2", "G3", "M2",
            "P", "D2", "N3"
        )
    ),

    "Śankarābharaṇaṁ": RagaDefinition(
        name="Śankarābharaṇaṁ",
        arohana=(0, 2, 4, 5, 7, 9, 11, 12),
        avarohana=(12, 11, 9, 7, 5, 4, 2, 0),
        swara_names=(
            "S", "R2", "G3", "M1",
            "P", "D2", "N3"
        )
    ),

    "Varāḷi": RagaDefinition(
        name="Varāḷi",
        arohana=(0, 3, 1, 3, 6, 7, 8, 11, 12),
        avarohana=(12, 11, 8, 7, 6, 3, 1, 0),
        swara_names=(
            "S", "R1", "G1", "M2",
            "P", "D1", "N3"
        )
    )
}

# Varali uses G1, corresponding to pitch class 2.
# Correct the sequence representation accordingly.

RAGA_KNOWLEDGE["Varāḷi"] = RagaDefinition(
    name="Varāḷi",
    arohana=(0, 2, 1, 2, 6, 7, 8, 11, 12),
    avarohana=(12, 11, 8, 7, 6, 2, 1, 0),
    swara_names=(
        "S", "R1", "G1", "M2",
        "P", "D1", "N3"
    )
)


def get_raga(name: str):

    if name not in RAGA_KNOWLEDGE:
        raise ValueError(f"Unknown raga: {name}")

    return RAGA_KNOWLEDGE[name]


def list_ragas():

    return list(RAGA_KNOWLEDGE.values())
