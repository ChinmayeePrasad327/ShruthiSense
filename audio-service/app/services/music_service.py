
from app.music.stable_swara import (
    extract_stable_swaras
)

from app.music.scale_matcher import (
    rank_raga_scales
)

from app.music.sequence_matcher import (
    evaluate_scale_sequence
)

from app.music.raga_knowledge import (
    get_raga
)


class MusicService:

    def __init__(self):

        self.conservative_config = {
            "min_duration": 0.08,
            "tolerance_cents": 45,
            "max_velocity": 250
        }

        self.sequence_config = {
            "min_duration": 0.08,
            "tolerance_cents": 45,
            "max_velocity": 500
        }

    def analyze(
        self,
        frequencies,
        timestamps,
        tonic,
        target_raga=None
    ):

        conservative = extract_stable_swaras(
            frequencies,
            timestamps,
            tonic,
            **self.conservative_config
        )

        melodic = extract_stable_swaras(
            frequencies,
            timestamps,
            tonic,
            **self.sequence_config
        )

        scale_result = rank_raga_scales(
            conservative["events"]
        )

        sequence_result = None

        if target_raga is not None:

            raga = get_raga(target_raga)

            sequence_result = (
                evaluate_scale_sequence(
                    melodic["events"],
                    raga
                )
            )

        warnings = []

        if conservative["stable_coverage"] < 0.20:

            warnings.append(
                "Limited conservative swara evidence."
            )

        if conservative["total_events"] < 5:

            warnings.append(
                "Too few stable swara events."
            )

        if scale_result["status"] != "success":

            warnings.append(
                "Scale compatibility could not "
                "be determined."
            )

        return {
            "tonic": float(tonic),

            "mode": (
                "practice"
                if target_raga is not None
                else "discovery"
            ),

            "conservative_analysis": conservative,

            "melodic_analysis": melodic,

            "scale_analysis": scale_result,

            "sequence_analysis": sequence_result,

            "warnings": warnings
        }
