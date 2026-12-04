
from app.ml.transition_builder import (
    build_transition_dataset
)


if __name__ == "__main__":

    build_transition_dataset(
        min_duration=0.05
    )
