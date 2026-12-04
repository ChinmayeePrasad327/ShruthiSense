
import numpy as np
import joblib

from pathlib import Path

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.raga_features import (
    extract_pitch_histogram
)

from app.ml.melodic_features import (
    extract_transition_features
)

from app.ml.phrase_features import (
    extract_phrase_features
)


DEFAULT_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "raga_rf_E5c_multiresolution.joblib"
)


class RagaPredictor:

    def __init__(self, model_path=DEFAULT_MODEL_PATH):

        self.model_path = Path(model_path)

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        artifact = joblib.load(self.model_path)

        self.model = artifact["model"]

        self.feature_columns = list(
            artifact["feature_columns"]
        )

        self.classes = self.model.classes_

        self.experiment = artifact.get(
            "experiment", "unknown"
        )

        self.histogram_bins = artifact.get(
            "histogram_bins", 120
        )

        self.bigram_min_duration = artifact.get(
            "bigram_min_duration", 0.05
        )

        self.trigram_thresholds = artifact.get(
            "trigram_thresholds_ms", [20, 50]
        )

        if len(self.feature_columns) != 3720:
            raise ValueError(
                "Unexpected model feature schema"
            )

        if len(set(self.feature_columns)) != 3720:
            raise ValueError("Duplicate feature names")

        if self.model.n_features_in_ != 3720:
            raise ValueError("Model dimension mismatch")

        if len(self.classes) != 40:
            raise ValueError("Unexpected class count")


    def extract_features(
        self,
        frequencies,
        timestamps,
        tonic
    ):

        frequencies = np.asarray(
            frequencies, dtype=float
        )

        timestamps = np.asarray(
            timestamps, dtype=float
        )

        if frequencies.ndim != 1:
            raise ValueError("Expected 1D pitch array")

        if timestamps.ndim != 1:
            raise ValueError("Expected 1D timestamps")

        if len(frequencies) != len(timestamps):
            raise ValueError("Pitch timestamp mismatch")

        if len(frequencies) < 2:
            raise ValueError("Insufficient pitch frames")

        if not np.all(np.isfinite(timestamps)):
            raise ValueError("Invalid timestamps")

        if np.any(np.diff(timestamps) <= 0):
            raise ValueError("Timestamps must increase")

        if not np.isfinite(tonic) or tonic <= 0:
            raise ValueError("Invalid tonic")

        valid = (
            np.isfinite(frequencies)
            & (frequencies > 0)
        )

        if not np.any(valid):
            raise ValueError("No valid pitch detected")

        features = {}

        # 1. Pitch histogram

        histogram = extract_pitch_histogram(
            frequencies,
            tonic,
            bins=self.histogram_bins
        )

        for i, value in enumerate(histogram):

            features[
                f"pitch_bin_{i:03d}"
            ] = value

        # 2. Bigram transitions

        transitions = extract_transition_features(
            frequencies,
            timestamps,
            tonic,
            min_duration=self.bigram_min_duration
        )

        matrix = transitions["normalized_matrix"]

        for i in range(12):
            for j in range(12):

                features[
                    f"transition_{i:02d}_{j:02d}"
                ] = matrix[i, j]

        # 3. Multi-resolution trigrams

        phrase_diagnostics = {}

        for threshold in self.trigram_thresholds:

            phrases = extract_phrase_features(
                frequencies,
                timestamps,
                tonic,
                n=3,
                min_duration=threshold / 1000
            )

            vector = phrases["feature_vector"]

            for i, value in enumerate(vector):

                features[
                    f"trigram_{threshold}ms_{i:04d}"
                ] = value

            phrase_diagnostics[
                f"{threshold}ms"
            ] = {
                "total_phrases":
                    phrases["total_phrases"],
                "unique_phrases":
                    phrases["unique_phrases"]
            }

        # 4. Validate the feature schema

        missing = set(self.feature_columns) - set(features)

        unexpected = set(features) - set(self.feature_columns)

        if missing or unexpected:
            raise ValueError(
                f"Feature schema mismatch. "
                f"Missing={len(missing)}, "
                f"Unexpected={len(unexpected)}"
            )

        # 5. Preserve exact training column order

        vector = np.array(
            [
                features[column]
                for column in self.feature_columns
            ],
            dtype=float
        )

        if vector.shape != (3720,):
            raise RuntimeError(
                "Unexpected feature vector dimensions"
            )

        if not np.all(np.isfinite(vector)):
            raise RuntimeError(
                "Non-finite inference features"
            )

        return {
            "feature_vector": vector,
            "total_frames": len(frequencies),
            "voiced_frames": int(valid.sum()),
            "voiced_percentage": float(
                valid.mean() * 100
            ),
            "total_transitions":
                transitions["total_transitions"],
            "phrase_diagnostics": phrase_diagnostics
        }


    def predict_vector(self, feature_vector, top_k=5):

        vector = np.asarray(
            feature_vector, dtype=float
        )

        if vector.shape != (len(self.feature_columns),):
            raise ValueError("Invalid feature dimensions")

        if not np.all(np.isfinite(vector)):
            raise ValueError("Invalid feature values")

        if not isinstance(top_k, int):
            raise ValueError("top_k must be an integer")

        if not 1 <= top_k <= len(self.classes):
            raise ValueError("Invalid top_k")

        probabilities = self.model.predict_proba(
            vector.reshape(1, -1)
        )[0]

        indices = np.argsort(
            -probabilities,
            kind="stable"
        )[:top_k]

        predictions = [
            {
                "rank": rank,
                "raga": str(self.classes[index]),
                "score": float(probabilities[index]),
                "score_percentage": float(
                    probabilities[index] * 100
                )
            }
            for rank, index in enumerate(
                indices, start=1
            )
        ]

        return {
            "model": self.experiment,
            "predicted_raga": predictions[0]["raga"],
            "predictions": predictions
        }


    def predict_from_pitch(
        self,
        frequencies,
        timestamps,
        tonic,
        top_k=5
    ):

        extracted = self.extract_features(
            frequencies,
            timestamps,
            tonic
        )

        prediction = self.predict_vector(
            extracted["feature_vector"],
            top_k=top_k
        )

        warnings = []

        if extracted["voiced_percentage"] < 30:
            warnings.append(
                "Low voiced pitch coverage."
            )

        if extracted["total_transitions"] < 10:
            warnings.append(
                "Limited melodic transition information."
            )

        for threshold, stats in (
            extracted["phrase_diagnostics"].items()
        ):

            if stats["total_phrases"] < 10:

                warnings.append(
                    f"Limited phrase information "
                    f"at {threshold} resolution."
                )

        return {
            **prediction,
            "tonic_frequency": float(tonic),
            "diagnostics": {
                key: value
                for key, value in extracted.items()
                if key != "feature_vector"
            },
            "warnings": warnings
        }
