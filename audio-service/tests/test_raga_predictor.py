
import numpy as np
import pandas as pd

from app.ml.dataset_loader import PROJECT_ROOT

from app.ml.pitch_data_loader import (
    load_pitch_file,
    load_tonic_file
)

from app.ml.raga_predictor import RagaPredictor


processed_dir = (
    PROJECT_ROOT / "datasets" / "processed"
)

metadata = pd.read_csv(
    processed_dir / "carnatic_metadata.csv"
)

training_features = pd.read_csv(
    processed_dir / "raga_features_v3.csv"
)

predictor = RagaPredictor()

print("Model loaded:", predictor.experiment)
print("Supported classes:", len(predictor.classes))
print("Input dimensions:", len(predictor.feature_columns))

selected_ragas = [
    "Mōhanaṁ",
    "Madhyamāvati",
    "Śrī",
    "Kānaḍa",
    "Yadukula kāṁbōji"
]

for raga in selected_ragas:

    row = metadata[
        metadata["raga_name"] == raga
    ].iloc[0]

    pitch = load_pitch_file(
        row["pitch_path"]
    )

    tonic = load_tonic_file(
        row["tonic_fine_path"]
    )

    extracted = predictor.extract_features(
        pitch["frequencies"],
        pitch["timestamps"],
        tonic
    )

    inference_vector = extracted["feature_vector"]

    stored_row = training_features[
        training_features["mbid"] == row["mbid"]
    ].iloc[0]

    stored_vector = stored_row[
        predictor.feature_columns
    ].to_numpy(dtype=float)

    difference = np.max(
        np.abs(
            inference_vector - stored_vector
        )
    )

    assert np.allclose(
        inference_vector,
        stored_vector,
        atol=1e-10,
        rtol=1e-8
    ), "Training-inference feature mismatch"

    stored_prediction = predictor.predict_vector(
        stored_vector
    )

    result = predictor.predict_from_pitch(
        pitch["frequencies"],
        pitch["timestamps"],
        tonic,
        top_k=5
    )

    assert (
        stored_prediction["predicted_raga"]
        == result["predicted_raga"]
    )

    print("\n" + "=" * 50)

    print("Actual raga:", raga)
    print("Recording:", row["recording"])

    print(
        "Maximum feature difference:",
        difference
    )

    print("Feature consistency: PASSED")

    print("\nTop 5 predictions:")

    for prediction in result["predictions"]:

        print(
            prediction["rank"],
            prediction["raga"],
            f'{prediction["score_percentage"]:.2f}%'
        )

    print("Warnings:", result["warnings"])


print("\nAll inference consistency tests PASSED")

print(
    "Note: These recordings were included in "
    "final model training. This is an integration "
    "test, not independent accuracy evaluation."
)
