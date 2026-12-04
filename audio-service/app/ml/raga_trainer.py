
import numpy as np

from sklearn.base import clone

from sklearn.ensemble import (
    RandomForestClassifier
)

from sklearn.svm import SVC

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import (
    StandardScaler
)

from sklearn.model_selection import (
    StratifiedGroupKFold
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score
)


RANDOM_STATE = 42


def create_models():

    return {

        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "svm": Pipeline([

            (
                "scaler",
                StandardScaler()
            ),

            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=10,
                    gamma="scale"
                )
            )
        ])
    }


def create_validated_splits(X, y, groups):

    all_classes = set(y)

    # Try fewer folds if full class coverage
    # is not feasible with five folds.

    for n_splits in [5, 4, 3, 2]:

        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=RANDOM_STATE
        )

        splits = list(
            splitter.split(X, y, groups)
        )

        valid = True

        for train_idx, test_idx in splits:

            train_classes = set(y[train_idx])
            test_classes = set(y[test_idx])

            train_artists = set(groups[train_idx])
            test_artists = set(groups[test_idx])

            if train_artists & test_artists:
                raise RuntimeError("Artist leakage")

            if (
                train_classes != all_classes
                or test_classes != all_classes
            ):
                valid = False
                break

        if valid:
            return splits

    raise ValueError(
        "Could not find grouped folds with "
        "complete class coverage. Inspect "
        "artist distribution for each raga."
    )


def evaluate_model(
    model,
    X,
    y,
    groups,
    splits
):

    fold_results = []

    predictions = np.empty(
        len(y),
        dtype=object
    )

    for fold, (train_idx, test_idx) in enumerate(
        splits,
        start=1
    ):

        estimator = clone(model)

        estimator.fit(
            X[train_idx],
            y[train_idx]
        )

        predicted = estimator.predict(
            X[test_idx]
        )

        predictions[test_idx] = predicted

        accuracy = accuracy_score(
            y[test_idx],
            predicted
        )

        macro_f1 = f1_score(
            y[test_idx],
            predicted,
            average="macro",
            zero_division=0
        )

        balanced_accuracy = (
            balanced_accuracy_score(
                y[test_idx],
                predicted
            )
        )

        result = {
            "fold": fold,
            "train_samples": len(train_idx),
            "test_samples": len(test_idx),
            "train_artists": len(
                set(groups[train_idx])
            ),
            "test_artists": len(
                set(groups[test_idx])
            ),
            "accuracy": float(accuracy),
            "macro_f1": float(macro_f1),
            "balanced_accuracy": float(
                balanced_accuracy
            )
        }

        fold_results.append(result)

        print(
            f"Fold {fold}: "
            f"Accuracy={accuracy:.4f}, "
            f"Macro F1={macro_f1:.4f}"
        )

    accuracies = [
        row["accuracy"]
        for row in fold_results
    ]

    f1_scores = [
        row["macro_f1"]
        for row in fold_results
    ]

    return {
        "fold_results": fold_results,
        "mean_accuracy": float(
            np.mean(accuracies)
        ),
        "std_accuracy": float(
            np.std(accuracies)
        ),
        "mean_macro_f1": float(
            np.mean(f1_scores)
        ),
        "pooled_accuracy": float(
            accuracy_score(y, predictions)
        ),
        "pooled_macro_f1": float(
            f1_score(
                y,
                predictions,
                average="macro",
                zero_division=0
            )
        ),
        "predictions": predictions
    }
