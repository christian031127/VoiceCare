"""Speaker-independent baseline for cognitive-load classification from eGeMAPS.

Expected input columns:
    pid             Participant/speaker identifier used for grouped evaluation.
    cognitive_load  Target label, for example "low" or "high".
    <other columns> Numeric eGeMAPS acoustic features.
"""

from pathlib import Path

import matplotlib

matplotlib.use(
    "Agg"
)  # Use a non-interactive backend for matplotlib to avoid GUI issues in headless environments.
import matplotlib.pyplot as plt
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATASET_PATH = Path(__file__).with_name("voicecare_egemaps_dataset.csv")
GROUP_COLUMN = "pid"
TARGET_COLUMN = "cognitive_load"
RANDOM_STATE = 42
MAX_FOLDS = 5
TASK_TYPE = "three_class"  # Choose "binary" or "three_class".
MODEL_OUTPUT_PATH = Path(__file__).with_name("cognitive_load_model.pkl")

TASK_CLASSES = {
    "binary": ("low", "high"),
    "three_class": ("low", "medium", "high"),
}


def load_dataset(path: Path) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load the CSV and return numeric features, labels, and speaker groups."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path.resolve()}. Update DATASET_PATH."
        )

    data = pd.read_csv(path)
    required_columns = {GROUP_COLUMN, TARGET_COLUMN}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required column(s): {sorted(missing_columns)}"
        )

    if TASK_TYPE not in TASK_CLASSES:
        raise ValueError(
            f"Unsupported TASK_TYPE={TASK_TYPE!r}. " "Choose 'binary' or 'three_class'."
        )

    # Keep only the classes required for the selected experiment. In binary mode,
    # medium-load samples are deliberately excluded from both training and testing.
    selected_classes = TASK_CLASSES[TASK_TYPE]
    original_sample_count = len(data)
    data = data[data[TARGET_COLUMN].isin(selected_classes)].copy()
    data.reset_index(drop=True, inplace=True)
    if data.empty:
        raise ValueError(
            f"No samples remain after applying {TASK_TYPE!r} class filtering. "
            f"Expected classes: {list(selected_classes)}."
        )

    # Keep only numeric acoustic columns. The participant ID and target are metadata,
    # not input features, and must never be supplied to a classifier.
    feature_columns = [
        column
        for column in data.columns
        if column not in {GROUP_COLUMN, TARGET_COLUMN}
        and pd.api.types.is_numeric_dtype(data[column])
    ]
    if not feature_columns:
        raise ValueError("No numeric eGeMAPS feature columns were found.")

    features = data[feature_columns].copy()
    labels = data[TARGET_COLUMN].copy()
    groups = data[GROUP_COLUMN].copy()

    if labels.isna().any() or groups.isna().any():
        raise ValueError(
            "Target labels and participant IDs must not contain missing values."
        )
    present_classes = [label for label in selected_classes if label in set(labels)]
    if len(present_classes) < 2:
        raise ValueError(
            f"{TASK_TYPE!r} mode requires at least two present classes; "
            f"found {present_classes}."
        )
    if groups.nunique() < 2:
        raise ValueError(
            "At least two participants are required for grouped evaluation."
        )

    print(f"Task type: {TASK_TYPE}")
    print(
        f"Loaded {len(data)} samples from {groups.nunique()} participants "
        f"({original_sample_count - len(data)} samples excluded by class filtering)."
    )
    print(f"Using {len(feature_columns)} numeric eGeMAPS features.")
    print(f"Class distribution:\n{labels.value_counts()}\n")
    return features, labels, groups


def build_models() -> dict[str, Pipeline]:
    """Create comparable preprocessing and classifier pipelines."""

    def pipeline(classifier) -> Pipeline:
        return Pipeline(
            steps=[
                # Impute missing feature values using training-fold medians only.
                ("imputer", SimpleImputer(strategy="median")),
                # Fit scaling inside each training fold to prevent data leakage.
                ("scaler", StandardScaler()),
                ("classifier", classifier),
            ]
        )

    return {
        "Logistic Regression": pipeline(
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        ),
        "SVM": pipeline(
            SVC(kernel="rbf", C=1.0, probability=True, random_state=RANDOM_STATE)
        ),
        "Random Forest": pipeline(
            RandomForestClassifier(
                n_estimators=300,
                random_state=RANDOM_STATE,
                n_jobs=-1,
                class_weight="balanced",
            )
        ),
    }


def evaluate_models(
    features: pd.DataFrame,
    labels: pd.Series,
    groups: pd.Series,
) -> pd.DataFrame:
    """Evaluate models with grouped out-of-fold predictions."""
    n_splits = min(MAX_FOLDS, groups.nunique())
    splitter = GroupKFold(n_splits=n_splits)
    # Use a stable semantic order for the confusion matrix while including only
    # classes actually present after filtering.
    class_labels = [label for label in TASK_CLASSES[TASK_TYPE] if label in set(labels)]
    models = build_models()
    output_dir = Path(__file__).resolve().parent / TASK_TYPE
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []

    # Each row is predicted only by a model that was trained without its participant.
    for model_name, model in models.items():
        out_of_fold_predictions = pd.Series(index=labels.index, dtype=object)

        for train_indices, test_indices in splitter.split(features, labels, groups):
            model.fit(features.iloc[train_indices], labels.iloc[train_indices])
            out_of_fold_predictions.iloc[test_indices] = model.predict(
                features.iloc[test_indices]
            )

        true_labels = labels.to_numpy()
        predicted_labels = out_of_fold_predictions.to_numpy()
        matrix = confusion_matrix(true_labels, predicted_labels, labels=class_labels)
        results.append(
            {
                "model": model_name,
                "accuracy": accuracy_score(true_labels, predicted_labels),
                "precision_macro": precision_score(
                    true_labels, predicted_labels, average="macro", zero_division=0
                ),
                "recall_macro": recall_score(
                    true_labels, predicted_labels, average="macro", zero_division=0
                ),
                "f1_macro": f1_score(
                    true_labels, predicted_labels, average="macro", zero_division=0
                ),
            }
        )

        print(f"\n{model_name}")
        print("-" * len(model_name))
        print(f"Accuracy:        {results[-1]['accuracy']:.3f}")
        print(f"Precision (macro): {results[-1]['precision_macro']:.3f}")
        print(f"Recall (macro):    {results[-1]['recall_macro']:.3f}")
        print(f"Macro F1-score:    {results[-1]['f1_macro']:.3f}")

        # Plot the confusion matrix from strictly speaker-independent predictions.
        ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=class_labels,
        ).plot(cmap="Blues", values_format="d")
        plt.title(f"{model_name} - {TASK_TYPE} Grouped Out-of-Fold Confusion Matrix")
        plt.tight_layout()
        # plt.show()
        plt.savefig(output_dir / f"{model_name}_{TASK_TYPE}_confusion_matrix.png")
        plt.close()

    return pd.DataFrame(results).set_index("model")


def train_and_save_best_model(
    features: pd.DataFrame, labels: pd.Series, metrics: pd.DataFrame
) -> None:
    """Fit the best evaluated pipeline on all samples and save it for inference."""
    best_model_name = metrics["f1_macro"].idxmax()
    best_model = build_models()[best_model_name]
    best_model.fit(features, labels)
    joblib.dump(best_model, MODEL_OUTPUT_PATH)
    print(
        f"\nSaved best model ({best_model_name}, "
        f"macro F1={metrics.loc[best_model_name, 'f1_macro']:.3f}) "
        f"to: {MODEL_OUTPUT_PATH}"
    )


def main() -> None:
    """Run the complete grouped baseline experiment."""
    features, labels, groups = load_dataset(DATASET_PATH)
    metrics = evaluate_models(features, labels, groups)
    train_and_save_best_model(features, labels, metrics)
    print(f"\nSummary of speaker-independent metrics ({TASK_TYPE} mode):")
    print(metrics.round(3))


if __name__ == "__main__":
    main()
