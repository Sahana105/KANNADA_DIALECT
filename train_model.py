from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC


DATA_PATH = Path("transcripts.csv")
MODEL_PATH = Path("dialect_svm_model.pkl")
REQUIRED_COLUMNS = {"transcript", "dialect"}


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load and validate the training dataset."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {csv_path.resolve()}\n"
            "Place transcripts.csv in the project folder and try again."
        )

    df = pd.read_csv(csv_path)
    missing_columns = REQUIRED_COLUMNS.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset must contain columns: {sorted(REQUIRED_COLUMNS)}. "
            f"Missing: {sorted(missing_columns)}"
        )

    df = df.dropna(subset=["transcript", "dialect"]).copy()
    df["transcript"] = df["transcript"].astype(str).str.strip()
    df["dialect"] = df["dialect"].astype(str).str.strip()
    df = df[(df["transcript"] != "") & (df["dialect"] != "")]

    if df.empty:
        raise ValueError("The dataset is empty after removing blank rows.")

    label_counts = df["dialect"].value_counts()
    rare_labels = label_counts[label_counts < 2]
    if not rare_labels.empty:
        raise ValueError(
            "Each dialect class must have at least 2 samples for a train/test split. "
            f"Too few samples for: {rare_labels.to_dict()}"
        )

    return df


def build_pipeline() -> Pipeline:
    """Create the Kannada dialect classification pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 5),
                    lowercase=False,
                    min_df=1,
                ),
            ),
            (
                "svm",
                SVC(
                    kernel="linear",
                    probability=True,
                    random_state=42,
                ),
            ),
        ]
    )


def main() -> None:
    df = load_dataset(DATA_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        df["transcript"],
        df["dialect"],
        test_size=0.2,
        random_state=42,
        stratify=df["dialect"],
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)

    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nSaved full pipeline to: {MODEL_PATH.resolve()}")


if __name__ == "__main__":
    main()
