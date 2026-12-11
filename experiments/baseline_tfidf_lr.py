from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
import joblib


# ============================================================
# SmishSentinel - Baseline Experiment
# TF-IDF + Logistic Regression
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "datasets" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

TRAIN_PATH = DATASET_DIR / "train.csv"
VALIDATION_PATH = DATASET_DIR / "validation.csv"

MODEL_PATH = MODELS_DIR / "tfidf_logistic_regression.joblib"
METRICS_PATH = METRICS_DIR / "baseline_tfidf_lr.json"
CONFUSION_MATRIX_PATH = FIGURES_DIR / "baseline_confusion_matrix.png"


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

RANDOM_STATE = 42

TFIDF_CONFIG = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "sublinear_tf": True,
    "max_features": 50000,
}

MODEL_CONFIG = {
    "max_iter": 2000,
    "random_state": RANDOM_STATE,
}


# ------------------------------------------------------------
# Load datasets
# ------------------------------------------------------------

def load_data():

    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    train_df = pd.read_csv(
        TRAIN_PATH,
        encoding="utf-8",
    )

    validation_df = pd.read_csv(
        VALIDATION_PATH,
        encoding="utf-8",
    )

    print(f"Training samples:   {len(train_df)}")
    print(f"Validation samples: {len(validation_df)}")

    return train_df, validation_df


# ------------------------------------------------------------
# Prepare labels
# ------------------------------------------------------------

def prepare_labels(train_df, validation_df):

    label_map = {
        "ham": 0,
        "spam": 1,
    }

    X_train = train_df["message"].astype(str)
    X_validation = validation_df["message"].astype(str)

    y_train = train_df["label"].map(label_map)
    y_validation = validation_df["label"].map(label_map)

    if y_train.isna().any() or y_validation.isna().any():
        raise ValueError("Unknown label detected in dataset.")

    return (
        X_train,
        X_validation,
        y_train,
        y_validation,
    )


# ------------------------------------------------------------
# TF-IDF feature extraction
# ------------------------------------------------------------

def create_tfidf_features(
    X_train,
    X_validation,
):

    print("\n" + "=" * 60)
    print("TF-IDF FEATURE EXTRACTION")
    print("=" * 60)

    vectorizer = TfidfVectorizer(
        ngram_range=TFIDF_CONFIG["ngram_range"],
        min_df=TFIDF_CONFIG["min_df"],
        sublinear_tf=TFIDF_CONFIG["sublinear_tf"],
        max_features=TFIDF_CONFIG["max_features"],
    )

    # IMPORTANT:
    # Fit TF-IDF only on training data.
    # Validation data is transformed using the learned vocabulary.

    X_train_tfidf = vectorizer.fit_transform(X_train)

    X_validation_tfidf = vectorizer.transform(
        X_validation
    )

    print(
        f"Training TF-IDF shape:   "
        f"{X_train_tfidf.shape}"
    )

    print(
        f"Validation TF-IDF shape: "
        f"{X_validation_tfidf.shape}"
    )

    print(
        f"Vocabulary size: "
        f"{len(vectorizer.vocabulary_)}"
    )

    return (
        vectorizer,
        X_train_tfidf,
        X_validation_tfidf,
    )


# ------------------------------------------------------------
# Train Logistic Regression
# ------------------------------------------------------------

def train_model(
    X_train_tfidf,
    y_train,
):

    print("\n" + "=" * 60)
    print("TRAINING LOGISTIC REGRESSION")
    print("=" * 60)

    model = LogisticRegression(
        max_iter=MODEL_CONFIG["max_iter"],
        random_state=MODEL_CONFIG["random_state"],
    )

    model.fit(
        X_train_tfidf,
        y_train,
    )

    print("Model training completed.")

    return model


# ------------------------------------------------------------
# Evaluate model
# ------------------------------------------------------------

def evaluate_model(
    model,
    X_validation_tfidf,
    y_validation,
):

    print("\n" + "=" * 60)
    print("VALIDATION EVALUATION")
    print("=" * 60)

    predictions = model.predict(
        X_validation_tfidf
    )

    probabilities = model.predict_proba(
        X_validation_tfidf
    )[:, 1]

    accuracy = accuracy_score(
        y_validation,
        predictions,
    )

    precision = precision_score(
        y_validation,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_validation,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_validation,
        predictions,
        zero_division=0,
    )

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_validation,
            predictions,
            target_names=[
                "ham",
                "spam",
            ],
            digits=4,
            zero_division=0,
        )
    )

    cm = confusion_matrix(
        y_validation,
        predictions,
    )

    print("Confusion Matrix:")
    print(cm)

    metrics = {
        "experiment": "TF-IDF + Logistic Regression",
        "random_state": RANDOM_STATE,
        "training_samples": int(len(y_validation)),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
    }

    return (
        predictions,
        probabilities,
        metrics,
        cm,
    )


# ------------------------------------------------------------
# Save confusion matrix
# ------------------------------------------------------------

def save_confusion_matrix(cm):

    print("\n" + "=" * 60)
    print("SAVING CONFUSION MATRIX")
    print("=" * 60)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Ham",
            "Spam",
        ],
    )

    display.plot()

    plt.title(
        "SmishSentinel Baseline\n"
        "TF-IDF + Logistic Regression"
    )

    plt.tight_layout()

    plt.savefig(
        CONFUSION_MATRIX_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Saved: {CONFUSION_MATRIX_PATH}"
    )


# ------------------------------------------------------------
# Save metrics
# ------------------------------------------------------------

def save_metrics(metrics):

    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
        )

    print(
        f"Saved: {METRICS_PATH}"
    )


# ------------------------------------------------------------
# Save trained model
# ------------------------------------------------------------

def save_model(
    vectorizer,
    model,
):

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    artifact = {
        "vectorizer": vectorizer,
        "model": model,
    }

    joblib.dump(
        artifact,
        MODEL_PATH,
    )

    print(
        f"Saved: {MODEL_PATH}"
    )


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    print("=" * 60)
    print("SmishSentinel")
    print("Baseline: TF-IDF + Logistic Regression")
    print("=" * 60)

    # Create output directories
    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Load data
    train_df, validation_df = load_data()

    # Prepare labels
    (
        X_train,
        X_validation,
        y_train,
        y_validation,
    ) = prepare_labels(
        train_df,
        validation_df,
    )

    # TF-IDF
    (
        vectorizer,
        X_train_tfidf,
        X_validation_tfidf,
    ) = create_tfidf_features(
        X_train,
        X_validation,
    )

    # Train
    model = train_model(
        X_train_tfidf,
        y_train,
    )

    # Evaluate
    (
        predictions,
        probabilities,
        metrics,
        cm,
    ) = evaluate_model(
        model,
        X_validation_tfidf,
        y_validation,
    )

    # Save outputs
    save_confusion_matrix(cm)
    save_metrics(metrics)
    save_model(
        vectorizer,
        model,
    )

    print("\n" + "=" * 60)
    print("BASELINE EXPERIMENT COMPLETED")
    print("=" * 60)

    print(
        f"Validation Accuracy: "
        f"{metrics['accuracy']:.4f}"
    )

    print(
        f"Validation Precision: "
        f"{metrics['precision']:.4f}"
    )

    print(
        f"Validation Recall: "
        f"{metrics['recall']:.4f}"
    )

    print(
        f"Validation F1-score: "
        f"{metrics['f1_score']:.4f}"
    )

    print("\nOutputs:")
    print(MODEL_PATH)
    print(METRICS_PATH)
    print(CONFUSION_MATRIX_PATH)


if __name__ == "__main__":
    main()