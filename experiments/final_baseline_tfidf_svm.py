from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


# ============================================================
# SmishSentinel - Final TF-IDF + Linear SVM Baseline
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
)

METRICS_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
)

FIGURES_DIR = (
    PROJECT_ROOT
    / "results"
    / "figures"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

METRICS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

TRAIN_PATH = (
    DATASET_DIR
    / "final_train.csv"
)

VALIDATION_PATH = (
    DATASET_DIR
    / "final_validation.csv"
)


# ------------------------------------------------------------
# Load datasets
# ------------------------------------------------------------

if not TRAIN_PATH.exists():
    raise FileNotFoundError(
        f"Training dataset not found:\n{TRAIN_PATH}"
    )

if not VALIDATION_PATH.exists():
    raise FileNotFoundError(
        f"Validation dataset not found:\n{VALIDATION_PATH}"
    )


train_df = pd.read_csv(
    TRAIN_PATH
)

validation_df = pd.read_csv(
    VALIDATION_PATH
)


print("=" * 70)
print("SmishSentinel - Final TF-IDF + Linear SVM Baseline")
print("=" * 70)

print()

print(
    f"Training records: "
    f"{len(train_df):,}"
)

print(
    f"Validation records: "
    f"{len(validation_df):,}"
)

print(
    "Test set: NOT USED"
)

print()


# ------------------------------------------------------------
# Prepare data
# ------------------------------------------------------------

X_train_text = (
    train_df["message"]
    .astype(str)
)

y_train = (
    train_df["label"]
    .astype(int)
)

X_validation_text = (
    validation_df["message"]
    .astype(str)
)

y_validation = (
    validation_df["label"]
    .astype(int)
)


# ------------------------------------------------------------
# TF-IDF
# ------------------------------------------------------------

print("Building TF-IDF representation...")

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True,
    max_features=100000,
)

X_train = vectorizer.fit_transform(
    X_train_text
)

X_validation = vectorizer.transform(
    X_validation_text
)


print(
    f"TF-IDF vocabulary: "
    f"{len(vectorizer.vocabulary_):,}"
)

print(
    f"Training matrix: "
    f"{X_train.shape}"
)

print(
    f"Validation matrix: "
    f"{X_validation.shape}"
)

print()


# ------------------------------------------------------------
# Train Linear SVM
# ------------------------------------------------------------

print("Training Linear SVM...")

model = LinearSVC(
    C=1.0,
    class_weight="balanced",
    max_iter=10000,
    random_state=42,
)

model.fit(
    X_train,
    y_train,
)


# ------------------------------------------------------------
# Validation prediction
# ------------------------------------------------------------

print(
    "Evaluating on validation set..."
)

y_pred = model.predict(
    X_validation
)


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

accuracy = accuracy_score(
    y_validation,
    y_pred,
)

precision = precision_score(
    y_validation,
    y_pred,
    zero_division=0,
)

recall = recall_score(
    y_validation,
    y_pred,
    zero_division=0,
)

f1 = f1_score(
    y_validation,
    y_pred,
    zero_division=0,
)

report = classification_report(
    y_validation,
    y_pred,
    target_names=[
        "Legitimate",
        "Smishing",
    ],
    zero_division=0,
)

cm = confusion_matrix(
    y_validation,
    y_pred,
)


# ------------------------------------------------------------
# Print results
# ------------------------------------------------------------

print()
print("=" * 70)
print("VALIDATION RESULTS")
print("=" * 70)

print(
    f"Accuracy:  {accuracy:.4f} "
    f"({accuracy * 100:.2f}%)"
)

print(
    f"Precision: {precision:.4f} "
    f"({precision * 100:.2f}%)"
)

print(
    f"Recall:    {recall:.4f} "
    f"({recall * 100:.2f}%)"
)

print(
    f"F1 Score:  {f1:.4f} "
    f"({f1 * 100:.2f}%)"
)

print()

print("Classification report:")
print(report)

print()

print("Confusion matrix:")
print(cm)

print()

print(
    "Interpretation:"
)

print(
    f"  True Negatives:  {cm[0, 0]:,}"
)

print(
    f"  False Positives: {cm[0, 1]:,}"
)

print(
    f"  False Negatives: {cm[1, 0]:,}"
)

print(
    f"  True Positives:  {cm[1, 1]:,}"
)


# ------------------------------------------------------------
# Save model
# ------------------------------------------------------------

MODEL_PATH = (
    MODEL_DIR
    / "final_tfidf_svm.joblib"
)

import joblib

joblib.dump(
    {
        "vectorizer": vectorizer,
        "model": model,
    },
    MODEL_PATH,
)


# ------------------------------------------------------------
# Save predictions
# ------------------------------------------------------------

PREDICTIONS_PATH = (
    METRICS_DIR
    / "final_tfidf_svm_validation_predictions.csv"
)

predictions_df = pd.DataFrame(
    {
        "record_id":
            validation_df["record_id"],

        "message":
            validation_df["message"],

        "true_label":
            y_validation,

        "predicted_label":
            y_pred,
    }
)

predictions_df.to_csv(
    PREDICTIONS_PATH,
    index=False,
    encoding="utf-8",
)


# ------------------------------------------------------------
# Save confusion matrix figure
# ------------------------------------------------------------

FIGURE_PATH = (
    FIGURES_DIR
    / "final_tfidf_svm_confusion_matrix.png"
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Legitimate",
        "Smishing",
    ],
)

display.plot(
    values_format="d"
)

plt.title(
    "SmishSentinel - TF-IDF + Linear SVM"
)

plt.tight_layout()

plt.savefig(
    FIGURE_PATH,
    dpi=200,
)

plt.close()


# ------------------------------------------------------------
# Save metrics
# ------------------------------------------------------------

metrics = {
    "experiment":
        "TF-IDF + Linear SVM",

    "dataset":
        "SmishSentinel combined dataset",

    "training_samples":
        int(len(train_df)),

    "validation_samples":
        int(len(validation_df)),

    "test_used":
        False,

    "tfidf": {
        "ngram_range": [1, 2],
        "min_df": 2,
        "sublinear_tf": True,
        "max_features": 100000,
        "vocabulary_size":
            int(len(vectorizer.vocabulary_)),
    },

    "model": {
        "algorithm":
            "LinearSVC",

        "C": 1.0,

        "class_weight":
            "balanced",

        "max_iter":
            10000,

        "random_state":
            42,
    },

    "metrics": {
        "accuracy":
            float(accuracy),

        "precision":
            float(precision),

        "recall":
            float(recall),

        "f1":
            float(f1),
    },

    "confusion_matrix": {
        "true_negative":
            int(cm[0, 0]),

        "false_positive":
            int(cm[0, 1]),

        "false_negative":
            int(cm[1, 0]),

        "true_positive":
            int(cm[1, 1]),
    },

    "artifacts": {
        "model":
            str(MODEL_PATH),

        "predictions":
            str(PREDICTIONS_PATH),

        "confusion_matrix":
            str(FIGURE_PATH),
    },
}


METRICS_PATH = (
    METRICS_DIR
    / "final_tfidf_svm.json"
)

with open(
    METRICS_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        metrics,
        f,
        indent=2,
    )


# ------------------------------------------------------------
# Final output
# ------------------------------------------------------------

print()
print("=" * 70)
print("BASELINE EXPERIMENT COMPLETE")
print("=" * 70)

print(
    f"Model: {MODEL_PATH}"
)

print(
    f"Metrics: {METRICS_PATH}"
)

print(
    f"Predictions: {PREDICTIONS_PATH}"
)

print(
    f"Figure: {FIGURE_PATH}"
)

print()

print(
    "Test set was NOT used."
)