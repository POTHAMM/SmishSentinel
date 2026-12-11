"""
SmishSentinel - Final Held-Out Test Evaluation

Evaluates the three trained baseline models on the untouched
final test split.

Models:
1. TF-IDF + Linear SVM
2. DistilBERT
3. RoBERTa

No retraining is performed.

Outputs:
1. final_test_evaluation.json
2. final_test_model_comparison.csv
3. final_test_predictions.csv
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = ROOT / "datasets" / "processed" / "final_test.csv"

MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "results" / "metrics"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

DISTILBERT_DIR = MODEL_DIR / "final_distilbert"
ROBERTA_DIR = MODEL_DIR / "final_roberta"

SVM_PATH = MODEL_DIR / "final_tfidf_svm.joblib"

MAX_LENGTH = 128
BATCH_SIZE = 32

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    runtime_seconds: float,
) -> dict:

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[
            "legitimate",
            "smishing",
        ],
        output_dict=True,
        zero_division=0,
    )

    tn, fp, fn, tp = cm.ravel()

    result = {
        "model": model_name,
        "test_samples": int(len(y_true)),
        "runtime_seconds": round(
            runtime_seconds,
            3,
        ),

        "accuracy": round(
            accuracy_score(
                y_true,
                y_pred,
            ),
            6,
        ),

        "precision": round(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            ),
            6,
        ),

        "recall": round(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            ),
            6,
        ),

        "f1": round(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            ),
            6,
        ),

        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),

        "classification_report": report,
    }

    return result


def print_result(result: dict) -> None:

    print()
    print("=" * 80)
    print(result["model"])
    print("=" * 80)

    print(
        f"Test samples : "
        f"{result['test_samples']}"
    )

    print(
        f"Runtime      : "
        f"{result['runtime_seconds']:.3f} sec"
    )

    print()

    print(
        f"Accuracy     : "
        f"{result['accuracy']:.4%}"
    )

    print(
        f"Precision    : "
        f"{result['precision']:.4%}"
    )

    print(
        f"Recall       : "
        f"{result['recall']:.4%}"
    )

    print(
        f"F1-score     : "
        f"{result['f1']:.4%}"
    )

    print()

    print("Confusion Matrix")
    print("                 Predicted")
    print("                 Legit   Smish")

    print(
        f"Actual Legit     "
        f"{result['true_negative']:5d}"
        f"  {result['false_positive']:5d}"
    )

    print(
        f"Actual Smish     "
        f"{result['false_negative']:5d}"
        f"  {result['true_positive']:5d}"
    )


# ---------------------------------------------------------------------
# Load test dataset
# ---------------------------------------------------------------------

print("=" * 80)
print("SmishSentinel - Final Held-Out Test Evaluation")
print("=" * 80)

print()

print(
    f"Test dataset: "
    f"{TEST_PATH}"
)

print(
    f"Device: {DEVICE}"
)


test_df = pd.read_csv(
    TEST_PATH
)


if "message" not in test_df.columns:
    raise ValueError(
        "final_test.csv does not contain "
        "a 'message' column."
    )


if "label" not in test_df.columns:
    raise ValueError(
        "final_test.csv does not contain "
        "a 'label' column."
    )


test_df = test_df.dropna(
    subset=[
        "message",
        "label",
    ]
).reset_index(
    drop=True
)


texts = (
    test_df["message"]
    .astype(str)
    .tolist()
)

y_true = (
    test_df["label"]
    .astype(int)
    .to_numpy()
)


print()

print(
    f"Loaded test messages: "
    f"{len(test_df)}"
)

print(
    f"Legitimate: "
    f"{(y_true == 0).sum()}"
)

print(
    f"Smishing:   "
    f"{(y_true == 1).sum()}"
)


# ---------------------------------------------------------------------
# Prediction storage
# ---------------------------------------------------------------------

predictions_svm = None
predictions_distilbert = None
predictions_roberta = None

all_results = []


# =====================================================================
# 1. TF-IDF + Linear SVM
# =====================================================================

print()
print(
    "Loading TF-IDF + Linear SVM..."
)


svm_artifact = joblib.load(
    SVM_PATH
)


if isinstance(
    svm_artifact,
    dict,
):

    vectorizer = (
        svm_artifact.get(
            "vectorizer"
        )
    )

    svm_model = (
        svm_artifact.get(
            "model"
        )
    )

    if (
        vectorizer is None
        or svm_model is None
    ):
        raise ValueError(
            "SVM artifact dictionary does not "
            "contain 'vectorizer' and 'model'."
        )

else:

    raise ValueError(
        "Unexpected TF-IDF SVM artifact format."
    )


start = time.perf_counter()


X_test = vectorizer.transform(
    texts
)


y_pred_svm = svm_model.predict(
    X_test
)


runtime = (
    time.perf_counter()
    - start
)


svm_result = evaluate_predictions(
    "TF-IDF + Linear SVM",
    y_true,
    y_pred_svm,
    runtime,
)


all_results.append(
    svm_result
)


predictions_svm = y_pred_svm


print_result(
    svm_result
)


# =====================================================================
# Transformer evaluation helper
# =====================================================================

def evaluate_transformer(
    model_name: str,
    model_dir: Path,
) -> tuple[dict, np.ndarray]:

    print()

    print(
        f"Loading {model_name}..."
    )

    print(
        f"Model path: {model_dir}"
    )


    tokenizer = (
        AutoTokenizer.from_pretrained(
            model_dir
        )
    )


    model = (
        AutoModelForSequenceClassification
        .from_pretrained(
            model_dir
        )
    )


    model.to(
        DEVICE
    )

    model.eval()


    predictions = []


    start = time.perf_counter()


    for start_idx in range(
        0,
        len(texts),
        BATCH_SIZE,
    ):

        batch_texts = texts[
            start_idx:
            start_idx + BATCH_SIZE
        ]


        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )


        encoded = {
            key: value.to(
                DEVICE
            )
            for key, value
            in encoded.items()
        }


        with torch.no_grad():

            outputs = model(
                **encoded
            )


            batch_predictions = (
                torch.argmax(
                    outputs.logits,
                    dim=-1,
                )
            )


        predictions.extend(
            batch_predictions
            .cpu()
            .numpy()
            .tolist()
        )


    runtime = (
        time.perf_counter()
        - start
    )


    y_pred = np.asarray(
        predictions,
        dtype=int,
    )


    result = evaluate_predictions(
        model_name,
        y_true,
        y_pred,
        runtime,
    )


    print_result(
        result
    )


    return result, y_pred


# =====================================================================
# 2. DistilBERT
# =====================================================================

(
    distilbert_result,
    predictions_distilbert,
) = evaluate_transformer(
    "DistilBERT",
    DISTILBERT_DIR,
)


all_results.append(
    distilbert_result
)


# =====================================================================
# 3. RoBERTa
# =====================================================================

(
    roberta_result,
    predictions_roberta,
) = evaluate_transformer(
    "RoBERTa",
    ROBERTA_DIR,
)


all_results.append(
    roberta_result
)


# =====================================================================
# Save complete evaluation results
# =====================================================================

results_path = (
    RESULT_DIR
    / "final_test_evaluation.json"
)


with open(
    results_path,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        {
            "dataset": str(
                TEST_PATH
            ),

            "test_samples": int(
                len(test_df)
            ),

            "legitimate_samples": int(
                (y_true == 0).sum()
            ),

            "smishing_samples": int(
                (y_true == 1).sum()
            ),

            "device": str(
                DEVICE
            ),

            "models": all_results,
        },

        f,

        indent=2,
    )


# =====================================================================
# Final model comparison
# =====================================================================

comparison_df = pd.DataFrame(
    [
        {
            "Model": r["model"],
            "Accuracy": r["accuracy"],
            "Precision": r["precision"],
            "Recall": r["recall"],
            "F1": r["f1"],
            "False Positives": r[
                "false_positive"
            ],
            "False Negatives": r[
                "false_negative"
            ],
            "Runtime (sec)": r[
                "runtime_seconds"
            ],
        }

        for r in all_results
    ]
)


comparison_path = (
    RESULT_DIR
    / "final_test_model_comparison.csv"
)


comparison_df.to_csv(
    comparison_path,
    index=False,
)


# =====================================================================
# Save per-message predictions
# =====================================================================

if (
    predictions_svm is None
    or predictions_distilbert is None
    or predictions_roberta is None
):

    raise RuntimeError(
        "One or more model prediction arrays "
        "were not generated."
    )


if "record_id" in test_df.columns:

    record_ids = (
        test_df["record_id"]
        .tolist()
    )

else:

    record_ids = list(
        range(
            len(test_df)
        )
    )


predictions_df = pd.DataFrame(
    {
        "record_id": record_ids,

        "message": texts,

        "true_label": y_true,

        "svm_prediction": (
            predictions_svm
        ),

        "distilbert_prediction": (
            predictions_distilbert
        ),

        "roberta_prediction": (
            predictions_roberta
        ),
    }
)


predictions_path = (
    RESULT_DIR
    / "final_test_predictions.csv"
)


predictions_df.to_csv(
    predictions_path,
    index=False,
)


# =====================================================================
# Print final comparison
# =====================================================================

print()

print("=" * 80)
print("FINAL TEST COMPARISON")
print("=" * 80)


print(
    comparison_df.to_string(
        index=False,
        float_format=lambda x:
        f"{x:.4f}",
    )
)


print()

print(
    "Saved detailed results to:"
)

print(
    results_path
)


print()

print(
    "Saved comparison table to:"
)

print(
    comparison_path
)


print()

print(
    "Saved per-message predictions to:"
)

print(
    predictions_path
)


print()

print("=" * 80)
print(
    "Final held-out test evaluation "
    "completed."
)
print("=" * 80)