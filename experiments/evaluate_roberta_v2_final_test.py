from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from transformers import AutoTokenizer, AutoModelForSequenceClassification


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = PROJECT_ROOT / "datasets" / "processed" / "final_test.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "final_roberta_v2"

RESULTS_DIR = PROJECT_ROOT / "results" / "metrics"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_JSON = RESULTS_DIR / "final_test_roberta_v2_evaluation.json"
OUTPUT_CSV = RESULTS_DIR / "final_test_roberta_v2_predictions.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_LENGTH = 128
BATCH_SIZE = 16


def load_model():
    print("Loading RoBERTa V2...")
    print(f"Model path: {MODEL_PATH}")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
    model = AutoModelForSequenceClassification.from_pretrained(
        str(MODEL_PATH)
    )

    model.to(DEVICE)
    model.eval()

    return tokenizer, model


def predict(messages, tokenizer, model):

    predictions = []
    probabilities = []

    for start in range(0, len(messages), BATCH_SIZE):

        batch = messages[start:start + BATCH_SIZE]

        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        encoded = {
            key: value.to(DEVICE)
            for key, value in encoded.items()
        }

        with torch.no_grad():
            outputs = model(**encoded)
            probs = torch.softmax(outputs.logits, dim=-1)

        batch_predictions = (
            torch.argmax(probs, dim=1)
            .cpu()
            .tolist()
        )

        batch_probabilities = (
            probs[:, 1]
            .cpu()
            .tolist()
        )

        predictions.extend(batch_predictions)
        probabilities.extend(batch_probabilities)

    return predictions, probabilities


def calculate_metrics(y_true, y_pred):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return {
        "accuracy": accuracy_score(
            y_true,
            y_pred,
        ),
        "precision": precision_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "f1": f1_score(
            y_true,
            y_pred,
            zero_division=0,
        ),
        "specificity": specificity,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():

    print("=" * 80)
    print("SmishSentinel - RoBERTa V2 Final Held-Out Test Evaluation")
    print("=" * 80)

    # ------------------------------------------------------------
    # Load untouched test set
    # ------------------------------------------------------------

    df = pd.read_csv(TEST_PATH)

    print(f"\nTest dataset: {TEST_PATH}")
    print(f"Device: {DEVICE}")

    print(f"\nLoaded test messages: {len(df)}")

    print(
        f"Legitimate: {(df['label'] == 0).sum()}"
    )

    print(
        f"Smishing:   {(df['label'] == 1).sum()}"
    )

    # ------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------

    tokenizer, model = load_model()

    # ------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------

    print("\nRunning inference...")

    predictions, probabilities = predict(
        df["message"].astype(str).tolist(),
        tokenizer,
        model,
    )

    # ------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------

    metrics = calculate_metrics(
        df["label"].tolist(),
        predictions,
    )

    print("\n" + "=" * 80)
    print("RoBERTa V2")
    print("=" * 80)

    print(
        f"Test samples : {len(df)}"
    )

    print(
        f"Accuracy     : {metrics['accuracy']:.4%}"
    )

    print(
        f"Precision    : {metrics['precision']:.4%}"
    )

    print(
        f"Recall       : {metrics['recall']:.4%}"
    )

    print(
        f"F1-score     : {metrics['f1']:.4%}"
    )

    print(
        f"Specificity  : {metrics['specificity']:.4%}"
    )

    print("\nConfusion Matrix")
    print("                 Predicted")
    print("                 Legit   Smish")

    print(
        f"Actual Legit    "
        f"{metrics['tn']:7d}"
        f"{metrics['fp']:8d}"
    )

    print(
        f"Actual Smish    "
        f"{metrics['fn']:7d}"
        f"{metrics['tp']:8d}"
    )

    # ------------------------------------------------------------
    # Save predictions
    # ------------------------------------------------------------

    output_df = df.copy()

    output_df["v2_prediction"] = predictions

    output_df[
        "v2_smishing_probability"
    ] = probabilities

    output_df[
        "v2_correct"
    ] = (
        output_df["label"]
        == output_df["v2_prediction"]
    )

    output_df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    # ------------------------------------------------------------
    # Save JSON
    # ------------------------------------------------------------

    result = {
        "model": "RoBERTa V2",
        "model_path": str(MODEL_PATH),
        "test_dataset": str(TEST_PATH),
        "test_samples": int(len(df)),
        "legitimate_samples": int(
            (df["label"] == 0).sum()
        ),
        "smishing_samples": int(
            (df["label"] == 1).sum()
        ),
        "device": str(DEVICE),
        "metrics": metrics,
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
        )

    print("\n" + "=" * 80)
    print("FILES SAVED")
    print("=" * 80)

    print(OUTPUT_JSON)
    print(OUTPUT_CSV)

    print("\n" + "=" * 80)
    print("V2 HELD-OUT TEST EVALUATION COMPLETED")
    print("=" * 80)


if __name__ == "__main__":
    main()