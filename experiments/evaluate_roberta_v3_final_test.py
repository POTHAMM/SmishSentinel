from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)
from datasets import Dataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_DIR = ROOT / "models/final_roberta_v3"
TEST_FILE = ROOT / "datasets/processed/final_test.csv"

OUTPUT_JSON = (
    ROOT / "results/metrics/final_test_roberta_v3_evaluation.json"
)

OUTPUT_CSV = (
    ROOT / "results/metrics/final_test_roberta_v3_predictions.csv"
)


def main():

    print("=" * 80)
    print("SmishSentinel - RoBERTa V3 Final Held-Out Test Evaluation")
    print("=" * 80)

    print(f"\nModel : {MODEL_DIR}")
    print(f"Test  : {TEST_FILE}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nDevice: {device}")

    if torch.cuda.is_available():
        print(f"GPU   : {torch.cuda.get_device_name(0)}")

    # ------------------------------------------------------------------
    # Load test data
    # ------------------------------------------------------------------

    test_df = pd.read_csv(TEST_FILE)

    required = {"message", "label"}

    if not required.issubset(test_df.columns):
        raise ValueError(
            f"Test dataset must contain {required}"
        )

    print(f"\nTest samples: {len(test_df)}")

    print("\nClass distribution:")
    print(
        test_df["label"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # ------------------------------------------------------------------
    # Load tokenizer/model
    # ------------------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR
    )

    # ------------------------------------------------------------------
    # Convert dataset
    # ------------------------------------------------------------------

    dataset = Dataset.from_pandas(
        test_df[["message", "label"]],
        preserve_index=False,
    )

    def tokenize(batch):
        return tokenizer(
            batch["message"],
            truncation=True,
            max_length=128,
        )

    dataset = dataset.map(
        tokenize,
        batched=True,
        desc="Tokenizing test data",
    )

    dataset = dataset.remove_columns(["message"])
    dataset.set_format("torch")

    # ------------------------------------------------------------------
    # Trainer for prediction
    # ------------------------------------------------------------------

    args = TrainingArguments(
        output_dir=str(ROOT / "models/v3_test_eval"),
        per_device_eval_batch_size=16,
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=args,
        eval_dataset=dataset,
        processing_class=tokenizer,
    )

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    print("\n" + "=" * 80)
    print("RUNNING HELD-OUT TEST")
    print("=" * 80)

    predictions = trainer.predict(dataset)

    logits = predictions.predictions

    labels = test_df["label"].to_numpy()

    predicted_labels = np.argmax(
        logits,
        axis=-1,
    )

    # Softmax probability of smishing
    logits_tensor = torch.tensor(logits)

    probabilities = torch.softmax(
        logits_tensor,
        dim=1,
    ).numpy()

    smishing_probability = probabilities[:, 1]

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    accuracy = accuracy_score(
        labels,
        predicted_labels,
    )

    precision = precision_score(
        labels,
        predicted_labels,
        zero_division=0,
    )

    recall = recall_score(
        labels,
        predicted_labels,
        zero_division=0,
    )

    f1 = f1_score(
        labels,
        predicted_labels,
        zero_division=0,
    )

    cm = confusion_matrix(
        labels,
        predicted_labels,
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp)

    # ------------------------------------------------------------------
    # Print
    # ------------------------------------------------------------------

    print("\n" + "=" * 80)
    print("V3 HELD-OUT TEST RESULTS")
    print("=" * 80)

    print(f"Accuracy   : {accuracy * 100:.4f}%")
    print(f"Precision  : {precision * 100:.4f}%")
    print(f"Recall     : {recall * 100:.4f}%")
    print(f"F1         : {f1 * 100:.4f}%")
    print(f"Specificity: {specificity * 100:.4f}%")

    print("\nConfusion Matrix:")
    print(cm)

    print(f"\nTN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")

    # ------------------------------------------------------------------
    # Save predictions
    # ------------------------------------------------------------------

    prediction_df = test_df.copy()

    prediction_df["predicted_label"] = predicted_labels
    prediction_df["smishing_probability"] = smishing_probability

    prediction_df.to_csv(
        OUTPUT_CSV,
        index=False,
    )

    # ------------------------------------------------------------------
    # Save metrics
    # ------------------------------------------------------------------

    results = {
        "model": "RoBERTa V3",
        "model_directory": str(MODEL_DIR),
        "test_dataset": str(TEST_FILE),
        "test_samples": int(len(test_df)),
        "device": device,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(specificity),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            results,
            f,
            indent=2,
        )

    print("\n" + "=" * 80)
    print("FILES SAVED")
    print("=" * 80)

    print(OUTPUT_JSON)
    print(OUTPUT_CSV)

    print("=" * 80)


if __name__ == "__main__":
    main()