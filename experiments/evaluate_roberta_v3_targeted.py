from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODEL_DIR = ROOT / "models/final_roberta_v3"

CHALLENGE_FILE = (
    ROOT / "datasets/processed/targeted_challenge_set_v1.csv"
)


def main():

    print("=" * 80)
    print("SmishSentinel - RoBERTa V3 Targeted Challenge Evaluation")
    print("=" * 80)

    print(f"\nModel    : {MODEL_DIR}")
    print(f"Challenge: {CHALLENGE_FILE}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"\nDevice: {device}")

    if torch.cuda.is_available():
        print(f"GPU   : {torch.cuda.get_device_name(0)}")

    # ---------------------------------------------------------------
    # Load challenge set
    # ---------------------------------------------------------------

    df = pd.read_csv(CHALLENGE_FILE)

    required = {"message", "label"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Challenge dataset must contain {required}"
        )

    print(f"\nChallenge samples: {len(df)}")

    print("\nClass distribution:")
    print(
        df["label"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # ---------------------------------------------------------------
    # Load model
    # ---------------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR
    )

    # ---------------------------------------------------------------
    # Dataset
    # ---------------------------------------------------------------

    dataset = Dataset.from_pandas(
        df[["message", "label"]],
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
        desc="Tokenizing challenge set",
    )

    dataset = dataset.remove_columns(["message"])
    dataset.set_format("torch")

    # ---------------------------------------------------------------
    # Prediction
    # ---------------------------------------------------------------

    args = TrainingArguments(
        output_dir=str(ROOT / "models/v3_targeted_eval"),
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

    print("\n" + "=" * 80)
    print("RUNNING TARGETED CHALLENGE")
    print("=" * 80)

    output = trainer.predict(dataset)

    logits = output.predictions

    predictions = np.argmax(
        logits,
        axis=-1,
    )

    labels = df["label"].to_numpy()

    probabilities = torch.softmax(
        torch.tensor(logits),
        dim=1,
    ).numpy()

    smishing_probability = probabilities[:, 1]

    # ---------------------------------------------------------------
    # Metrics
    # ---------------------------------------------------------------

    accuracy = accuracy_score(
        labels,
        predictions,
    )

    precision = precision_score(
        labels,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        labels,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0,
    )

    cm = confusion_matrix(
        labels,
        predictions,
    )

    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp)

    # ---------------------------------------------------------------
    # Results
    # ---------------------------------------------------------------

    print("\n" + "=" * 80)
    print("V3 TARGETED CHALLENGE RESULTS")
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

    # ---------------------------------------------------------------
    # Error listing
    # ---------------------------------------------------------------

    result_df = df.copy()

    result_df["predicted_label"] = predictions
    result_df["smishing_probability"] = smishing_probability

    errors = result_df[
        result_df["label"] != result_df["predicted_label"]
    ]

    print("\n" + "=" * 80)
    print("ERRORS")
    print("=" * 80)

    if len(errors) == 0:
        print("No errors.")
    else:
        for _, row in errors.iterrows():
            print(
                f"\n[{row.get('record_id', 'N/A')}] "
                f"category={row.get('category', 'N/A')}"
            )
            print(f"Message    : {row['message']}")
            print(f"Actual     : {row['label']}")
            print(f"Predicted  : {row['predicted_label']}")
            print(
                f"Smish prob : "
                f"{row['smishing_probability']:.6f}"
            )

    # ---------------------------------------------------------------
    # Save
    # ---------------------------------------------------------------

    output_dir = ROOT / "results/metrics"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = (
        output_dir /
        "roberta_v3_targeted_challenge_predictions.csv"
    )

    result_df.to_csv(
        output_file,
        index=False,
    )

    print("\n" + "=" * 80)
    print(f"Saved: {output_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()