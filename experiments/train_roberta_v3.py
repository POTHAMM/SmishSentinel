from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TRAIN_FILE = ROOT / "datasets/processed/final_train_augmented_v2.csv"
VAL_FILE = ROOT / "datasets/processed/final_validation.csv"

MODEL_NAME = "roberta-base"

OUTPUT_DIR = ROOT / "models/final_roberta_v3"
CHECKPOINT_DIR = ROOT / "models/roberta_v3_checkpoints"


def compute_metrics(eval_pred):
    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        zero_division=0,
    )

    accuracy = accuracy_score(labels, predictions)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main():
    print("=" * 80)
    print("SmishSentinel - RoBERTa V3 Training")
    print("=" * 80)

    print(f"\nModel              : {MODEL_NAME}")
    print(f"Training dataset   : {TRAIN_FILE}")
    print(f"Validation dataset : {VAL_FILE}")
    print(f"Output directory   : {OUTPUT_DIR}")

    print(f"\nPyTorch version     : {torch.__version__}")
    print(f"CUDA available     : {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU                : {torch.cuda.get_device_name(0)}")

    # ---------------------------------------------------------------
    # Load data
    # ---------------------------------------------------------------

    train_df = pd.read_csv(TRAIN_FILE)
    val_df = pd.read_csv(VAL_FILE)

    required_columns = {"message", "label"}

    if not required_columns.issubset(train_df.columns):
        raise ValueError("Training dataset missing required columns.")

    if not required_columns.issubset(val_df.columns):
        raise ValueError("Validation dataset missing required columns.")

    print(f"\nTraining samples   : {len(train_df)}")
    print(f"Validation samples : {len(val_df)}")

    print("\nTraining class distribution:")
    print(train_df["label"].value_counts().sort_index().to_string())

    print("\nValidation class distribution:")
    print(val_df["label"].value_counts().sort_index().to_string())

    # ---------------------------------------------------------------
    # Hugging Face datasets
    # ---------------------------------------------------------------

    train_dataset = Dataset.from_pandas(
        train_df[["message", "label"]],
        preserve_index=False,
    )

    val_dataset = Dataset.from_pandas(
        val_df[["message", "label"]],
        preserve_index=False,
    )

    # ---------------------------------------------------------------
    # Tokenizer
    # ---------------------------------------------------------------

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(
            batch["message"],
            truncation=True,
            max_length=128,
        )

    train_dataset = train_dataset.map(
        tokenize,
        batched=True,
        desc="Tokenizing training data",
    )

    val_dataset = val_dataset.map(
        tokenize,
        batched=True,
        desc="Tokenizing validation data",
    )

    train_dataset = train_dataset.remove_columns(["message"])
    val_dataset = val_dataset.remove_columns(["message"])

    train_dataset.set_format("torch")
    val_dataset.set_format("torch")

    # ---------------------------------------------------------------
    # Model
    # ---------------------------------------------------------------

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={
            0: "LEGITIMATE",
            1: "SMISHING",
        },
        label2id={
            "LEGITIMATE": 0,
            "SMISHING": 1,
        },
    )

    # ---------------------------------------------------------------
    # Training configuration
    # Same configuration as V2
    # ---------------------------------------------------------------

    training_args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),

        num_train_epochs=2,

        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,

        learning_rate=2e-5,
        weight_decay=0.01,

        eval_strategy="epoch",
        save_strategy="epoch",

        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,

        fp16=torch.cuda.is_available(),

        logging_steps=100,

        report_to="none",

        seed=42,

        save_total_limit=2,
    )

    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # ---------------------------------------------------------------
    # Train
    # ---------------------------------------------------------------

    print("\n" + "=" * 80)
    print("STARTING V3 TRAINING")
    print("=" * 80)

    start_time = time.time()

    trainer.train()

    runtime = time.time() - start_time

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)

    print(f"Runtime: {runtime:.2f} seconds")

    # ---------------------------------------------------------------
    # Final validation
    # ---------------------------------------------------------------

    print("\n" + "=" * 80)
    print("V3 VALIDATION")
    print("=" * 80)

    evaluation = trainer.evaluate()

    print(
        f"Accuracy : {evaluation.get('eval_accuracy', 0.0) * 100:.4f}%"
    )
    print(
        f"Precision: {evaluation.get('eval_precision', 0.0) * 100:.4f}%"
    )
    print(
        f"Recall   : {evaluation.get('eval_recall', 0.0) * 100:.4f}%"
    )
    print(
        f"F1       : {evaluation.get('eval_f1', 0.0) * 100:.4f}%"
    )
    print(
        f"Loss     : {evaluation.get('eval_loss', 0.0):.6f}"
    )

    # ---------------------------------------------------------------
    # Save final model
    # ---------------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    metadata = {
        "model": "roberta-base-v3",
        "base_model": MODEL_NAME,
        "training_dataset": str(TRAIN_FILE),
        "validation_dataset": str(VAL_FILE),
        "training_samples": int(len(train_df)),
        "validation_samples": int(len(val_df)),
        "epochs": 2,
        "train_batch_size": 8,
        "eval_batch_size": 16,
        "learning_rate": 2e-5,
        "weight_decay": 0.01,
        "max_length": 128,
        "seed": 42,
        "fp16": bool(torch.cuda.is_available()),
        "runtime_seconds": runtime,
        "validation_metrics": {
            "accuracy": float(evaluation.get("eval_accuracy", 0.0)),
            "precision": float(evaluation.get("eval_precision", 0.0)),
            "recall": float(evaluation.get("eval_recall", 0.0)),
            "f1": float(evaluation.get("eval_f1", 0.0)),
            "loss": float(evaluation.get("eval_loss", 0.0)),
        },
    }

    metadata_path = OUTPUT_DIR / "training_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n" + "=" * 80)
    print("MODEL SAVED")
    print("=" * 80)

    print(f"Model directory: {OUTPUT_DIR}")
    print(f"Metadata       : {metadata_path}")

    print("=" * 80)


if __name__ == "__main__":
    main()