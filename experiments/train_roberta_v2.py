from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)


BASE = Path(__file__).resolve().parents[1]

TRAIN_PATH = BASE / "datasets" / "processed" / "final_train_augmented_v1.csv"
VAL_PATH = BASE / "datasets" / "processed" / "final_validation.csv"

MODEL_NAME = "roberta-base"
OUTPUT_DIR = BASE / "models" / "final_roberta_v2"
CHECKPOINT_DIR = BASE / "models" / "roberta_v2_checkpoints"

SEED = 42
MAX_LENGTH = 128


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(eval_pred):
    predictions, labels = eval_pred

    predicted_labels = np.argmax(predictions, axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predicted_labels,
        average="binary",
        zero_division=0,
    )

    accuracy = accuracy_score(labels, predicted_labels)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main():

    print("=" * 70)
    print("SMISHSENTINEL — RoBERTa V2 COUNTEREXAMPLE-AUGMENTED TRAINING")
    print("=" * 70)

    set_seed(SEED)

    print("\nPyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # ---------------------------------------------------------
    # Load datasets
    # ---------------------------------------------------------

    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    print("\nTraining samples:", len(train_df))
    print("Validation samples:", len(val_df))

    print("\nTraining distribution:")
    print(train_df["label"].value_counts().sort_index())

    print("\nValidation distribution:")
    print(val_df["label"].value_counts().sort_index())

    # ---------------------------------------------------------
    # Convert to Hugging Face datasets
    # ---------------------------------------------------------

    train_dataset = Dataset.from_pandas(
        train_df[["message", "label"]],
        preserve_index=False,
    )

    val_dataset = Dataset.from_pandas(
        val_df[["message", "label"]],
        preserve_index=False,
    )

    # ---------------------------------------------------------
    # Tokenizer
    # ---------------------------------------------------------

    print("\nLoading tokenizer:", MODEL_NAME)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(
            batch["message"],
            truncation=True,
            max_length=MAX_LENGTH,
        )

    train_dataset = train_dataset.map(
        tokenize,
        batched=True,
    )

    val_dataset = val_dataset.map(
        tokenize,
        batched=True,
    )

    # ---------------------------------------------------------
    # Model
    # ---------------------------------------------------------

    print("Loading model:", MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
    )

    # ---------------------------------------------------------
    # Training configuration
    # ---------------------------------------------------------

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

        logging_strategy="steps",
        logging_steps=100,

        fp16=torch.cuda.is_available(),

        seed=SEED,
        data_seed=SEED,

        report_to="none",

        save_total_limit=2,
    )

    # ---------------------------------------------------------
    # Trainer
    # ---------------------------------------------------------

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )

    # ---------------------------------------------------------
    # Train
    # ---------------------------------------------------------

    print("\nStarting V2 training...")

    trainer.train()

    # ---------------------------------------------------------
    # Validation evaluation
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("V2 VALIDATION RESULTS")
    print("=" * 70)

    metrics = trainer.evaluate()

    for key, value in metrics.items():
        if key.startswith("eval_"):
            print(f"{key}: {value:.6f}")

    # ---------------------------------------------------------
    # Save final model
    # ---------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    print("\nV2 model saved to:")
    print(OUTPUT_DIR)

    print("\nTraining complete.")


if __name__ == "__main__":
    main()