from pathlib import Path
import inspect
import json

import numpy as np
import pandas as pd
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)


# ============================================================
# SmishSentinel - Final DistilBERT Baseline
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "datasets" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

TRAIN_PATH = DATASET_DIR / "final_train.csv"
VALIDATION_PATH = DATASET_DIR / "final_validation.csv"

MODEL_NAME = "distilbert-base-uncased"

MAX_LENGTH = 128
TRAIN_BATCH_SIZE = 16
EVAL_BATCH_SIZE = 16
LEARNING_RATE = 2e-5
EPOCHS = 2
WEIGHT_DECAY = 0.01
RANDOM_STATE = 42


# ------------------------------------------------------------
# Device
# ------------------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 70)
print("SmishSentinel - Final DistilBERT Baseline")
print("=" * 70)

print()

print(f"Device: {device}")

if torch.cuda.is_available():
    print(
        f"GPU: "
        f"{torch.cuda.get_device_name(0)}"
    )

    print(
        f"CUDA: "
        f"{torch.version.cuda}"
    )

    print(
        f"GPU memory: "
        f"{torch.cuda.get_device_properties(0).total_memory / (1024 ** 3):.2f} GB"
    )

    print(
        "FP16 enabled: True"
    )

else:
    print(
        "CUDA unavailable - training on CPU"
    )

print()


# ------------------------------------------------------------
# Load data
# ------------------------------------------------------------

if not TRAIN_PATH.exists():
    raise FileNotFoundError(
        f"Training file not found:\n{TRAIN_PATH}"
    )

if not VALIDATION_PATH.exists():
    raise FileNotFoundError(
        f"Validation file not found:\n{VALIDATION_PATH}"
    )


train_df = pd.read_csv(TRAIN_PATH)
validation_df = pd.read_csv(VALIDATION_PATH)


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
# Validate labels
# ------------------------------------------------------------

if set(train_df["label"].unique()) != {0, 1}:
    raise ValueError(
        "Training labels must be exactly 0 and 1."
    )

if set(validation_df["label"].unique()) != {0, 1}:
    raise ValueError(
        "Validation labels must be exactly 0 and 1."
    )


# ------------------------------------------------------------
# Convert to Hugging Face datasets
# ------------------------------------------------------------

train_dataset = Dataset.from_pandas(
    train_df[
        ["message", "label"]
    ],
    preserve_index=False,
)

validation_dataset = Dataset.from_pandas(
    validation_df[
        ["message", "label"]
    ],
    preserve_index=False,
)


# ------------------------------------------------------------
# Tokenizer
# ------------------------------------------------------------

print(
    f"Loading tokenizer: {MODEL_NAME}"
)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


def tokenize(batch):

    return tokenizer(
        batch["message"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LENGTH,
    )


train_dataset = train_dataset.map(
    tokenize,
    batched=True,
)

validation_dataset = validation_dataset.map(
    tokenize,
    batched=True,
)


# ------------------------------------------------------------
# Remove unnecessary columns
# ------------------------------------------------------------

train_dataset = train_dataset.remove_columns(
    ["message"]
)

validation_dataset = validation_dataset.remove_columns(
    ["message"]
)


# ------------------------------------------------------------
# Model
# ------------------------------------------------------------

print(
    f"Loading model: {MODEL_NAME}"
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
)


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

def compute_metrics(eval_prediction):

    predictions, labels = eval_prediction

    predicted_labels = np.argmax(
        predictions,
        axis=1,
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predicted_labels,
            average="binary",
            zero_division=0,
        )
    )

    accuracy = accuracy_score(
        labels,
        predicted_labels,
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ------------------------------------------------------------
# Training arguments
# ------------------------------------------------------------

training_kwargs = {
    "output_dir":
        str(
            MODEL_DIR
            / "final_distilbert_checkpoints"
        ),

    "num_train_epochs":
        EPOCHS,

    "per_device_train_batch_size":
        TRAIN_BATCH_SIZE,

    "per_device_eval_batch_size":
        EVAL_BATCH_SIZE,

    "learning_rate":
        LEARNING_RATE,

    "weight_decay":
        WEIGHT_DECAY,

    "logging_steps":
        100,

    "save_strategy":
        "epoch",

    "eval_strategy":
        "epoch",

    "load_best_model_at_end":
        True,

    "metric_for_best_model":
        "f1",

    "greater_is_better":
        True,

    "fp16":
        torch.cuda.is_available(),

    "report_to":
        "none",

    "seed":
        RANDOM_STATE,

    "data_seed":
        RANDOM_STATE,

    "save_total_limit":
        2,
}


# ------------------------------------------------------------
# Transformers compatibility
# ------------------------------------------------------------

available_args = inspect.signature(
    TrainingArguments.__init__
).parameters

training_kwargs = {
    key: value
    for key, value in training_kwargs.items()
    if key in available_args
}


training_args = TrainingArguments(
    **training_kwargs
)


# ------------------------------------------------------------
# Trainer
# ------------------------------------------------------------

trainer_kwargs = {
    "model":
        model,

    "args":
        training_args,

    "train_dataset":
        train_dataset,

    "eval_dataset":
        validation_dataset,

    "processing_class":
        tokenizer,

    "compute_metrics":
        compute_metrics,
}


trainer_parameters = inspect.signature(
    Trainer.__init__
).parameters


if "processing_class" not in trainer_parameters:

    trainer_kwargs.pop(
        "processing_class",
        None,
    )

    trainer_kwargs["tokenizer"] = tokenizer


trainer = Trainer(
    **trainer_kwargs
)


# ------------------------------------------------------------
# Train
# ------------------------------------------------------------

print()
print("=" * 70)
print("TRAINING")
print("=" * 70)
print()

train_result = trainer.train()


# ------------------------------------------------------------
# Final validation evaluation
# ------------------------------------------------------------

print()
print("=" * 70)
print("FINAL VALIDATION EVALUATION")
print("=" * 70)
print()

evaluation = trainer.evaluate(
    eval_dataset=validation_dataset
)


# ------------------------------------------------------------
# Predictions
# ------------------------------------------------------------

prediction_output = trainer.predict(
    validation_dataset
)

logits = prediction_output.predictions

y_pred = np.argmax(
    logits,
    axis=1,
)

y_true = np.array(
    validation_df["label"]
)


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

accuracy = accuracy_score(
    y_true,
    y_pred,
)

precision, recall, f1, _ = (
    precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )
)

cm = confusion_matrix(
    y_true,
    y_pred,
)


# ------------------------------------------------------------
# Print results
# ------------------------------------------------------------

print(
    f"Accuracy:  "
    f"{accuracy:.4f} "
    f"({accuracy * 100:.2f}%)"
)

print(
    f"Precision: "
    f"{precision:.4f} "
    f"({precision * 100:.2f}%)"
)

print(
    f"Recall:    "
    f"{recall:.4f} "
    f"({recall * 100:.2f}%)"
)

print(
    f"F1 Score:  "
    f"{f1:.4f} "
    f"({f1 * 100:.2f}%)"
)

print()

print("Confusion matrix:")
print(cm)

print()

print(
    f"True Negatives:  {cm[0, 0]:,}"
)

print(
    f"False Positives: {cm[0, 1]:,}"
)

print(
    f"False Negatives: {cm[1, 0]:,}"
)

print(
    f"True Positives:  {cm[1, 1]:,}"
)

print()

print("Classification report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "Legitimate",
            "Smishing",
        ],
        zero_division=0,
    )
)


# ------------------------------------------------------------
# Save model
# ------------------------------------------------------------

MODEL_PATH = (
    MODEL_DIR
    / "final_distilbert"
)

trainer.save_model(
    MODEL_PATH
)

tokenizer.save_pretrained(
    MODEL_PATH
)


# ------------------------------------------------------------
# Save predictions
# ------------------------------------------------------------

PREDICTIONS_PATH = (
    METRICS_DIR
    / "final_distilbert_validation_predictions.csv"
)

predictions_df = pd.DataFrame(
    {
        "record_id":
            validation_df["record_id"],

        "message":
            validation_df["message"],

        "true_label":
            y_true,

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
# Save confusion matrix using matplotlib
# ------------------------------------------------------------

import matplotlib.pyplot as plt

FIGURE_PATH = (
    FIGURES_DIR
    / "final_distilbert_confusion_matrix.png"
)

plt.figure(
    figsize=(6, 5)
)

plt.imshow(cm)

plt.title(
    "SmishSentinel - DistilBERT"
)

plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "True Label"
)

plt.xticks(
    [0, 1],
    ["Legitimate", "Smishing"]
)

plt.yticks(
    [0, 1],
    ["Legitimate", "Smishing"]
)

for i in range(2):

    for j in range(2):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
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

METRICS_PATH = (
    METRICS_DIR
    / "final_distilbert.json"
)

metrics = {
    "experiment":
        "DistilBERT",

    "dataset":
        "SmishSentinel combined dataset",

    "training_samples":
        int(len(train_df)),

    "validation_samples":
        int(len(validation_df)),

    "test_used":
        False,

    "model_name":
        MODEL_NAME,

    "configuration": {
        "max_length":
            MAX_LENGTH,

        "train_batch_size":
            TRAIN_BATCH_SIZE,

        "eval_batch_size":
            EVAL_BATCH_SIZE,

        "learning_rate":
            LEARNING_RATE,

        "epochs":
            EPOCHS,

        "weight_decay":
            WEIGHT_DECAY,

        "random_state":
            RANDOM_STATE,

        "fp16":
            torch.cuda.is_available(),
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
# Final
# ------------------------------------------------------------

print()
print("=" * 70)
print("DISTILBERT BASELINE COMPLETE")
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