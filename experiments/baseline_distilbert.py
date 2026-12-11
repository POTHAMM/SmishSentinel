"""
SmishSentinel
Baseline 3: DistilBERT Fine-Tuning

Dataset:
    UCI SMS Spam Collection

Task:
    Binary SMS spam/ham classification

Labels:
    ham  -> 0
    spam -> 1

IMPORTANT:
    The test set is NOT loaded or used in this experiment.

Research note:
    This is a general SMS spam/ham baseline.
    It is NOT the final smishing-specific evaluation.
"""

# ============================================================
# IMPORTS
# ============================================================

from pathlib import Path
import json
import inspect

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "train.csv"
)

VAL_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "validation.csv"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "distilbert_baseline"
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
    exist_ok=True
)

METRICS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FIGURES_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "distilbert-base-uncased"

MAX_LENGTH = 128

NUM_LABELS = 2

NUM_EPOCHS = 2

TRAIN_BATCH_SIZE = 16

EVAL_BATCH_SIZE = 16

LEARNING_RATE = 2e-5

WEIGHT_DECAY = 0.01

SEED = 42


# ============================================================
# REPRODUCIBILITY
# ============================================================

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 70)
print("SmishSentinel")
print("Baseline 3: DistilBERT Fine-Tuning")
print("=" * 70)
print()

print(f"Device: {device}")

if torch.cuda.is_available():

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

    print(
        f"CUDA version: {torch.version.cuda}"
    )

    gpu_memory = (
        torch.cuda.get_device_properties(0)
        .total_memory
        / (1024 ** 3)
    )

    print(
        f"GPU memory: {gpu_memory:.2f} GB"
    )

    print("FP16 enabled: True")

else:

    print("GPU not available.")

    print("FP16 enabled: False")

print()


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("LOADING DATA")
print("=" * 70)
print()

if not TRAIN_PATH.exists():

    raise FileNotFoundError(
        f"Training file not found:\n{TRAIN_PATH}"
    )

if not VAL_PATH.exists():

    raise FileNotFoundError(
        f"Validation file not found:\n{VAL_PATH}"
    )


train_df = pd.read_csv(
    TRAIN_PATH
)

val_df = pd.read_csv(
    VAL_PATH
)


print(
    f"Training samples:   {len(train_df)}"
)

print(
    f"Validation samples: {len(val_df)}"
)

print()

print("IMPORTANT:")
print("The test set is NOT loaded or used.")

print()


# ============================================================
# CHECK REQUIRED COLUMNS
# ============================================================

required_columns = {
    "label",
    "message"
}

if not required_columns.issubset(
    train_df.columns
):

    raise ValueError(
        "Training dataset must contain "
        "'label' and 'message' columns."
    )

if not required_columns.issubset(
    val_df.columns
):

    raise ValueError(
        "Validation dataset must contain "
        "'label' and 'message' columns."
    )


# ============================================================
# CLEAN TEXT
# ============================================================

train_df["message"] = (
    train_df["message"]
    .fillna("")
    .astype(str)
)

val_df["message"] = (
    val_df["message"]
    .fillna("")
    .astype(str)
)


# ============================================================
# LABEL MAPPING
# ============================================================

print("=" * 70)
print("PROCESSING LABELS")
print("=" * 70)
print()

print("Original training labels:")

print(
    train_df["label"]
    .value_counts()
)

print()

print("Original validation labels:")

print(
    val_df["label"]
    .value_counts()
)

print()


def convert_labels(series):
    """
    Convert dataset labels into integers.

    Supported:
        ham/spam
        0/1
    """

    # Convert to strings temporarily
    values = (
        series
        .astype(str)
        .str.strip()
        .str.lower()
    )

    # Standard UCI mapping
    label_mapping = {
        "ham": 0,
        "spam": 1,
        "0": 0,
        "1": 1,
    }

    converted = values.map(
        label_mapping
    )

    # Check for unknown labels
    if converted.isna().any():

        unknown_labels = (
            values[converted.isna()]
            .unique()
            .tolist()
        )

        raise ValueError(
            "Unknown labels found: "
            f"{unknown_labels}\n"
            "Expected labels: ham/spam or 0/1."
        )

    return converted.astype(int)


train_df["label"] = convert_labels(
    train_df["label"]
)

val_df["label"] = convert_labels(
    val_df["label"]
)


print("Converted label mapping:")

print("ham  -> 0")

print("spam -> 1")

print()

print("Training label distribution:")

print(
    train_df["label"]
    .value_counts()
    .sort_index()
)

print()

print("Validation label distribution:")

print(
    val_df["label"]
    .value_counts()
    .sort_index()
)

print()


# ============================================================
# TOKENIZER
# ============================================================

print("=" * 70)
print("LOADING TOKENIZER")
print("=" * 70)
print()

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

print("Tokenizer loaded successfully.")

print()


# ============================================================
# DATASET CLASS
# ============================================================

class SMSDataset(
    torch.utils.data.Dataset
):

    def __init__(
        self,
        dataframe,
        tokenizer,
        max_length=128
    ):

        self.texts = (
            dataframe["message"]
            .tolist()
        )

        self.labels = (
            dataframe["label"]
            .tolist()
        )

        self.tokenizer = tokenizer

        self.max_length = max_length


    def __len__(self):

        return len(self.texts)


    def __getitem__(
        self,
        index
    ):

        text = self.texts[index]

        label = self.labels[index]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        item = {
            key: value.squeeze(0)
            for key, value
            in encoding.items()
        }

        item["labels"] = torch.tensor(
            label,
            dtype=torch.long
        )

        return item


# ============================================================
# CREATE DATASETS
# ============================================================

train_dataset = SMSDataset(
    train_df,
    tokenizer,
    MAX_LENGTH
)

val_dataset = SMSDataset(
    val_df,
    tokenizer,
    MAX_LENGTH
)


print(
    f"Training dataset size: "
    f"{len(train_dataset)}"
)

print(
    f"Validation dataset size: "
    f"{len(val_dataset)}"
)

print()


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 70)
print("LOADING DISTILBERT MODEL")
print("=" * 70)
print()

model = (
    AutoModelForSequenceClassification
    .from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS
    )
)

model.to(device)

print("Model loaded successfully.")

print()


# ============================================================
# METRICS FUNCTION
# ============================================================

def compute_metrics(
    eval_pred
):

    logits = eval_pred.predictions

    labels = eval_pred.label_ids

    predictions = np.argmax(
        logits,
        axis=-1
    )

    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision = precision_score(
        labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0
    )

    return {

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1": f1,
    }


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

print("=" * 70)
print("TRAINING CONFIGURATION")
print("=" * 70)
print()

print(
    f"Model:              {MODEL_NAME}"
)

print(
    f"Epochs:             {NUM_EPOCHS}"
)

print(
    f"Training batch:     {TRAIN_BATCH_SIZE}"
)

print(
    f"Evaluation batch:   {EVAL_BATCH_SIZE}"
)

print(
    f"Learning rate:      {LEARNING_RATE}"
)

print(
    f"Weight decay:       {WEIGHT_DECAY}"
)

print(
    f"Maximum sequence:   {MAX_LENGTH}"
)

print(
    f"Random seed:        {SEED}"
)

print(
    f"FP16:               "
    f"{torch.cuda.is_available()}"
)

print()


# ============================================================
# TRANSFORMERS COMPATIBILITY
# ============================================================

print("=" * 70)
print("CHECKING TRANSFORMERS COMPATIBILITY")
print("=" * 70)
print()


training_args_signature = inspect.signature(
    TrainingArguments.__init__
)

supported_parameters = (
    training_args_signature.parameters
)


training_args_kwargs = {

    "output_dir": str(
        MODEL_DIR
    ),

    "num_train_epochs": NUM_EPOCHS,

    "per_device_train_batch_size":
        TRAIN_BATCH_SIZE,

    "per_device_eval_batch_size":
        EVAL_BATCH_SIZE,

    "learning_rate":
        LEARNING_RATE,

    "weight_decay":
        WEIGHT_DECAY,

    "logging_steps": 25,

    "save_strategy": "epoch",

    "load_best_model_at_end": True,

    "metric_for_best_model": "f1",

    "greater_is_better": True,

    "save_total_limit": 1,

    "report_to": "none",

    "fp16":
        torch.cuda.is_available(),

    "dataloader_num_workers": 0,

    "seed": SEED,
}


# New Transformers versions use eval_strategy.
if "eval_strategy" in supported_parameters:

    training_args_kwargs[
        "eval_strategy"
    ] = "epoch"

# Older versions may use evaluation_strategy.
elif (
    "evaluation_strategy"
    in supported_parameters
):

    training_args_kwargs[
        "evaluation_strategy"
    ] = "epoch"

else:

    print(
        "WARNING: This Transformers version "
        "does not expose eval_strategy or "
        "evaluation_strategy."
    )


# Remove anything unsupported by the installed
# Transformers version.
training_args_kwargs = {

    key: value

    for key, value
    in training_args_kwargs.items()

    if key in supported_parameters
}


print(
    "Compatible TrainingArguments detected."
)

print()


# ============================================================
# CREATE TRAINING ARGUMENTS
# ============================================================

training_args = TrainingArguments(
    **training_args_kwargs
)


# ============================================================
# CREATE TRAINER
# ============================================================

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=val_dataset,

    compute_metrics=compute_metrics,
)


# ============================================================
# START TRAINING
# ============================================================

print("=" * 70)
print("STARTING TRAINING")
print("=" * 70)
print()

print(
    "Training DistilBERT on GPU..."
)

print(
    "Please wait. Do not close this terminal."
)

print()


train_result = trainer.train()


# ============================================================
# TRAINING COMPLETED
# ============================================================

print()

print("=" * 70)
print("TRAINING COMPLETED")
print("=" * 70)
print()


# ============================================================
# SAVE MODEL
# ============================================================

print("=" * 70)
print("SAVING MODEL")
print("=" * 70)
print()

trainer.save_model(
    MODEL_DIR
)

tokenizer.save_pretrained(
    MODEL_DIR
)

print(
    f"Model saved to:\n{MODEL_DIR}"
)

print()


# ============================================================
# VALIDATION EVALUATION
# ============================================================

print("=" * 70)
print("VALIDATION EVALUATION")
print("=" * 70)
print()

evaluation_result = (
    trainer.evaluate()
)

print("Validation metrics:")

for key, value in evaluation_result.items():

    if isinstance(
        value,
        (float, int)
    ):

        print(
            f"{key}: {value:.6f}"
        )

print()


# ============================================================
# GENERATE VALIDATION PREDICTIONS
# ============================================================

print("=" * 70)
print("GENERATING VALIDATION PREDICTIONS")
print("=" * 70)
print()

prediction_output = (
    trainer.predict(
        val_dataset
    )
)

logits = (
    prediction_output.predictions
)

true_labels = (
    prediction_output.label_ids
)

predicted_labels = np.argmax(
    logits,
    axis=-1
)

print(
    "Predictions generated successfully."
)

print()


# ============================================================
# CALCULATE FINAL METRICS
# ============================================================

accuracy = accuracy_score(
    true_labels,
    predicted_labels
)

precision = precision_score(
    true_labels,
    predicted_labels,
    zero_division=0
)

recall = recall_score(
    true_labels,
    predicted_labels,
    zero_division=0
)

f1 = f1_score(
    true_labels,
    predicted_labels,
    zero_division=0
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    true_labels,
    predicted_labels,
    labels=[0, 1]
)

tn, fp, fn, tp = (
    cm.ravel()
)


print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)
print()

print(cm)

print()

print(
    f"True Negatives:  {tn}"
)

print(
    f"False Positives: {fp}"
)

print(
    f"False Negatives: {fn}"
)

print(
    f"True Positives:  {tp}"
)

print()


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)
print()

classification_report_text = (
    classification_report(
        true_labels,
        predicted_labels,
        target_names=[
            "ham",
            "spam"
        ],
        digits=4,
        zero_division=0
    )
)

print(
    classification_report_text
)


# ============================================================
# SAVE CONFUSION MATRIX FIGURE
# ============================================================

print("=" * 70)
print("SAVING CONFUSION MATRIX FIGURE")
print("=" * 70)
print()

plt.figure(
    figsize=(7, 6)
)

plt.imshow(
    cm,
    interpolation="nearest"
)

plt.title(
    "DistilBERT Validation Confusion Matrix"
)

plt.colorbar()

tick_marks = np.arange(2)

plt.xticks(
    tick_marks,
    ["Ham", "Spam"]
)

plt.yticks(
    tick_marks,
    ["Ham", "Spam"]
)

plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "True Label"
)


for i in range(
    cm.shape[0]
):

    for j in range(
        cm.shape[1]
    ):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            horizontalalignment="center",
            verticalalignment="center"
        )


plt.tight_layout()


confusion_matrix_path = (
    FIGURES_DIR
    / "distilbert_validation_confusion_matrix.png"
)


plt.savefig(
    confusion_matrix_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print(
    "Confusion matrix saved to:"
)

print(
    confusion_matrix_path
)

print()


# ============================================================
# SAVE VALIDATION PREDICTIONS
# ============================================================

predictions_df = pd.DataFrame({

    "message":
        val_df["message"],

    "true_label":
        true_labels,

    "predicted_label":
        predicted_labels,

})


# Convert numeric labels back to readable names
predictions_df["true_label_name"] = (
    predictions_df["true_label"]
    .map({
        0: "ham",
        1: "spam"
    })
)

predictions_df["predicted_label_name"] = (
    predictions_df["predicted_label"]
    .map({
        0: "ham",
        1: "spam"
    })
)


predictions_path = (
    METRICS_DIR
    / "distilbert_validation_predictions.csv"
)


predictions_df.to_csv(
    predictions_path,
    index=False
)


print(
    "Validation predictions saved to:"
)

print(
    predictions_path
)

print()


# ============================================================
# SAVE METRICS JSON
# ============================================================

metrics = {

    "experiment":
        "Baseline 3 - DistilBERT",

    "dataset":
        "UCI SMS Spam Collection",

    "dataset_type":
        "General SMS spam/ham; "
        "not a smishing-specific dataset",

    "model":
        MODEL_NAME,

    "task":
        "binary classification",

    "label_mapping": {

        "0": "ham",

        "1": "spam",
    },

    "training_samples":
        int(len(train_df)),

    "validation_samples":
        int(len(val_df)),

    "test_set_used":
        False,

    "max_length":
        MAX_LENGTH,

    "epochs":
        NUM_EPOCHS,

    "train_batch_size":
        TRAIN_BATCH_SIZE,

    "eval_batch_size":
        EVAL_BATCH_SIZE,

    "learning_rate":
        LEARNING_RATE,

    "weight_decay":
        WEIGHT_DECAY,

    "seed":
        SEED,

    "device":
        str(device),

    "gpu":
        (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else None
        ),

    "cuda_version":
        (
            torch.version.cuda
            if torch.cuda.is_available()
            else None
        ),

    "fp16":
        torch.cuda.is_available(),

    "accuracy":
        float(accuracy),

    "precision":
        float(precision),

    "recall":
        float(recall),

    "f1":
        float(f1),

    "true_negatives":
        int(tn),

    "false_positives":
        int(fp),

    "false_negatives":
        int(fn),

    "true_positives":
        int(tp),
}


metrics_path = (
    METRICS_DIR
    / "baseline_distilbert.json"
)


with open(
    metrics_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )


print(
    "Metrics saved to:"
)

print(
    metrics_path
)

print()


# ============================================================
# FINAL RESULTS
# ============================================================

print("=" * 70)
print("DISTILBERT VALIDATION RESULTS")
print("=" * 70)
print()

print(
    f"Accuracy:  {accuracy * 100:.2f}%"
)

print(
    f"Precision: {precision * 100:.2f}%"
)

print(
    f"Recall:    {recall * 100:.2f}%"
)

print(
    f"F1 Score:  {f1 * 100:.2f}%"
)

print()

print("Confusion Matrix:")

print(cm)

print()

print("=" * 70)
print("BASELINE 3 COMPLETED SUCCESSFULLY")
print("=" * 70)
print()

print(
    "Test set used: NO"
)

print()

print(
    "These results are for the UCI general "
    "SMS spam/ham baseline."
)

print(
    "They should NOT yet be reported as "
    "final SmishSentinel smishing performance."
)

print()

print(
    "Saved model:"
)

print(
    MODEL_DIR
)

print()

print(
    "Saved metrics:"
)

print(
    metrics_path
)

print()

print(
    "Saved confusion matrix:"
)

print(
    confusion_matrix_path
)

print()