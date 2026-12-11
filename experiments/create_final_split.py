from pathlib import Path
import json
import re

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


# ============================================================
# SmishSentinel - Final Leakage-Safe Dataset Split
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "smishsentinel_combined.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
)

METRICS_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

METRICS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

RANDOM_STATE = 42

TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15


# ------------------------------------------------------------
# Load dataset
# ------------------------------------------------------------

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found:\n{DATASET_PATH}"
    )

df = pd.read_csv(
    DATASET_PATH
)

print("=" * 70)
print("SmishSentinel - Final Leakage-Safe Split")
print("=" * 70)

print(
    f"Dataset: {DATASET_PATH}"
)

print(
    f"Total records: {len(df):,}"
)

print()


# ------------------------------------------------------------
# Validate dataset
# ------------------------------------------------------------

required_columns = [
    "record_id",
    "message",
    "label",
    "source",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )


if df["message"].isna().any():
    raise ValueError(
        "Missing messages detected."
    )


if df["message"].duplicated().any():
    raise ValueError(
        "Duplicate messages detected."
    )


if set(
    df["label"].unique()
) != {0, 1}:

    raise ValueError(
        "Dataset must contain labels 0 and 1."
    )


# ------------------------------------------------------------
# Conservative template normalization
# ------------------------------------------------------------

def normalize_template(text: str) -> str:
    """
    Used only to construct leakage-prevention groups.

    This is intentionally conservative and is NOT the
    production SmishSentinel preprocessing pipeline.
    """

    text = str(text).lower()

    # URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        "<URL>",
        text,
    )

    # Email addresses
    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b",
        "<EMAIL>",
        text,
    )

    # Long numeric values
    text = re.sub(
        r"\b\d{4,}\b",
        "<NUMBER>",
        text,
    )

    # Whitespace
    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


df["template_group"] = (
    df["message"]
    .apply(normalize_template)
)


# ------------------------------------------------------------
# Template statistics
# ------------------------------------------------------------

template_counts = (
    df["template_group"]
    .value_counts()
)

repeated_template_count = int(
    (template_counts > 1).sum()
)

rows_in_repeated_templates = int(
    df["template_group"]
    .isin(
        template_counts[
            template_counts > 1
        ].index
    )
    .sum()
)

print(
    f"Template groups: "
    f"{len(template_counts):,}"
)

print(
    f"Repeated template groups: "
    f"{repeated_template_count:,}"
)

print(
    f"Rows in repeated template groups: "
    f"{rows_in_repeated_templates:,}"
)

print()


# ------------------------------------------------------------
# First split: TRAIN vs TEMP
# ------------------------------------------------------------

groups = df["template_group"]

splitter_1 = GroupShuffleSplit(
    n_splits=1,
    test_size=(
        VALIDATION_SIZE
        + TEST_SIZE
    ),
    random_state=RANDOM_STATE,
)

train_indices, temp_indices = next(
    splitter_1.split(
        df,
        groups=groups,
    )
)

train_df = (
    df
    .iloc[train_indices]
    .copy()
)

temp_df = (
    df
    .iloc[temp_indices]
    .copy()
)


# ------------------------------------------------------------
# Second split: VALIDATION vs TEST
# ------------------------------------------------------------

temp_groups = (
    temp_df["template_group"]
)

# Validation should occupy 50% of the
# temporary 30% portion.
validation_fraction_of_temp = (
    VALIDATION_SIZE
    / (
        VALIDATION_SIZE
        + TEST_SIZE
    )
)

splitter_2 = GroupShuffleSplit(
    n_splits=1,
    test_size=(
        1
        - validation_fraction_of_temp
    ),
    random_state=RANDOM_STATE,
)

validation_indices, test_indices = next(
    splitter_2.split(
        temp_df,
        groups=temp_groups,
    )
)

validation_df = (
    temp_df
    .iloc[validation_indices]
    .copy()
)

test_df = (
    temp_df
    .iloc[test_indices]
    .copy()
)


# ------------------------------------------------------------
# Remove internal grouping column
# ------------------------------------------------------------

train_df = train_df.drop(
    columns=["template_group"]
)

validation_df = validation_df.drop(
    columns=["template_group"]
)

test_df = test_df.drop(
    columns=["template_group"]
)


# ------------------------------------------------------------
# Sort by record ID for deterministic files
# ------------------------------------------------------------

train_df = (
    train_df
    .sort_values("record_id")
    .reset_index(drop=True)
)

validation_df = (
    validation_df
    .sort_values("record_id")
    .reset_index(drop=True)
)

test_df = (
    test_df
    .sort_values("record_id")
    .reset_index(drop=True)
)


# ------------------------------------------------------------
# Verify total
# ------------------------------------------------------------

total_split_records = (
    len(train_df)
    + len(validation_df)
    + len(test_df)
)

if total_split_records != len(df):

    raise ValueError(
        "Split record counts do not "
        "equal the original dataset."
    )


# ------------------------------------------------------------
# Verify message overlap
# ------------------------------------------------------------

train_messages = set(
    train_df["message"]
)

validation_messages = set(
    validation_df["message"]
)

test_messages = set(
    test_df["message"]
)


train_validation_overlap = (
    train_messages
    & validation_messages
)

train_test_overlap = (
    train_messages
    & test_messages
)

validation_test_overlap = (
    validation_messages
    & test_messages
)


if (
    train_validation_overlap
    or train_test_overlap
    or validation_test_overlap
):

    raise ValueError(
        "Message leakage detected."
    )


# ------------------------------------------------------------
# Verify template-group overlap
# ------------------------------------------------------------

train_templates = set(
    train_df["message"]
    .apply(normalize_template)
)

validation_templates = set(
    validation_df["message"]
    .apply(normalize_template)
)

test_templates = set(
    test_df["message"]
    .apply(normalize_template)
)


template_overlap_train_validation = (
    train_templates
    & validation_templates
)

template_overlap_train_test = (
    train_templates
    & test_templates
)

template_overlap_validation_test = (
    validation_templates
    & test_templates
)


if (
    template_overlap_train_validation
    or template_overlap_train_test
    or template_overlap_validation_test
):

    raise ValueError(
        "Template leakage detected."
    )


# ------------------------------------------------------------
# Print split sizes
# ------------------------------------------------------------

print("=" * 70)
print("SPLIT RESULTS")
print("=" * 70)

print(
    f"Training:   {len(train_df):,}"
)

print(
    f"Validation: {len(validation_df):,}"
)

print(
    f"Test:       {len(test_df):,}"
)

print(
    f"Total:      {total_split_records:,}"
)

print()


# ------------------------------------------------------------
# Class distributions
# ------------------------------------------------------------

def print_distribution(
    name,
    dataset,
):

    counts = (
        dataset["label"]
        .value_counts()
        .sort_index()
    )

    print(
        f"{name} class distribution:"
    )

    for label in [0, 1]:

        count = int(
            counts.get(label, 0)
        )

        percentage = (
            count
            / len(dataset)
            * 100
        )

        class_name = (
            "Legitimate"
            if label == 0
            else "Smishing"
        )

        print(
            f"  {class_name}: "
            f"{count:,} "
            f"({percentage:.2f}%)"
        )

    print()


print_distribution(
    "Training",
    train_df,
)

print_distribution(
    "Validation",
    validation_df,
)

print_distribution(
    "Test",
    test_df,
)


# ------------------------------------------------------------
# Source distributions
# ------------------------------------------------------------

print("Training sources:")

print(
    train_df["source"]
    .value_counts()
    .to_string()
)

print()

print("Validation sources:")

print(
    validation_df["source"]
    .value_counts()
    .to_string()
)

print()

print("Test sources:")

print(
    test_df["source"]
    .value_counts()
    .to_string()
)

print()


# ------------------------------------------------------------
# Save splits
# ------------------------------------------------------------

TRAIN_PATH = (
    OUTPUT_DIR
    / "final_train.csv"
)

VALIDATION_PATH = (
    OUTPUT_DIR
    / "final_validation.csv"
)

TEST_PATH = (
    OUTPUT_DIR
    / "final_test.csv"
)


train_df.to_csv(
    TRAIN_PATH,
    index=False,
    encoding="utf-8",
)

validation_df.to_csv(
    VALIDATION_PATH,
    index=False,
    encoding="utf-8",
)

test_df.to_csv(
    TEST_PATH,
    index=False,
    encoding="utf-8",
)


# ------------------------------------------------------------
# Save split report
# ------------------------------------------------------------

report = {
    "random_state": RANDOM_STATE,

    "requested_split": {
        "train": TRAIN_SIZE,
        "validation": VALIDATION_SIZE,
        "test": TEST_SIZE,
    },

    "actual_records": {
        "total": int(len(df)),
        "train": int(len(train_df)),
        "validation": int(len(validation_df)),
        "test": int(len(test_df)),
    },

    "template_statistics": {
        "total_template_groups":
            int(len(template_counts)),

        "repeated_template_groups":
            repeated_template_count,

        "rows_in_repeated_templates":
            rows_in_repeated_templates,
    },

    "message_overlap": {
        "train_validation": 0,
        "train_test": 0,
        "validation_test": 0,
    },

    "template_overlap": {
        "train_validation": 0,
        "train_test": 0,
        "validation_test": 0,
    },

    "class_distribution": {
        "train":
            train_df["label"]
            .value_counts()
            .sort_index()
            .to_dict(),

        "validation":
            validation_df["label"]
            .value_counts()
            .sort_index()
            .to_dict(),

        "test":
            test_df["label"]
            .value_counts()
            .sort_index()
            .to_dict(),
    },

    "files": {
        "train":
            str(TRAIN_PATH),

        "validation":
            str(VALIDATION_PATH),

        "test":
            str(TEST_PATH),
    },
}


REPORT_PATH = (
    METRICS_DIR
    / "final_split_report.json"
)

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        report,
        f,
        indent=2,
    )


# ------------------------------------------------------------
# Final output
# ------------------------------------------------------------

print("=" * 70)
print("FINAL LEAKAGE-SAFE SPLIT CREATED")
print("=" * 70)

print(
    f"Train:      {TRAIN_PATH}"
)

print(
    f"Validation: {VALIDATION_PATH}"
)

print(
    f"Test:       {TEST_PATH}"
)

print(
    f"Report:     {REPORT_PATH}"
)

print()

print(
    "Message overlap: PASSED"
)

print(
    "Template overlap: PASSED"
)

print()

print(
    "Original combined dataset was NOT modified."
)