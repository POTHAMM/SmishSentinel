from pathlib import Path
import json

import pandas as pd


# ============================================================
# SmishSentinel - Combined Binary Dataset
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


SMISHING_PATH = (
    PROCESSED_DIR
    / "smishing_canonical.csv"
)

LEGITIMATE_PATH = (
    PROCESSED_DIR
    / "legitimate_canonical.csv"
)


# ------------------------------------------------------------
# Check files
# ------------------------------------------------------------

if not SMISHING_PATH.exists():
    raise FileNotFoundError(
        f"Missing:\n{SMISHING_PATH}"
    )

if not LEGITIMATE_PATH.exists():
    raise FileNotFoundError(
        f"Missing:\n{LEGITIMATE_PATH}"
    )


print("=" * 70)
print("SmishSentinel - Combined Binary Dataset")
print("=" * 70)

print()


# ------------------------------------------------------------
# Load datasets
# ------------------------------------------------------------

smishing = pd.read_csv(
    SMISHING_PATH
)

legitimate = pd.read_csv(
    LEGITIMATE_PATH
)


print(
    f"Smishing records: "
    f"{len(smishing):,}"
)

print(
    f"Legitimate records: "
    f"{len(legitimate):,}"
)

print()


# ------------------------------------------------------------
# Validate source labels
# ------------------------------------------------------------

if not (
    smishing["label"]
    .eq(1)
    .all()
):

    raise ValueError(
        "Smishing dataset contains "
        "unexpected labels."
    )


if not (
    legitimate["label"]
    .eq(0)
    .all()
):

    raise ValueError(
        "Legitimate dataset contains "
        "unexpected labels."
    )


# ------------------------------------------------------------
# Combine
# ------------------------------------------------------------

combined = pd.concat(
    [
        legitimate,
        smishing,
    ],
    ignore_index=True,
)


# ------------------------------------------------------------
# Final text normalization
# ------------------------------------------------------------

combined["message"] = (
    combined["message"]
    .astype(str)
    .str.strip()
)


# ------------------------------------------------------------
# Remove empty messages
# ------------------------------------------------------------

before_empty = len(combined)

combined = combined[
    combined["message"].str.len() > 0
].copy()

removed_empty = (
    before_empty
    - len(combined)
)


# ------------------------------------------------------------
# Cross-source duplicate check
# ------------------------------------------------------------

duplicate_messages = (
    combined["message"]
    .duplicated()
)

duplicate_count = int(
    duplicate_messages.sum()
)


print(
    f"Empty messages removed: "
    f"{removed_empty:,}"
)

print(
    f"Duplicate messages after "
    f"combination: "
    f"{duplicate_count:,}"
)


if duplicate_count != 0:

    raise ValueError(
        "Cross-dataset duplicate messages "
        "were found after combination. "
        "Do not proceed until resolved."
    )


# ------------------------------------------------------------
# Add stable record ID
# ------------------------------------------------------------

combined.insert(
    0,
    "record_id",
    [
        f"SMS-{i:06d}"
        for i in range(
            1,
            len(combined) + 1,
        )
    ],
)


# ------------------------------------------------------------
# Reorder columns
# ------------------------------------------------------------

column_order = [
    "record_id",
    "message",
    "label",
    "source",
    "language",
    "scam_type",
    "sender_id",
    "url_shortener",
    "named_entity",
    "lure_principles",
]

combined = combined[
    column_order
]


# ------------------------------------------------------------
# Shuffle reproducibly
# ------------------------------------------------------------

combined = (
    combined
    .sample(
        frac=1,
        random_state=42,
    )
    .reset_index(drop=True)
)


# ------------------------------------------------------------
# Class distribution
# ------------------------------------------------------------

class_counts = (
    combined["label"]
    .value_counts()
    .sort_index()
)

class_percentages = (
    combined["label"]
    .value_counts(
        normalize=True
    )
    .sort_index()
    * 100
)


print()
print("Class distribution:")
print()


for label in class_counts.index:

    class_name = (
        "Legitimate"
        if label == 0
        else "Smishing"
    )

    print(
        f"{class_name}: "
        f"{class_counts[label]:,} "
        f"({class_percentages[label]:.2f}%)"
    )


print()


# ------------------------------------------------------------
# Source distribution
# ------------------------------------------------------------

print("Source distribution:")

print(
    combined["source"]
    .value_counts()
    .to_string()
)

print()


# ------------------------------------------------------------
# Save combined dataset
# ------------------------------------------------------------

OUTPUT_PATH = (
    PROCESSED_DIR
    / "smishsentinel_combined.csv"
)

combined.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8",
)


# ------------------------------------------------------------
# Save dataset summary
# ------------------------------------------------------------

summary = {
    "total_records":
        int(len(combined)),

    "legitimate_records":
        int(
            class_counts.get(0, 0)
        ),

    "smishing_records":
        int(
            class_counts.get(1, 0)
        ),

    "class_percentages": {
        "legitimate":
            float(
                class_percentages.get(
                    0,
                    0,
                )
            ),

        "smishing":
            float(
                class_percentages.get(
                    1,
                    0,
                )
            ),
    },

    "duplicate_messages":
        duplicate_count,

    "empty_messages_removed":
        removed_empty,

    "random_seed":
        42,

    "columns":
        combined.columns.tolist(),
}


SUMMARY_PATH = (
    OUTPUT_DIR
    / "combined_dataset_summary.json"
)

with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        summary,
        f,
        indent=2,
    )


# ------------------------------------------------------------
# Final output
# ------------------------------------------------------------

print("=" * 70)
print("COMBINED DATASET CREATED")
print("=" * 70)

print(
    f"Total records: "
    f"{len(combined):,}"
)

print(
    f"Output: {OUTPUT_PATH}"
)

print(
    f"Summary: {SUMMARY_PATH}"
)

print()

print(
    "Original source datasets were NOT modified."
)