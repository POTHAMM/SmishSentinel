from pathlib import Path
import re

import pandas as pd


# ============================================================
# SmishSentinel - Template Group Consistency Verification
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
)


# ------------------------------------------------------------
# EXACT SAME NORMALIZATION USED BY SPLIT SCRIPT
# ------------------------------------------------------------

def normalize_template(text: str) -> str:
    """
    Conservative normalization used only for
    leakage-prevention template grouping.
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


# ------------------------------------------------------------
# Files to verify
# ------------------------------------------------------------

files = {
    "Smishing canonical":
        PROCESSED_DIR
        / "smishing_canonical.csv",

    "Combined dataset":
        PROCESSED_DIR
        / "smishsentinel_combined.csv",

    "Final train":
        PROCESSED_DIR
        / "final_train.csv",

    "Final validation":
        PROCESSED_DIR
        / "final_validation.csv",

    "Final test":
        PROCESSED_DIR
        / "final_test.csv",
}


# ------------------------------------------------------------
# Header
# ------------------------------------------------------------

print("=" * 70)
print("SmishSentinel - Template Group Consistency Verification")
print("=" * 70)

print()


# ------------------------------------------------------------
# Analyze each file
# ------------------------------------------------------------

results = {}

for name, path in files.items():

    if not path.exists():

        print(
            f"{name}: FILE NOT FOUND"
        )

        continue

    df = pd.read_csv(path)

    messages = (
        df["message"]
        .astype(str)
        .str.strip()
    )

    normalized = (
        messages
        .apply(normalize_template)
    )

    counts = normalized.value_counts()

    repeated_groups = counts[
        counts > 1
    ]

    rows_in_repeated = int(
        normalized.isin(
            repeated_groups.index
        ).sum()
    )

    results[name] = {
        "rows": len(df),
        "unique_messages":
            messages.nunique(),
        "template_groups":
            normalized.nunique(),
        "repeated_template_groups":
            len(repeated_groups),
        "rows_in_repeated_templates":
            rows_in_repeated,
    }

    print("-" * 70)
    print(name)
    print("-" * 70)

    print(
        f"Rows: "
        f"{len(df):,}"
    )

    print(
        f"Unique messages: "
        f"{messages.nunique():,}"
    )

    print(
        f"Template groups: "
        f"{normalized.nunique():,}"
    )

    print(
        f"Repeated template groups: "
        f"{len(repeated_groups):,}"
    )

    print(
        f"Rows in repeated templates: "
        f"{rows_in_repeated:,}"
    )

    print()


# ------------------------------------------------------------
# Verify the smishing subset inside combined dataset
# ------------------------------------------------------------

combined_path = (
    PROCESSED_DIR
    / "smishsentinel_combined.csv"
)

if combined_path.exists():

    combined = pd.read_csv(
        combined_path
    )

    smishing_combined = combined[
        combined["label"] == 1
    ].copy()

    normalized = (
        smishing_combined["message"]
        .astype(str)
        .str.strip()
        .apply(normalize_template)
    )

    counts = normalized.value_counts()

    repeated_groups = counts[
        counts > 1
    ]

    rows_in_repeated = int(
        normalized.isin(
            repeated_groups.index
        ).sum()
    )

    print("=" * 70)
    print("SMISHING SUBSET INSIDE COMBINED DATASET")
    print("=" * 70)

    print(
        f"Smishing rows: "
        f"{len(smishing_combined):,}"
    )

    print(
        f"Unique messages: "
        f"{normalized.nunique():,}"
    )

    print(
        f"Repeated template groups: "
        f"{len(repeated_groups):,}"
    )

    print(
        f"Rows in repeated templates: "
        f"{rows_in_repeated:,}"
    )

    print()


# ------------------------------------------------------------
# Verify template overlap across final splits
# ------------------------------------------------------------

split_paths = {
    "train":
        PROCESSED_DIR
        / "final_train.csv",

    "validation":
        PROCESSED_DIR
        / "final_validation.csv",

    "test":
        PROCESSED_DIR
        / "final_test.csv",
}


split_templates = {}

for name, path in split_paths.items():

    df = pd.read_csv(path)

    split_templates[name] = set(
        df["message"]
        .astype(str)
        .str.strip()
        .apply(normalize_template)
    )


train_validation = (
    split_templates["train"]
    & split_templates["validation"]
)

train_test = (
    split_templates["train"]
    & split_templates["test"]
)

validation_test = (
    split_templates["validation"]
    & split_templates["test"]
)


print("=" * 70)
print("FINAL SPLIT TEMPLATE OVERLAP")
print("=" * 70)

print(
    f"Train ↔ Validation: "
    f"{len(train_validation):,}"
)

print(
    f"Train ↔ Test: "
    f"{len(train_test):,}"
)

print(
    f"Validation ↔ Test: "
    f"{len(validation_test):,}"
)

print()


if (
    len(train_validation) == 0
    and len(train_test) == 0
    and len(validation_test) == 0
):

    print(
        "Template leakage check: PASSED"
    )

else:

    print(
        "Template leakage check: FAILED"
    )


print()


# ------------------------------------------------------------
# Important consistency check
# ------------------------------------------------------------

if (
    "Smishing canonical" in results
    and "Combined dataset" in results
):

    smishing_groups = results[
        "Smishing canonical"
    ]["repeated_template_groups"]

    combined_groups = results[
        "Combined dataset"
    ]["repeated_template_groups"]

    print("=" * 70)
    print("CONSISTENCY CHECK")
    print("=" * 70)

    print(
        f"Smishing canonical repeated groups: "
        f"{smishing_groups:,}"
    )

    print(
        f"Combined repeated groups: "
        f"{combined_groups:,}"
    )

    if combined_groups < smishing_groups:

        print()
        print(
            "WARNING: Combined dataset has fewer "
            "repeated template groups than the "
            "smishing canonical dataset."
        )

        print(
            "This requires investigation before "
            "finalizing the split."
        )

    else:

        print()
        print(
            "Repeated-template count is consistent."
        )


print()
print("=" * 70)
print("VERIFICATION COMPLETE")
print("=" * 70)