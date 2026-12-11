from pathlib import Path
import pandas as pd


# ============================================================
# SmishSentinel - Duplicate Count Reconciliation
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "fishing_for_smishing"
)

csv_files = list(
    DATASET_DIR.rglob("final_dataset_output.csv")
)

if not csv_files:
    raise FileNotFoundError(
        "final_dataset_output.csv was not found."
    )

DATASET_PATH = csv_files[0]

print("=" * 70)
print("SmishSentinel - Duplicate Count Reconciliation")
print("=" * 70)

print(f"Dataset: {DATASET_PATH}")
print()


# ------------------------------------------------------------
# Load original dataset
# ------------------------------------------------------------

df = pd.read_csv(DATASET_PATH)

print(f"Original rows: {len(df):,}")
print()


# ------------------------------------------------------------
# Method 1 - exact duplicate rows
# ------------------------------------------------------------

duplicate_rows_method_1 = int(
    df.duplicated().sum()
)

print(
    "Method 1 - exact duplicate rows:",
    f"{duplicate_rows_method_1:,}"
)


# ------------------------------------------------------------
# Method 2 - duplicate after text stripping
# ------------------------------------------------------------

df_text_normalized = df.copy()

df_text_normalized["text"] = (
    df_text_normalized["text"]
    .astype(str)
    .str.strip()
)

duplicate_rows_method_2 = int(
    df_text_normalized.duplicated().sum()
)

print(
    "Method 2 - after stripping text:",
    f"{duplicate_rows_method_2:,}"
)


# ------------------------------------------------------------
# Method 3 - duplicate text only
# ------------------------------------------------------------

duplicate_text_rows = int(
    df_text_normalized["text"].duplicated().sum()
)

unique_texts = int(
    df_text_normalized["text"].nunique()
)

print(
    "Duplicate text rows:",
    f"{duplicate_text_rows:,}"
)

print(
    "Unique message texts:",
    f"{unique_texts:,}"
)


# ------------------------------------------------------------
# Method 4 - duplicate rows after removing index-like
# metadata
# ------------------------------------------------------------

columns_without_time = [
    column
    for column in df_text_normalized.columns
    if column != "time"
]

duplicate_without_time = int(
    df_text_normalized[
        columns_without_time
    ].duplicated().sum()
)

print(
    "Duplicate rows excluding time:",
    f"{duplicate_without_time:,}"
)


# ------------------------------------------------------------
# Duplicate text with different metadata
# ------------------------------------------------------------

text_group = (
    df_text_normalized
    .groupby("text")
    .agg(
        occurrences=("text", "size"),
        unique_times=("time", "nunique"),
        unique_senders=("sender_id", "nunique"),
        unique_languages=("language", "nunique"),
        unique_scam_types=("scam_type", "nunique"),
    )
)

repeated_text_groups = text_group[
    text_group["occurrences"] > 1
]

print()
print(
    "Distinct repeated message texts:",
    f"{len(repeated_text_groups):,}"
)

print(
    "Repeated texts with multiple scam types:",
    f"{(repeated_text_groups['unique_scam_types'] > 1).sum():,}"
)

print(
    "Repeated texts with multiple languages:",
    f"{(repeated_text_groups['unique_languages'] > 1).sum():,}"
)


# ------------------------------------------------------------
# Compare duplicate definitions
# ------------------------------------------------------------

print()
print("=" * 70)
print("RECONCILIATION")
print("=" * 70)

print(
    f"Exact duplicate rows: "
    f"{duplicate_rows_method_1:,}"
)

print(
    f"Duplicate rows after text stripping: "
    f"{duplicate_rows_method_2:,}"
)

print(
    f"Duplicate message texts: "
    f"{duplicate_text_rows:,}"
)

print(
    f"Unique message texts: "
    f"{unique_texts:,}"
)

print(
    f"Duplicate rows excluding time: "
    f"{duplicate_without_time:,}"
)

print()


# ------------------------------------------------------------
# Explain discrepancy
# ------------------------------------------------------------

difference = (
    duplicate_rows_method_2
    - duplicate_rows_method_1
)

if difference == 0:

    print(
        "No discrepancy found between the two "
        "exact-row duplicate definitions."
    )

else:

    print(
        "Difference between exact-row methods:",
        f"{difference:+,}"
    )

    print(
        "This difference is caused by normalization "
        "of the text field before duplicate detection."
    )


print()
print("=" * 70)
print("RECONCILIATION COMPLETE")
print("=" * 70)