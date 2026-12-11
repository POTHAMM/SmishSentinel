from pathlib import Path
import pandas as pd


# ============================================================
# SmishSentinel - Canonical Smishing Dataset
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "fishing_for_smishing"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ------------------------------------------------------------
# Locate source dataset
# ------------------------------------------------------------

csv_files = list(
    DATASET_DIR.rglob("final_dataset_output.csv")
)

if not csv_files:
    raise FileNotFoundError(
        "final_dataset_output.csv was not found."
    )

SOURCE_PATH = csv_files[0]

print("=" * 70)
print("SmishSentinel - Canonical Smishing Dataset")
print("=" * 70)

print(f"Source: {SOURCE_PATH}")
print()


# ------------------------------------------------------------
# Load
# ------------------------------------------------------------

df = pd.read_csv(SOURCE_PATH)

print(
    f"Original records: {len(df):,}"
)


# ------------------------------------------------------------
# Select useful fields
# ------------------------------------------------------------

canonical = pd.DataFrame()

canonical["message"] = (
    df["text"]
    .astype(str)
    .str.strip()
)

canonical["label"] = 1

canonical["source"] = (
    "Fishing for Smishing (IMC25)"
)

canonical["language"] = (
    df["language"]
)

canonical["scam_type"] = (
    df["scam_type"]
)

canonical["sender_id"] = (
    df["sender_id"]
)

canonical["url_shortener"] = (
    df["url_shortener"]
)

canonical["named_entity"] = (
    df["named_entity"]
)

canonical["lure_principles"] = (
    df["lure_principles"]
)


# ------------------------------------------------------------
# Remove empty messages
# ------------------------------------------------------------

before_empty_removal = len(canonical)

canonical = canonical[
    canonical["message"].notna()
    & (
        canonical["message"]
        .str.strip()
        != ""
    )
].copy()

removed_empty = (
    before_empty_removal
    - len(canonical)
)

print(
    f"Empty messages removed: "
    f"{removed_empty:,}"
)


# ------------------------------------------------------------
# Remove exact duplicate messages
# ------------------------------------------------------------

before_dedup = len(canonical)

canonical = (
    canonical
    .drop_duplicates(
        subset=["message"],
        keep="first",
    )
    .reset_index(drop=True)
)

removed_duplicates = (
    before_dedup
    - len(canonical)
)

print(
    f"Duplicate messages removed: "
    f"{removed_duplicates:,}"
)

print(
    f"Unique smishing messages: "
    f"{len(canonical):,}"
)

print()


# ------------------------------------------------------------
# Validate labels
# ------------------------------------------------------------

unique_labels = (
    canonical["label"]
    .unique()
    .tolist()
)

if unique_labels != [1]:

    raise ValueError(
        f"Unexpected labels found: "
        f"{unique_labels}"
    )


# ------------------------------------------------------------
# Save canonical dataset
# ------------------------------------------------------------

OUTPUT_PATH = (
    OUTPUT_DIR
    / "smishing_canonical.csv"
)

canonical.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8",
)


# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------

print("=" * 70)
print("CANONICAL DATASET CREATED")
print("=" * 70)

print(
    f"Records: {len(canonical):,}"
)

print(
    f"Columns: {len(canonical.columns)}"
)

print(
    f"Output: {OUTPUT_PATH}"
)

print()

print("Columns:")

for column in canonical.columns:
    print(
        f"  - {column}"
    )

print()

print("Scam type distribution:")

print(
    canonical["scam_type"]
    .fillna("<MISSING>")
    .value_counts()
    .to_string()
)

print()

print("Language distribution:")

print(
    canonical["language"]
    .fillna("<MISSING>")
    .value_counts()
    .head(20)
    .to_string()
)

print()

print(
    "Original dataset was NOT modified."
)