from pathlib import Path
import pandas as pd


# ============================================================
# SmishSentinel - Canonical Legitimate SMS Dataset
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

UCI_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "SMSSpamCollection"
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
# Check source
# ------------------------------------------------------------

if not UCI_PATH.exists():
    raise FileNotFoundError(
        f"UCI dataset not found at:\n{UCI_PATH}"
    )


print("=" * 70)
print("SmishSentinel - Canonical Legitimate SMS Dataset")
print("=" * 70)

print(f"Source: {UCI_PATH}")
print()


# ------------------------------------------------------------
# Load UCI dataset
# ------------------------------------------------------------

df = pd.read_csv(
    UCI_PATH,
    sep="\t",
    header=None,
    names=["label_original", "message"],
    encoding="utf-8",
)

print(
    f"Original UCI records: {len(df):,}"
)


# ------------------------------------------------------------
# Keep legitimate messages only
# ------------------------------------------------------------

legitimate = df[
    df["label_original"]
    .astype(str)
    .str.lower()
    == "ham"
].copy()

print(
    f"Legitimate messages before deduplication: "
    f"{len(legitimate):,}"
)


# ------------------------------------------------------------
# Clean message text
# ------------------------------------------------------------

legitimate["message"] = (
    legitimate["message"]
    .astype(str)
    .str.strip()
)


# ------------------------------------------------------------
# Remove empty messages
# ------------------------------------------------------------

before_empty = len(legitimate)

legitimate = legitimate[
    legitimate["message"].notna()
    & (
        legitimate["message"].str.strip()
        != ""
    )
].copy()

removed_empty = (
    before_empty
    - len(legitimate)
)

print(
    f"Empty messages removed: "
    f"{removed_empty:,}"
)


# ------------------------------------------------------------
# Remove duplicate messages
# ------------------------------------------------------------

before_dedup = len(legitimate)

legitimate = (
    legitimate
    .drop_duplicates(
        subset=["message"],
        keep="first",
    )
    .reset_index(drop=True)
)

removed_duplicates = (
    before_dedup
    - len(legitimate)
)

print(
    f"Duplicate messages removed: "
    f"{removed_duplicates:,}"
)


# ------------------------------------------------------------
# Create canonical schema
# ------------------------------------------------------------

canonical = pd.DataFrame()

canonical["message"] = (
    legitimate["message"]
)

canonical["label"] = 0

canonical["source"] = (
    "UCI SMS Spam Collection"
)

canonical["language"] = pd.NA
canonical["scam_type"] = pd.NA
canonical["sender_id"] = pd.NA
canonical["url_shortener"] = pd.NA
canonical["named_entity"] = pd.NA
canonical["lure_principles"] = pd.NA


# ------------------------------------------------------------
# Validate
# ------------------------------------------------------------

if canonical["message"].duplicated().any():
    raise ValueError(
        "Duplicate messages remain."
    )

if canonical["message"].isna().any():
    raise ValueError(
        "Missing messages remain."
    )

if canonical["label"].nunique() != 1:
    raise ValueError(
        "Unexpected labels found."
    )

if canonical["label"].iloc[0] != 0:
    raise ValueError(
        "Legitimate class must have label 0."
    )


# ------------------------------------------------------------
# Save
# ------------------------------------------------------------

OUTPUT_PATH = (
    OUTPUT_DIR
    / "legitimate_canonical.csv"
)

canonical.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8",
)


# ------------------------------------------------------------
# Final output
# ------------------------------------------------------------

print()
print("=" * 70)
print("CANONICAL LEGITIMATE DATASET CREATED")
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

print("Label distribution:")
print(
    canonical["label"]
    .value_counts()
    .to_string()
)

print()

print(
    "Original UCI dataset was NOT modified."
)