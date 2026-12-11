from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split


# ============================================================
# SmishSentinel - Leakage-Controlled Dataset Split
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "SMSSpamCollection"
)

PROCESSED_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
)

RANDOM_STATE = 42


def load_dataset():
    """Load the original UCI SMS Spam Collection."""

    df = pd.read_csv(
        DATASET_PATH,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="utf-8",
        keep_default_na=False,
    )

    return df


def create_splits(df):
    """
    Remove exact duplicate messages before splitting.

    This prevents identical messages from appearing in
    both training and evaluation sets.
    """

    unique_df = df.drop_duplicates(
        subset=["message"]
    ).reset_index(drop=True)

    print(f"Original parsed records: {len(df)}")
    print(f"Unique messages: {len(unique_df)}")
    print(
        f"Removed duplicate rows: "
        f"{len(df) - len(unique_df)}"
    )

    train_df, temp_df = train_test_split(
        unique_df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=unique_df["label"],
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp_df["label"],
    )

    return train_df, val_df, test_df


def verify_splits(train_df, val_df, test_df):

    print("\n" + "=" * 60)
    print("SPLIT SIZES")
    print("=" * 60)

    print(f"Training:   {len(train_df)}")
    print(f"Validation: {len(val_df)}")
    print(f"Test:       {len(test_df)}")
    print(
        f"Total:      "
        f"{len(train_df) + len(val_df) + len(test_df)}"
    )

    print("\n" + "=" * 60)
    print("CLASS DISTRIBUTION")
    print("=" * 60)

    for name, split in [
        ("Training", train_df),
        ("Validation", val_df),
        ("Test", test_df),
    ]:

        print(f"\n{name}:")
        print(split["label"].value_counts())

        percentages = (
            split["label"]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
        )

        print("Percentages:")
        print(percentages)

    print("\n" + "=" * 60)
    print("LEAKAGE CHECK")
    print("=" * 60)

    train_messages = set(train_df["message"])
    val_messages = set(val_df["message"])
    test_messages = set(test_df["message"])

    train_val_overlap = (
        train_messages & val_messages
    )

    train_test_overlap = (
        train_messages & test_messages
    )

    val_test_overlap = (
        val_messages & test_messages
    )

    print(
        f"Train/Validation overlap: "
        f"{len(train_val_overlap)}"
    )

    print(
        f"Train/Test overlap: "
        f"{len(train_test_overlap)}"
    )

    print(
        f"Validation/Test overlap: "
        f"{len(val_test_overlap)}"
    )

    if (
        len(train_val_overlap) == 0
        and len(train_test_overlap) == 0
        and len(val_test_overlap) == 0
    ):
        print("\nLeakage check: PASSED")
    else:
        print("\nLeakage check: FAILED")


def main():

    print("=" * 60)
    print("SmishSentinel - Dataset Split Pipeline")
    print("=" * 60)

    df = load_dataset()

    train_df, val_df, test_df = create_splits(df)

    verify_splits(
        train_df,
        val_df,
        test_df
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_path = PROCESSED_DIR / "train.csv"
    val_path = PROCESSED_DIR / "validation.csv"
    test_path = PROCESSED_DIR / "test.csv"

    train_df.to_csv(
        train_path,
        index=False,
        encoding="utf-8"
    )

    val_df.to_csv(
        val_path,
        index=False,
        encoding="utf-8"
    )

    test_df.to_csv(
        test_path,
        index=False,
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("FILES SAVED")
    print("=" * 60)

    print(train_path)
    print(val_path)
    print(test_path)

    print("\nDataset split pipeline: PASSED")


if __name__ == "__main__":
    main()