from pathlib import Path
import csv
import pandas as pd


# ============================================================
# SmishSentinel - UCI SMS Spam Dataset Loader
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "raw"
    / "SMSSpamCollection"
)


def load_sms_dataset():
    """
    Load the UCI SMS Spam Collection.

    The original dataset format is:

        label<TAB>message

    The raw file is read using Python's csv module so that
    quoted messages are handled consistently.
    """

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {DATASET_PATH}"
        )

    records = []

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8",
        newline=""
    ) as file:

        reader = csv.reader(
            file,
            delimiter="\t",
            quotechar='"'
        )

        for row_number, row in enumerate(reader, start=1):

            if len(row) != 2:
                raise ValueError(
                    f"Invalid row {row_number}: "
                    f"expected 2 columns, found {len(row)}"
                )

            label, message = row

            records.append(
                {
                    "label": label,
                    "message": message
                }
            )

    df = pd.DataFrame(records)

    return df


def main():

    print("=" * 60)
    print("SmishSentinel - UCI SMS Dataset Loader")
    print("=" * 60)

    df = load_sms_dataset()

    print("\nDataset path:")
    print(DATASET_PATH)

    print(f"\nTotal messages: {len(df)}")

    # --------------------------------------------------------
    # Class distribution
    # --------------------------------------------------------

    print("\n" + "-" * 60)
    print("Class Distribution")
    print("-" * 60)

    print(df["label"].value_counts())

    # --------------------------------------------------------
    # Class percentages
    # --------------------------------------------------------

    print("\n" + "-" * 60)
    print("Class Percentages")
    print("-" * 60)

    percentages = (
        df["label"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    for label, percentage in percentages.items():
        print(f"{label}: {percentage}%")

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    print("\n" + "-" * 60)
    print("Missing Values")
    print("-" * 60)

    print(df.isnull().sum())

    # --------------------------------------------------------
    # Duplicate analysis
    # --------------------------------------------------------

    print("\n" + "-" * 60)
    print("Duplicate Analysis")
    print("-" * 60)

    duplicate_messages = df["message"].duplicated().sum()
    duplicate_rows = df.duplicated().sum()

    print(
        f"Duplicate message rows: "
        f"{duplicate_messages}"
    )

    print(
        f"Duplicate complete rows: "
        f"{duplicate_rows}"
    )

    # --------------------------------------------------------
    # Message statistics
    # --------------------------------------------------------

    print("\n" + "-" * 60)
    print("Message Statistics")
    print("-" * 60)

    message_lengths = df["message"].str.len()

    print(
        f"Average message length: "
        f"{message_lengths.mean():.2f} characters"
    )

    print(
        f"Minimum message length: "
        f"{message_lengths.min()} characters"
    )

    print(
        f"Maximum message length: "
        f"{message_lengths.max()} characters"
    )

    # --------------------------------------------------------
    # First five records
    # --------------------------------------------------------

    print("\n" + "-" * 60)
    print("First 5 Records")
    print("-" * 60)

    print(
        df.head().to_string(index=False)
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    print("\n" + "-" * 60)
    print("Dataset Validation")
    print("-" * 60)

    valid_labels = set(df["label"].unique())

    if valid_labels == {"ham", "spam"}:
        print("Labels: PASSED")
    else:
        print(
            f"Labels: FAILED - {valid_labels}"
        )

    if len(df) == 5574:
        print("Dataset size: PASSED")
    else:
        print(
            f"Dataset size: WARNING - "
            f"expected 5574, found {len(df)}"
        )

    if df["message"].isnull().sum() == 0:
        print("Missing messages: PASSED")
    else:
        print("Missing messages: FAILED")

    print("\n" + "=" * 60)
    print("Dataset loader test completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()