from pathlib import Path
import pandas as pd


BASE = Path(__file__).resolve().parents[1]

TRAIN_PATH = BASE / "datasets" / "processed" / "final_train.csv"
AUGMENTATION_PATH = (
    BASE / "datasets" / "processed" / "targeted_counterexamples_v1.csv"
)
OUTPUT_PATH = (
    BASE / "datasets" / "processed" / "final_train_augmented_v1.csv"
)


def main():
    print("=" * 70)
    print("SMISHSENTINEL V1 → V2 AUGMENTED TRAINING DATA")
    print("=" * 70)

    train = pd.read_csv(TRAIN_PATH)
    augmentation = pd.read_csv(AUGMENTATION_PATH)

    print(f"\nOriginal training samples: {len(train)}")
    print(f"Augmentation samples:      {len(augmentation)}")

    # ---------------------------------------------------------
    # Validate required columns
    # ---------------------------------------------------------

    required_train = {"message", "label"}
    required_aug = {"message", "label", "category", "source"}

    missing_train = required_train - set(train.columns)
    missing_aug = required_aug - set(augmentation.columns)

    if missing_train:
        raise ValueError(
            f"Training dataset missing columns: {missing_train}"
        )

    if missing_aug:
        raise ValueError(
            f"Augmentation dataset missing columns: {missing_aug}"
        )

    # ---------------------------------------------------------
    # Remove accidental duplicates inside augmentation
    # ---------------------------------------------------------

    augmentation = augmentation.copy()

    before = len(augmentation)

    augmentation["message"] = (
        augmentation["message"]
        .astype(str)
        .str.strip()
    )

    augmentation = augmentation.drop_duplicates(
        subset=["message"],
        keep="first",
    )

    removed = before - len(augmentation)

    print(f"Duplicate augmentation rows removed: {removed}")

    # ---------------------------------------------------------
    # Check overlap with original training data
    # ---------------------------------------------------------

    train_messages = set(
        train["message"]
        .astype(str)
        .str.strip()
    )

    overlap = set(
        augmentation["message"]
        .astype(str)
        .str.strip()
    ) & train_messages

    if overlap:
        raise ValueError(
            f"Found {len(overlap)} augmentation messages already "
            "present in training data."
        )

    # ---------------------------------------------------------
    # Prepare augmentation columns
    # ---------------------------------------------------------

    augmentation_for_train = pd.DataFrame(
        {
            "message": augmentation["message"],
            "label": augmentation["label"].astype(int),
            "source": augmentation["source"],
        }
    )

    # ---------------------------------------------------------
    # Preserve original training columns
    # ---------------------------------------------------------

    train_for_output = train.copy()

    # Add missing columns if necessary
    for column in ["source"]:
        if column not in train_for_output.columns:
            train_for_output[column] = "original_training_data"

    # ---------------------------------------------------------
    # Combine
    # ---------------------------------------------------------

    combined = pd.concat(
        [
            train_for_output,
            augmentation_for_train,
        ],
        ignore_index=True,
    )

    # ---------------------------------------------------------
    # Final duplicate check
    # ---------------------------------------------------------

    duplicate_messages = combined["message"].duplicated().sum()

    if duplicate_messages:
        raise ValueError(
            f"Combined training data contains "
            f"{duplicate_messages} duplicate messages."
        )

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------

    combined.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8",
    )

    # ---------------------------------------------------------
    # Report
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("AUGMENTATION SUMMARY")
    print("=" * 70)

    print(f"Original training samples: {len(train)}")
    print(f"Added counterexamples:     {len(augmentation)}")
    print(f"Augmented training samples:{len(combined)}")

    print("\nOriginal class distribution:")
    print(train["label"].value_counts().sort_index())

    print("\nAdded class distribution:")
    print(augmentation["label"].value_counts().sort_index())

    print("\nAugmented class distribution:")
    print(combined["label"].value_counts().sort_index())

    print("\nAdded samples by category:")
    print(
        augmentation
        .groupby(["category", "label"])
        .size()
        .to_string()
    )

    print("\nDuplicate messages in combined dataset:")
    print(duplicate_messages)

    print(f"\nSaved to:")
    print(OUTPUT_PATH)

    print("\nTraining data V2 preparation complete.")


if __name__ == "__main__":
    main()