from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE_TRAIN = ROOT / "datasets/processed/final_train_augmented_v1.csv"
V3_AUGMENTATION = ROOT / "datasets/processed/targeted_counterexamples_v2.csv"
OUTPUT = ROOT / "datasets/processed/final_train_augmented_v2.csv"


def main():
    print("=" * 80)
    print("SmishSentinel - V3 Training Set Construction")
    print("=" * 80)

    base = pd.read_csv(BASE_TRAIN)
    augmentation = pd.read_csv(V3_AUGMENTATION)

    print(f"\nExisting V2 training samples : {len(base)}")
    print(f"V3 augmentation samples      : {len(augmentation)}")

    print("\nExisting V2 class distribution:")
    print(base["label"].value_counts().sort_index().to_string())

    print("\nV3 augmentation class distribution:")
    print(augmentation["label"].value_counts().sort_index().to_string())

    # ---------------------------------------------------------------
    # Validate augmentation columns
    # ---------------------------------------------------------------

    required_columns = {"message", "label"}

    if not required_columns.issubset(base.columns):
        raise ValueError("Base training set is missing required columns.")

    if not required_columns.issubset(augmentation.columns):
        raise ValueError("V3 augmentation is missing required columns.")

    # ---------------------------------------------------------------
    # Check exact overlap before combining
    # ---------------------------------------------------------------

    base_messages = set(base["message"].astype(str))
    augmentation_messages = set(augmentation["message"].astype(str))

    exact_overlap = base_messages & augmentation_messages

    print(f"\nExact overlap before merge: {len(exact_overlap)}")

    if exact_overlap:
        print("\nOverlapping messages:")
        for message in sorted(exact_overlap):
            print("  -", message)

        raise ValueError(
            "Exact overlap detected. Do not create augmented training set."
        )

    # ---------------------------------------------------------------
    # Keep only compatible columns
    # ---------------------------------------------------------------

    augmentation_for_train = augmentation[
        ["message", "label"]
    ].copy()

    base_for_train = base.copy()

    # Make sure both contain compatible columns.
    missing_in_base = [
        column
        for column in augmentation_for_train.columns
        if column not in base_for_train.columns
    ]

    if missing_in_base:
        raise ValueError(
            f"Required columns missing from base: {missing_in_base}"
        )

    # ---------------------------------------------------------------
    # Combine
    # ---------------------------------------------------------------

    combined = pd.concat(
        [
            base_for_train,
            augmentation_for_train,
        ],
        ignore_index=True,
    )

    # ---------------------------------------------------------------
    # Final duplicate check
    # ---------------------------------------------------------------

    duplicate_messages = int(
        combined["message"].astype(str).duplicated().sum()
    )

    print(f"Duplicate messages after merge: {duplicate_messages}")

    if duplicate_messages:
        raise ValueError(
            "Duplicate messages found after combining training data."
        )

    # ---------------------------------------------------------------
    # Class distribution
    # ---------------------------------------------------------------

    print(f"\nFinal V3 training samples: {len(combined)}")

    print("\nFinal V3 class distribution:")
    print(
        combined["label"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # ---------------------------------------------------------------
    # Save
    # ---------------------------------------------------------------

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT, index=False)

    print("\n" + "=" * 80)
    print(f"Saved: {OUTPUT}")
    print("=" * 80)


if __name__ == "__main__":
    main()