from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DATASET = PROJECT_ROOT / "datasets" / "processed" / "final_train.csv"

KEYWORD_GROUPS = {
    "security": [
        "login",
        "logged in",
        "new device",
        "security",
        "support",
        "password",
    ],
    "financial": [
        "payment",
        "paid",
        "transaction",
        "account",
        "bank",
        "rs.",
        "inr",
    ],
    "delivery": [
        "package",
        "parcel",
        "delivery",
        "delivered",
        "arrive",
        "shipment",
    ],
}


def contains_any(text: str, keywords: list[str]) -> bool:
    text = str(text).lower()
    return any(keyword in text for keyword in keywords)


print("=" * 78)
print("SmishSentinel - Training Vocabulary Audit")
print("=" * 78)

print(f"\nDataset: {DATASET}")

df = pd.read_csv(DATASET)

print(f"Total training messages: {len(df)}")
print("\nOverall class distribution:")
print(df["label"].value_counts().sort_index())

print("\nLabel mapping:")
print("0 = legitimate")
print("1 = smishing")


for group_name, keywords in KEYWORD_GROUPS.items():

    mask = df["message"].apply(
        lambda x: contains_any(x, keywords)
    )

    subset = df[mask].copy()

    legitimate = int((subset["label"] == 0).sum())
    smishing = int((subset["label"] == 1).sum())
    total = len(subset)

    print("\n" + "-" * 78)
    print(f"{group_name.upper()} VOCABULARY")
    print("-" * 78)

    print(f"Keywords: {', '.join(keywords)}")
    print(f"Matching messages: {total}")
    print(f"Legitimate: {legitimate}")
    print(f"Smishing: {smishing}")

    if total:
        print(
            f"Smishing proportion: "
            f"{smishing / total * 100:.2f}%"
        )

    print("\nLEGITIMATE EXAMPLES")

    legit_examples = subset[
        subset["label"] == 0
    ]["message"].head(10)

    for message in legit_examples:
        print(f"  - {message}")

    print("\nSMISHING EXAMPLES")

    smish_examples = subset[
        subset["label"] == 1
    ]["message"].head(10)

    for message in smish_examples:
        print(f"  - {message}")


print("\n" + "=" * 78)
print("AUDIT COMPLETE")
print("=" * 78)