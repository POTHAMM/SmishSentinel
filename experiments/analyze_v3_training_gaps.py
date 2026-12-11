import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd


TRAIN_PATH = Path("datasets/processed/final_train_augmented_v1.csv")


def contains_any(text, terms):
    text = str(text).lower()
    return any(term in text for term in terms)


def main():
    df = pd.read_csv(TRAIN_PATH)

    print("=" * 80)
    print("SmishSentinel - V3 Training Gap Analysis")
    print("=" * 80)

    print(f"\nTraining samples: {len(df)}")
    print(f"Legitimate      : {(df['label'] == 0).sum()}")
    print(f"Smishing        : {(df['label'] == 1).sum()}")

    categories = {
        "short_messages": lambda x: len(str(x).split()) <= 5,

        "url_present": lambda x: (
            "http://" in str(x).lower()
            or "https://" in str(x).lower()
            or "www." in str(x).lower()
        ),

        "resource_sharing": lambda x: contains_any(
            x,
            [
                "website",
                "web site",
                "article",
                "documentation",
                "document",
                "form",
                "link",
                "meeting",
                "attached",
                "attachment",
            ],
        ),

        "conversational": lambda x: contains_any(
            x,
            [
                "hello",
                "hi",
                "hey",
                "good morning",
                "good evening",
                "thanks",
                "thank you",
                "see you",
                "call me",
            ],
        ),

        "security_language": lambda x: contains_any(
            x,
            [
                "account",
                "password",
                "login",
                "security",
                "verify",
                "verification",
                "alert",
                "transaction",
            ],
        ),

        "financial_language": lambda x: contains_any(
            x,
            [
                "payment",
                "paid",
                "bank",
                "money",
                "transfer",
                "refund",
                "invoice",
                "amount",
            ],
        ),

        "delivery_language": lambda x: contains_any(
            x,
            [
                "package",
                "parcel",
                "delivery",
                "delivered",
                "courier",
                "shipment",
                "order",
            ],
        ),

        "reward_language": lambda x: contains_any(
            x,
            [
                "reward",
                "offer",
                "discount",
                "free",
                "prize",
                "winner",
                "win",
                "bonus",
            ],
        ),
    }

    print("\n" + "-" * 80)
    print("CATEGORY DISTRIBUTION")
    print("-" * 80)

    rows = []

    for category, detector in categories.items():
        mask = df["message"].apply(detector)

        total = int(mask.sum())
        legit = int(((df["label"] == 0) & mask).sum())
        smish = int(((df["label"] == 1) & mask).sum())

        legit_pct = (
            legit / int((df["label"] == 0).sum()) * 100
            if (df["label"] == 0).sum()
            else 0
        )

        smish_pct = (
            smish / int((df["label"] == 1).sum()) * 100
            if (df["label"] == 1).sum()
            else 0
        )

        rows.append(
            {
                "category": category,
                "total": total,
                "legitimate": legit,
                "smishing": smish,
                "legitimate_pct": legit_pct,
                "smishing_pct": smish_pct,
            }
        )

    result = pd.DataFrame(rows)

    print(
        result.to_string(
            index=False,
            formatters={
                "legitimate_pct": "{:.2f}%".format,
                "smishing_pct": "{:.2f}%".format,
            },
        )
    )

    print("\n" + "-" * 80)
    print("LEGITIMATE EXAMPLES FROM EACH CATEGORY")
    print("-" * 80)

    for category, detector in categories.items():
        subset = df[(df["label"] == 0) & df["message"].apply(detector)]

        print(f"\n[{category}] legitimate={len(subset)}")

        if len(subset) > 0:
            for message in subset["message"].head(5):
                print(f"  - {message}")

    print("\n" + "-" * 80)
    print("SMISHING EXAMPLES FROM EACH CATEGORY")
    print("-" * 80)

    for category, detector in categories.items():
        subset = df[(df["label"] == 1) & df["message"].apply(detector)]

        print(f"\n[{category}] smishing={len(subset)}")

        if len(subset) > 0:
            for message in subset["message"].head(5):
                print(f"  - {message}")

    output = Path("results/metrics/v3_training_gap_analysis.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)

    print("\n" + "=" * 80)
    print(f"Saved: {output}")
    print("=" * 80)


if __name__ == "__main__":
    main()