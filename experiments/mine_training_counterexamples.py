from __future__ import annotations

from pathlib import Path
import re
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "final_train.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


CATEGORIES = {

    "security": [
        r"\blogin\b",
        r"\bsign[ -]?in\b",
        r"\bsecurity\b",
        r"\bpassword\b",
        r"\bverify\b",
        r"\bverification\b",
        r"\baccount\b",
        r"\bdevice\b",
        r"\bsuccessful\b",
        r"\bsuccessfully\b",
    ],

    "financial": [
        r"\bbank\b",
        r"\bpayment\b",
        r"\btransaction\b",
        r"\baccount number\b",
        r"\bsort code\b",
        r"\bcredited\b",
        r"\bdebited\b",
        r"\brefund\b",
        r"\bcard\b",
    ],

    "delivery": [
        r"\bparcel\b",
        r"\bpackage\b",
        r"\bdelivery\b",
        r"\bdelivered\b",
        r"\bshipment\b",
        r"\bcourier\b",
        r"\bups\b",
        r"\bfedex\b",
    ],

    "reward": [
        r"\breward\b",
        r"\bprize\b",
        r"\bbonus\b",
        r"\bwin\b",
        r"\bwinner\b",
        r"\boffer\b",
        r"\bfree\b",
    ],

    "family_social": [
        r"\bmum\b",
        r"\bmom\b",
        r"\bdad\b",
        r"\bmama\b",
        r"\bpapa\b",
        r"\bwhatsapp\b",
        r"\btelegram\b",
    ],
}


def matches_category(
    message: str,
    patterns: list[str],
) -> bool:

    return any(
        re.search(
            pattern,
            message,
            flags=re.IGNORECASE,
        )
        for pattern in patterns
    )


print("=" * 78)
print("SmishSentinel - Training Counterexample Mining")
print("=" * 78)

df = pd.read_csv(
    TRAIN_FILE
)

print(
    f"\nTraining samples: {len(df)}"
)


for category, patterns in CATEGORIES.items():

    print("\n" + "=" * 78)
    print(
        f"CATEGORY: {category.upper()}"
    )
    print("=" * 78)

    subset = df[
        df["message"]
        .astype(str)
        .apply(
            lambda text:
                matches_category(
                    text,
                    patterns,
                )
        )
    ].copy()

    legitimate = subset[
        subset["label"] == 0
    ]

    smishing = subset[
        subset["label"] == 1
    ]

    print(
        f"Legitimate matches: "
        f"{len(legitimate)}"
    )

    print(
        f"Smishing matches: "
        f"{len(smishing)}"
    )

    print(
        "\n--- LEGITIMATE EXAMPLES ---"
    )

    for _, row in (
        legitimate
        .head(15)
        .iterrows()
    ):

        print(
            f"[{row.get('record_id', '')}] "
            f"{row['message']}"
        )

    print(
        "\n--- SMISHING EXAMPLES ---"
    )

    for _, row in (
        smishing
        .head(15)
        .iterrows()
    ):

        print(
            f"[{row.get('record_id', '')}] "
            f"{row['message']}"
        )


print("\n" + "=" * 78)
print("Mining complete.")
print("=" * 78)