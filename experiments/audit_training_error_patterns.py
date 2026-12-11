from __future__ import annotations

import json
import re
from pathlib import Path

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

OUTPUT_CSV = (
    OUTPUT_DIR
    / "training_error_pattern_audit.csv"
)

OUTPUT_JSON = (
    OUTPUT_DIR
    / "training_error_pattern_audit_summary.json"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ---------------------------------------------------------------------
# Categories derived from the validation-error analysis.
# These are diagnostic categories, NOT labels added to the dataset.
# ---------------------------------------------------------------------

PATTERNS = {

    "security_notification": [
        r"\blogin\b",
        r"\bsign[ -]?in\b",
        r"\bsecurity\b",
        r"\bpassword\b",
        r"\baccount\b",
        r"\bdevice\b",
        r"\bsuccessful\b",
        r"\bsuccessfully\b",
        r"\bverify\b",
        r"\bverification\b",
        r"\bcontact support\b",
        r"\bprotect yourself\b",
    ],

    "financial": [
        r"\bbank\b",
        r"\baccount number\b",
        r"\bsort code\b",
        r"\bpayment\b",
        r"\btransaction\b",
        r"\bcredited\b",
        r"\bdebited\b",
        r"\bcash\b",
        r"\bmoney\b",
        r"\brefund\b",
        r"\bcard\b",
        r"\bpin\b",
        r"\botp\b",
    ],

    "delivery": [
        r"\bparcel\b",
        r"\bpackage\b",
        r"\bdelivery\b",
        r"\bdelivered\b",
        r"\bshipment\b",
        r"\bcourier\b",
        r"\bpost\b",
        r"\bups\b",
        r"\bfedex\b",
        r"\broyal mail\b",
    ],

    "short_conversational": [
        r"\bhi\b",
        r"\bhello\b",
        r"\bhey\b",
        r"\bhow are you\b",
        r"\bwhat's up\b",
        r"\bwhats up\b",
        r"\bare you\b",
        r"\btalk\b",
        r"\bbusy\b",
        r"\bcall\b",
        r"\bplease\b",
        r"\bthanks\b",
    ],

    "family_social_engineering": [
        r"\bmum\b",
        r"\bmom\b",
        r"\bdad\b",
        r"\bmama\b",
        r"\bpapa\b",
        r"\bmother\b",
        r"\bfather\b",
        r"\bson\b",
        r"\bdaughter\b",
        r"\bbrother\b",
        r"\bsister\b",
        r"\bwhatsapp\b",
        r"\btelegram\b",
    ],

    "reward_promotional": [
        r"\breward\b",
        r"\bwin\b",
        r"\bwinner\b",
        r"\bwon\b",
        r"\bprize\b",
        r"\bbonus\b",
        r"\bfree\b",
        r"\boffer\b",
        r"\bairdrop\b",
        r"\blucky\b",
        r"\bcasino\b",
        r"\bslots\b",
    ],

    "obfuscation": [
        r"\bhxxp\b",
        r"\[\.\]",
        r"\b[0-9]?[a-z]*[0-9]+[a-z]*\b",
        r"[*@#$%]{2,}",
        r"[A-Za-z0-9]{1,3}[*@#$%][A-Za-z0-9]",
    ],

    "urgency": [
        r"\basap\b",
        r"\bimmediately\b",
        r"\burgent\b",
        r"\burgently\b",
        r"\bact now\b",
        r"\bhurry\b",
        r"\bright now\b",
        r"\btoday\b",
    ],
}


def count_matches(text: str, patterns: list[str]) -> int:

    count = 0

    for pattern in patterns:

        if re.search(
            pattern,
            text,
            flags=re.IGNORECASE,
        ):
            count += 1

    return count


print("=" * 78)
print("SmishSentinel - Training Error Pattern Audit")
print("=" * 78)

print(
    f"\nLoading training data:\n"
    f"{TRAIN_FILE}"
)

df = pd.read_csv(
    TRAIN_FILE
)

print(
    f"Training samples: {len(df)}"
)

print(
    f"Legitimate: "
    f"{(df['label'] == 0).sum()}"
)

print(
    f"Smishing: "
    f"{(df['label'] == 1).sum()}"
)


# ---------------------------------------------------------------------
# Calculate category coverage.
# ---------------------------------------------------------------------

rows = []

for category, patterns in PATTERNS.items():

    print(
        f"\nAnalyzing: {category}"
    )

    for label, label_name in [
        (0, "legitimate"),
        (1, "smishing"),
    ]:

        subset = df[
            df["label"] == label
        ]

        matches = subset[
            "message"
        ].astype(str).apply(
            lambda text:
                count_matches(
                    text,
                    patterns,
                )
                > 0
        )

        matching_count = int(
            matches.sum()
        )

        total_count = int(
            len(subset)
        )

        percentage = (
            matching_count
            / total_count
            * 100
            if total_count
            else 0
        )

        rows.append(
            {
                "category": category,

                "label":
                    label_name,

                "matching_messages":
                    matching_count,

                "total_messages":
                    total_count,

                "coverage_percent":
                    percentage,
            }
        )

        print(
            f"  {label_name:<12}: "
            f"{matching_count:>5}/"
            f"{total_count:<5} "
            f"({percentage:.2f}%)"
        )


results = pd.DataFrame(
    rows
)

results.to_csv(
    OUTPUT_CSV,
    index=False,
    encoding="utf-8",
)


# ---------------------------------------------------------------------
# Calculate coverage imbalance.
# ---------------------------------------------------------------------

summary = {
    "training_samples":
        int(len(df)),

    "legitimate_samples":
        int(
            (df["label"] == 0)
            .sum()
        ),

    "smishing_samples":
        int(
            (df["label"] == 1)
            .sum()
        ),

    "categories": {},
}


for category in PATTERNS:

    category_df = results[
        results["category"]
        == category
    ]

    legitimate_row = category_df[
        category_df["label"]
        == "legitimate"
    ].iloc[0]

    smishing_row = category_df[
        category_df["label"]
        == "smishing"
    ].iloc[0]

    legit_coverage = float(
        legitimate_row[
            "coverage_percent"
        ]
    )

    smish_coverage = float(
        smishing_row[
            "coverage_percent"
        ]
    )

    summary[
        "categories"
    ][category] = {

        "legitimate_matches":
            int(
                legitimate_row[
                    "matching_messages"
                ]
            ),

        "smishing_matches":
            int(
                smishing_row[
                    "matching_messages"
                ]
            ),

        "legitimate_coverage_percent":
            legit_coverage,

        "smishing_coverage_percent":
            smish_coverage,

        "coverage_gap_percentage_points":
            smish_coverage
            - legit_coverage,
    }


with OUTPUT_JSON.open(
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        summary,
        file,
        indent=2,
    )


# ---------------------------------------------------------------------
# Highlight the strongest imbalances.
# ---------------------------------------------------------------------

ranking = []

for category, values in (
    summary["categories"].items()
):

    ranking.append(
        (
            category,
            values[
                "coverage_gap_percentage_points"
            ],
        )
    )

ranking.sort(
    key=lambda item:
        item[1],
    reverse=True,
)


print("\n" + "=" * 78)
print("COVERAGE IMBALANCE")
print("=" * 78)

for category, gap in ranking:

    print(
        f"{category:<28} "
        f"smishing-vs-legitimate gap: "
        f"{gap:+.2f} percentage points"
    )


print("\n" + "=" * 78)
print("FILES SAVED")
print("=" * 78)

print(OUTPUT_CSV)
print(OUTPUT_JSON)

print("\nAudit complete.")
print("=" * 78)