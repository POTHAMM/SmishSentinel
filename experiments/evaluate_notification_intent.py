from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from notification_intent_detector import analyze_notification_intent


INPUT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "notification_challenge_set.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "metrics"

OUTPUT_FILE = (
    OUTPUT_DIR
    / "notification_intent_results.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR
    / "notification_intent_summary.json"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


print("=" * 78)
print("SmishSentinel - Notification Intent Detector v1")
print("=" * 78)

df = pd.read_csv(INPUT_FILE)

print(f"\nTotal cases: {len(df)}")
print("\nRunning isolated notification-intent detector...\n")


results = []

for _, row in df.iterrows():

    analysis = analyze_notification_intent(
        row["message"]
    )

    predicted_intent = analysis["intent"]

    # Expected intent for this challenge:
    #
    # label 0 -> benign_notification
    # label 1 -> malicious_notification
    #
    # "suspicious_notification" and "ambiguous"
    # are counted as incorrect for this strict
    # binary challenge evaluation.

    if int(row["label"]) == 0:
        expected_intent = "benign_notification"
    else:
        expected_intent = "malicious_notification"

    correct = (
        predicted_intent == expected_intent
    )

    results.append(
        {
            "id": row["id"],
            "category": row["category"],
            "label": int(row["label"]),
            "message": row["message"],
            "notification_score": analysis[
                "notification_score"
            ],
            "malicious_intent_score": analysis[
                "malicious_intent_score"
            ],
            "intent": predicted_intent,
            "expected_intent": expected_intent,
            "correct": correct,
            "signals": "|".join(
                analysis["signals"]
            ),
            "evidence": "|".join(
                analysis["evidence"]
            ),
        }
    )

    status = (
        "PASS"
        if correct
        else "MISMATCH"
    )

    print(
        f"{row['id']:<6} "
        f"{status:<9} "
        f"Expected={expected_intent:<22} "
        f"Predicted={predicted_intent:<22} "
        f"Notification={analysis['notification_score']:.3f} "
        f"Malicious={analysis['malicious_intent_score']:.3f}"
    )


results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8",
)


# ----------------------------------------------------------------------
# Overall results
# ----------------------------------------------------------------------

total = len(results_df)

correct = int(
    results_df["correct"].sum()
)

errors = total - correct

accuracy = (
    correct / total
    if total
    else 0.0
)


# ----------------------------------------------------------------------
# Separate legitimate / smishing performance
# ----------------------------------------------------------------------

legit = results_df[
    results_df["label"] == 0
]

smishing = results_df[
    results_df["label"] == 1
]

legit_correct = int(
    legit["correct"].sum()
)

smishing_correct = int(
    smishing["correct"].sum()
)

legit_accuracy = (
    legit_correct / len(legit)
    if len(legit)
    else 0.0
)

smishing_accuracy = (
    smishing_correct / len(smishing)
    if len(smishing)
    else 0.0
)


# ----------------------------------------------------------------------
# Intent distribution
# ----------------------------------------------------------------------

intent_distribution = (
    results_df["intent"]
    .value_counts()
    .to_dict()
)


# ----------------------------------------------------------------------
# Category results
# ----------------------------------------------------------------------

category_results = []

for category, group in results_df.groupby(
    "category"
):

    category_results.append(
        {
            "category": category,
            "total": int(len(group)),
            "correct": int(
                group["correct"].sum()
            ),
            "accuracy": float(
                group["correct"].mean()
            ),
        }
    )


summary = {
    "experiment": (
        "Notification Intent Detector v1"
    ),
    "methodology": {
        "type": "isolated rule-based "
                "contextual experiment",
        "roberta_modified": False,
        "risk_engine_modified": False,
        "training_performed": False,
        "retraining_performed": False,
        "research_test_set_modified": False,
        "threshold_tuning": False,
    },
    "dataset": {
        "total": int(total),
        "legitimate": int(len(legit)),
        "smishing": int(len(smishing)),
    },
    "overall": {
        "accuracy": float(accuracy),
        "correct": int(correct),
        "errors": int(errors),
    },
    "legitimate": {
        "correct": int(legit_correct),
        "total": int(len(legit)),
        "accuracy": float(
            legit_accuracy
        ),
    },
    "smishing": {
        "correct": int(smishing_correct),
        "total": int(len(smishing)),
        "accuracy": float(
            smishing_accuracy
        ),
    },
    "intent_distribution": {
        key: int(value)
        for key, value
        in intent_distribution.items()
    },
    "category_results": category_results,
}


with SUMMARY_FILE.open(
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        summary,
        file,
        indent=2,
    )


print("\n" + "=" * 78)
print("SUMMARY")
print("=" * 78)

print(
    f"Overall accuracy : "
    f"{accuracy * 100:.2f}%"
)

print(
    f"Legitimate       : "
    f"{legit_correct}/{len(legit)} "
    f"({legit_accuracy * 100:.2f}%)"
)

print(
    f"Smishing         : "
    f"{smishing_correct}/{len(smishing)} "
    f"({smishing_accuracy * 100:.2f}%)"
)

print("\nIntent distribution:")

for intent, count in intent_distribution.items():
    print(
        f"  {intent:<25}: {count}"
    )

print("\nCategory results:")

for item in category_results:
    print(
        f"  {item['category']:<30} "
        f"{item['correct']}/{item['total']} "
        f"({item['accuracy'] * 100:.2f}%)"
    )

print("\nFILES SAVED")
print(OUTPUT_FILE)
print(SUMMARY_FILE)

print("\n" + "=" * 78)
print("Notification Intent evaluation complete.")
print("=" * 78)