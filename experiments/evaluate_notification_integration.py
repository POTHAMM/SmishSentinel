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
    / "notification_integration_results.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR
    / "notification_integration_summary.json"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ----------------------------------------------------------------------
# Experimental integration policy
# ----------------------------------------------------------------------
#
# This experiment DOES NOT modify the production risk engine.
#
# RoBERTa remains the primary detector.
#
# Notification Intent is treated as contextual evidence:
#
#   benign notification + no malicious intent
#       -> contextual benign evidence
#
#   malicious notification
#       -> contextual malicious evidence
#
# The purpose is to determine whether this evidence can resolve
# the targeted notification-domain failure.
# ----------------------------------------------------------------------


def integrated_decision(
    roberta_probability: float,
    notification_score: float,
    malicious_intent_score: float,
    intent: str,
) -> dict:

    # --------------------------------------------------------------
    # Strong malicious intent always takes precedence.
    # --------------------------------------------------------------

    if (
        intent == "malicious_notification"
        and malicious_intent_score >= 0.60
    ):
        return {
            "prediction": 1,
            "decision": "smishing",
            "reason": "strong_malicious_notification_context",
        }

    # --------------------------------------------------------------
    # Explicit benign notification with no meaningful malicious
    # intent can override a high-confidence text-only prediction
    # for this targeted deployment challenge.
    #
    # This is an EXPERIMENTAL policy, not production behavior.
    # --------------------------------------------------------------

    if (
        intent == "benign_notification"
        and notification_score >= 0.50
        and malicious_intent_score < 0.40
    ):
        return {
            "prediction": 0,
            "decision": "legitimate_notification",
            "reason": "strong_benign_notification_context",
        }

    # --------------------------------------------------------------
    # Otherwise preserve the frozen RoBERTa decision.
    # --------------------------------------------------------------

    prediction = (
        1
        if roberta_probability >= 0.50
        else 0
    )

    return {
        "prediction": prediction,
        "decision": (
            "smishing"
            if prediction == 1
            else "legitimate"
        ),
        "reason": "frozen_roberta_decision_preserved",
    }


print("=" * 78)
print("SmishSentinel - Notification Intent Integration Experiment")
print("=" * 78)

df = pd.read_csv(INPUT_FILE)

print(f"\nTotal cases: {len(df)}")

results = []


for _, row in df.iterrows():

    # --------------------------------------------------------------
    # Frozen RoBERTa probability
    #
    # We obtain this from the existing saved analyzer.
    # No retraining occurs.
    # --------------------------------------------------------------

    from app.analyzer import analyze_message

    analysis = analyze_message(
        str(row["message"])
    )

    roberta_probability = float(
        analysis["text_analysis"]["smishing_score"]
    )

    # --------------------------------------------------------------
    # Notification Intent v2
    # --------------------------------------------------------------

    context = analyze_notification_intent(
        str(row["message"])
    )

    notification_score = float(
        context["notification_score"]
    )

    malicious_intent_score = float(
        context["malicious_intent_score"]
    )

    intent = context["intent"]

    # --------------------------------------------------------------
    # Frozen RoBERTa baseline decision
    # --------------------------------------------------------------

    roberta_prediction = (
        1
        if roberta_probability >= 0.50
        else 0
    )

    # --------------------------------------------------------------
    # Experimental contextual integration
    # --------------------------------------------------------------

    integrated = integrated_decision(
        roberta_probability=roberta_probability,
        notification_score=notification_score,
        malicious_intent_score=malicious_intent_score,
        intent=intent,
    )

    integrated_prediction = integrated[
        "prediction"
    ]

    true_label = int(row["label"])

    roberta_correct = (
        roberta_prediction == true_label
    )

    integrated_correct = (
        integrated_prediction == true_label
    )

    changed = (
        roberta_prediction
        != integrated_prediction
    )

    results.append(
        {
            "id": row["id"],
            "category": row["category"],
            "label": true_label,
            "message": row["message"],

            "roberta_probability": (
                roberta_probability
            ),

            "roberta_prediction": (
                roberta_prediction
            ),

            "notification_score": (
                notification_score
            ),

            "malicious_intent_score": (
                malicious_intent_score
            ),

            "notification_intent": (
                intent
            ),

            "integrated_prediction": (
                integrated_prediction
            ),

            "integrated_decision": (
                integrated["decision"]
            ),

            "integration_reason": (
                integrated["reason"]
            ),

            "roberta_correct": (
                roberta_correct
            ),

            "integrated_correct": (
                integrated_correct
            ),

            "decision_changed": (
                changed
            ),

            "signals": "|".join(
                context["signals"]
            ),

            "evidence": "|".join(
                context["evidence"]
            ),
        }
    )


results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8",
)


# ----------------------------------------------------------------------
# Metrics helper
# ----------------------------------------------------------------------

def calculate_metrics(
    dataframe: pd.DataFrame,
    prediction_column: str,
) -> dict:

    y_true = dataframe["label"].tolist()
    y_pred = dataframe[
        prediction_column
    ].tolist()

    tp = sum(
        1
        for true, pred
        in zip(y_true, y_pred)
        if true == 1 and pred == 1
    )

    tn = sum(
        1
        for true, pred
        in zip(y_true, y_pred)
        if true == 0 and pred == 0
    )

    fp = sum(
        1
        for true, pred
        in zip(y_true, y_pred)
        if true == 0 and pred == 1
    )

    fn = sum(
        1
        for true, pred
        in zip(y_true, y_pred)
        if true == 1 and pred == 0
    )

    total = len(y_true)

    accuracy = (
        (tp + tn) / total
        if total
        else 0.0
    )

    precision = (
        tp / (tp + fp)
        if (tp + fp)
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn)
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if (precision + recall)
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp)
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": specificity,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "total_errors": fp + fn,
    }


# ----------------------------------------------------------------------
# Baseline vs integrated
# ----------------------------------------------------------------------

baseline = calculate_metrics(
    results_df,
    "roberta_prediction",
)

integrated = calculate_metrics(
    results_df,
    "integrated_prediction",
)


# ----------------------------------------------------------------------
# Decision changes
# ----------------------------------------------------------------------

changed = results_df[
    results_df["decision_changed"]
]

improved = changed[
    changed["integrated_correct"]
    & ~changed["roberta_correct"]
]

degraded = changed[
    ~changed["integrated_correct"]
    & changed["roberta_correct"]
]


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
            "roberta_correct": int(
                group["roberta_correct"].sum()
            ),
            "integrated_correct": int(
                group["integrated_correct"].sum()
            ),
            "roberta_accuracy": float(
                group["roberta_correct"].mean()
            ),
            "integrated_accuracy": float(
                group["integrated_correct"].mean()
            ),
        }
    )


summary = {
    "experiment": (
        "Notification Intent Integration Experiment"
    ),

    "methodology": {
        "roberta": "Frozen existing RoBERTa",
        "notification_detector": (
            "Notification Intent v2"
        ),
        "production_risk_engine_modified": False,
        "roberta_retrained": False,
        "dataset_modified": False,
        "research_test_set_modified": False,
        "threshold_tuning": False,
        "integration_policy": (
            "Benign notification context can "
            "override text-only prediction when "
            "malicious intent is absent; strong "
            "malicious notification context takes "
            "precedence."
        ),
    },

    "dataset": {
        "total": int(len(results_df)),
        "legitimate": int(
            (results_df["label"] == 0).sum()
        ),
        "smishing": int(
            (results_df["label"] == 1).sum()
        ),
    },

    "baseline_roberta": baseline,

    "integrated": integrated,

    "decision_changes": {
        "changed": int(len(changed)),
        "improved": int(len(improved)),
        "degraded": int(len(degraded)),
        "unchanged_correct": int(
            (
                ~results_df["decision_changed"]
                & results_df["roberta_correct"]
            ).sum()
        ),
        "unchanged_error": int(
            (
                ~results_df["decision_changed"]
                & ~results_df["roberta_correct"]
            ).sum()
        ),
    },

    "metric_delta": {
        "accuracy": (
            integrated["accuracy"]
            - baseline["accuracy"]
        ),
        "precision": (
            integrated["precision"]
            - baseline["precision"]
        ),
        "recall": (
            integrated["recall"]
            - baseline["recall"]
        ),
        "f1": (
            integrated["f1"]
            - baseline["f1"]
        ),
        "specificity": (
            integrated["specificity"]
            - baseline["specificity"]
        ),
        "total_errors": (
            integrated["total_errors"]
            - baseline["total_errors"]
        ),
    },

    "category_results": category_results,

    "changed_cases": (
        changed[
            [
                "id",
                "category",
                "label",
                "roberta_probability",
                "roberta_prediction",
                "notification_score",
                "malicious_intent_score",
                "notification_intent",
                "integrated_prediction",
                "integration_reason",
                "roberta_correct",
                "integrated_correct",
            ]
        ].to_dict("records")
    ),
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


# ----------------------------------------------------------------------
# Console output
# ----------------------------------------------------------------------

print("\n" + "=" * 78)
print("BASELINE: FROZEN ROBERTA")
print("=" * 78)

print(
    f"Accuracy    : {baseline['accuracy'] * 100:.2f}%"
)

print(
    f"Precision   : {baseline['precision'] * 100:.2f}%"
)

print(
    f"Recall      : {baseline['recall'] * 100:.2f}%"
)

print(
    f"F1          : {baseline['f1'] * 100:.2f}%"
)

print(
    f"Specificity : {baseline['specificity'] * 100:.2f}%"
)

print(
    f"FP          : {baseline['false_positives']}"
)

print(
    f"FN          : {baseline['false_negatives']}"
)


print("\n" + "=" * 78)
print("EXPERIMENTAL INTEGRATION")
print("=" * 78)

print(
    f"Accuracy    : {integrated['accuracy'] * 100:.2f}%"
)

print(
    f"Precision   : {integrated['precision'] * 100:.2f}%"
)

print(
    f"Recall      : {integrated['recall'] * 100:.2f}%"
)

print(
    f"F1          : {integrated['f1'] * 100:.2f}%"
)

print(
    f"Specificity : {integrated['specificity'] * 100:.2f}%"
)

print(
    f"FP          : {integrated['false_positives']}"
)

print(
    f"FN          : {integrated['false_negatives']}"
)


print("\n" + "=" * 78)
print("DECISION CHANGES")
print("=" * 78)

print(
    f"Changed   : {len(changed)}"
)

print(
    f"Improved  : {len(improved)}"
)

print(
    f"Degraded  : {len(degraded)}"
)


print("\n" + "=" * 78)
print("CHANGED CASES")
print("=" * 78)

if len(changed) == 0:

    print("No decisions changed.")

else:

    print(
        changed[
            [
                "id",
                "label",
                "roberta_probability",
                "notification_score",
                "malicious_intent_score",
                "notification_intent",
                "roberta_prediction",
                "integrated_prediction",
                "roberta_correct",
                "integrated_correct",
                "integration_reason",
            ]
        ].to_string(index=False)
    )


print("\n" + "=" * 78)
print("CATEGORY RESULTS")
print("=" * 78)

for item in category_results:

    print(
        f"{item['category']:<30} "
        f"RoBERTa="
        f"{item['roberta_correct']}/"
        f"{item['total']} "
        f"Integrated="
        f"{item['integrated_correct']}/"
        f"{item['total']}"
    )


print("\n" + "=" * 78)
print("FILES SAVED")
print("=" * 78)

print(OUTPUT_FILE)
print(SUMMARY_FILE)

print("\nIntegration experiment complete.")
print("=" * 78)