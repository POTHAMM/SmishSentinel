from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analyzer import analyze_message
from notification_intent_detector import analyze_notification_intent


INPUT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "final_validation.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "metrics"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "notification_integration_validation_results.csv"
)

SUMMARY_FILE = (
    OUTPUT_DIR
    / "notification_integration_validation_summary.json"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


def calculate_metrics(
    y_true,
    y_pred,
) -> dict:

    tp = sum(
        true == 1 and pred == 1
        for true, pred in zip(y_true, y_pred)
    )

    tn = sum(
        true == 0 and pred == 0
        for true, pred in zip(y_true, y_pred)
    )

    fp = sum(
        true == 0 and pred == 1
        for true, pred in zip(y_true, y_pred)
    )

    fn = sum(
        true == 1 and pred == 0
        for true, pred in zip(y_true, y_pred)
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
        if precision + recall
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


def integrated_decision(
    roberta_probability: float,
    notification_score: float,
    malicious_intent_score: float,
    intent: str,
) -> dict:

    # Strong malicious notification context.
    if (
        intent == "malicious_notification"
        and malicious_intent_score >= 0.60
    ):
        return {
            "prediction": 1,
            "reason": "strong_malicious_notification_context",
        }

    # Strong benign notification context.
    if (
        intent == "benign_notification"
        and notification_score >= 0.50
        and malicious_intent_score < 0.40
    ):
        return {
            "prediction": 0,
            "reason": "strong_benign_notification_context",
        }

    # Otherwise preserve frozen RoBERTa.
    prediction = (
        1
        if roberta_probability >= 0.50
        else 0
    )

    return {
        "prediction": prediction,
        "reason": "frozen_roberta_decision_preserved",
    }


print("=" * 78)
print("SmishSentinel - Validation Notification Integration Experiment")
print("=" * 78)

df = pd.read_csv(INPUT_FILE)

print(f"\nValidation samples: {len(df)}")

results = []

for index, row in df.iterrows():

    if index % 250 == 0:
        print(
            f"Processing {index}/{len(df)}..."
        )

    message = str(row["message"])
    true_label = int(row["label"])

    # --------------------------------------------------------------
    # Frozen RoBERTa
    # --------------------------------------------------------------

    analysis = analyze_message(message)

    roberta_probability = float(
        analysis["text_analysis"]["smishing_score"]
    )

    roberta_prediction = (
        1
        if roberta_probability >= 0.50
        else 0
    )

    # --------------------------------------------------------------
    # Notification Intent v2
    # --------------------------------------------------------------

    context = analyze_notification_intent(
        message
    )

    notification_score = float(
        context["notification_score"]
    )

    malicious_intent_score = float(
        context["malicious_intent_score"]
    )

    intent = context["intent"]

    # --------------------------------------------------------------
    # Experimental integration
    # --------------------------------------------------------------

    integrated = integrated_decision(
        roberta_probability,
        notification_score,
        malicious_intent_score,
        intent,
    )

    integrated_prediction = (
        integrated["prediction"]
    )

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
            "record_index": index,
            "record_id": row.get(
                "record_id",
                index,
            ),
            "label": true_label,
            "message": message,

            "roberta_probability":
                roberta_probability,

            "roberta_prediction":
                roberta_prediction,

            "notification_score":
                notification_score,

            "malicious_intent_score":
                malicious_intent_score,

            "notification_intent":
                intent,

            "integrated_prediction":
                integrated_prediction,

            "integration_reason":
                integrated["reason"],

            "roberta_correct":
                roberta_correct,

            "integrated_correct":
                integrated_correct,

            "decision_changed":
                changed,

            "signals":
                "|".join(
                    context.get(
                        "signals",
                        [],
                    )
                ),

            "evidence":
                "|".join(
                    context.get(
                        "evidence",
                        [],
                    )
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
# Metrics
# ----------------------------------------------------------------------

y_true = results_df["label"].tolist()

baseline_metrics = calculate_metrics(
    y_true,
    results_df[
        "roberta_prediction"
    ].tolist(),
)

integrated_metrics = calculate_metrics(
    y_true,
    results_df[
        "integrated_prediction"
    ].tolist(),
)


# ----------------------------------------------------------------------
# Decision changes
# ----------------------------------------------------------------------

changed_df = results_df[
    results_df["decision_changed"]
]

improved_df = changed_df[
    changed_df["integrated_correct"]
    & ~changed_df["roberta_correct"]
]

degraded_df = changed_df[
    ~changed_df["integrated_correct"]
    & changed_df["roberta_correct"]
]


# ----------------------------------------------------------------------
# Context coverage
# ----------------------------------------------------------------------

notification_cases = results_df[
    results_df["notification_score"] >= 0.50
]

malicious_context_cases = results_df[
    results_df["malicious_intent_score"] >= 0.40
]

any_context_cases = results_df[
    (results_df["notification_score"] >= 0.50)
    |
    (results_df["malicious_intent_score"] >= 0.40)
]


# ----------------------------------------------------------------------
# Error analysis
# ----------------------------------------------------------------------

baseline_errors = results_df[
    ~results_df["roberta_correct"]
]

integrated_errors = results_df[
    ~results_df["integrated_correct"]
]


# ----------------------------------------------------------------------
# Intent distribution
# ----------------------------------------------------------------------

intent_distribution = (
    results_df[
        "notification_intent"
    ]
    .value_counts()
    .to_dict()
)


# ----------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------

summary = {
    "experiment":
        "Notification Intent Integration - Validation",

    "methodology": {
        "base_model":
            "Frozen SmishSentinel RoBERTa",

        "context_model":
            "Notification Intent v2",

        "production_risk_engine_modified":
            False,

        "roberta_retrained":
            False,

        "validation_dataset_modified":
            False,

        "final_test_set_used_for_tuning":
            False,

        "threshold_tuning":
            False,

        "integration_policy":
            "Benign notification context can "
            "override a text-only smishing decision "
            "when malicious intent is absent; "
            "strong malicious notification context "
            "preserves smishing classification.",
    },

    "dataset": {
        "samples":
            int(len(results_df)),

        "legitimate":
            int(
                (results_df["label"] == 0).sum()
            ),

        "smishing":
            int(
                (results_df["label"] == 1).sum()
            ),
    },

    "baseline_roberta":
        baseline_metrics,

    "integrated":
        integrated_metrics,

    "metric_delta": {
        "accuracy":
            integrated_metrics["accuracy"]
            - baseline_metrics["accuracy"],

        "precision":
            integrated_metrics["precision"]
            - baseline_metrics["precision"],

        "recall":
            integrated_metrics["recall"]
            - baseline_metrics["recall"],

        "f1":
            integrated_metrics["f1"]
            - baseline_metrics["f1"],

        "specificity":
            integrated_metrics["specificity"]
            - baseline_metrics["specificity"],

        "total_errors":
            integrated_metrics["total_errors"]
            - baseline_metrics["total_errors"],
    },

    "decision_changes": {
        "changed":
            int(len(changed_df)),

        "improved":
            int(len(improved_df)),

        "degraded":
            int(len(degraded_df)),

        "unchanged_correct":
            int(
                (
                    ~results_df["decision_changed"]
                    & results_df["roberta_correct"]
                ).sum()
            ),

        "unchanged_error":
            int(
                (
                    ~results_df["decision_changed"]
                    & ~results_df["roberta_correct"]
                ).sum()
            ),
    },

    "context_coverage": {
        "notification_score_ge_0.50":
            int(len(notification_cases)),

        "malicious_intent_score_ge_0.40":
            int(len(malicious_context_cases)),

        "any_context":
            int(len(any_context_cases)),
    },

    "errors": {
        "baseline_roberta":
            int(len(baseline_errors)),

        "integrated":
            int(len(integrated_errors)),
    },

    "notification_intent_distribution":
        intent_distribution,

    "changed_cases":
        changed_df[
            [
                "record_index",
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
                "message",
            ]
        ].to_dict("records"),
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
    f"Accuracy    : "
    f"{baseline_metrics['accuracy'] * 100:.4f}%"
)

print(
    f"Precision   : "
    f"{baseline_metrics['precision'] * 100:.4f}%"
)

print(
    f"Recall      : "
    f"{baseline_metrics['recall'] * 100:.4f}%"
)

print(
    f"F1          : "
    f"{baseline_metrics['f1'] * 100:.4f}%"
)

print(
    f"Specificity : "
    f"{baseline_metrics['specificity'] * 100:.4f}%"
)

print(
    f"FP          : "
    f"{baseline_metrics['false_positives']}"
)

print(
    f"FN          : "
    f"{baseline_metrics['false_negatives']}"
)


print("\n" + "=" * 78)
print("EXPERIMENTAL INTEGRATION")
print("=" * 78)

print(
    f"Accuracy    : "
    f"{integrated_metrics['accuracy'] * 100:.4f}%"
)

print(
    f"Precision   : "
    f"{integrated_metrics['precision'] * 100:.4f}%"
)

print(
    f"Recall      : "
    f"{integrated_metrics['recall'] * 100:.4f}%"
)

print(
    f"F1          : "
    f"{integrated_metrics['f1'] * 100:.4f}%"
)

print(
    f"Specificity : "
    f"{integrated_metrics['specificity'] * 100:.4f}%"
)

print(
    f"FP          : "
    f"{integrated_metrics['false_positives']}"
)

print(
    f"FN          : "
    f"{integrated_metrics['false_negatives']}"
)


print("\n" + "=" * 78)
print("DECISION CHANGES")
print("=" * 78)

print(
    f"Changed   : {len(changed_df)}"
)

print(
    f"Improved  : {len(improved_df)}"
)

print(
    f"Degraded  : {len(degraded_df)}"
)


print("\n" + "=" * 78)
print("CONTEXT COVERAGE")
print("=" * 78)

print(
    f"Notification score >= 0.50 : "
    f"{len(notification_cases)}"
)

print(
    f"Malicious intent >= 0.40   : "
    f"{len(malicious_context_cases)}"
)

print(
    f"Any contextual signal      : "
    f"{len(any_context_cases)}"
)


print("\n" + "=" * 78)
print("NOTIFICATION INTENT DISTRIBUTION")
print("=" * 78)

for intent_name, count in (
    intent_distribution.items()
):

    print(
        f"{intent_name:<30} {count}"
    )


print("\n" + "=" * 78)
print("CHANGED CASES")
print("=" * 78)

if changed_df.empty:

    print("No validation decisions changed.")

else:

    print(
        changed_df[
            [
                "record_index",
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
print("FILES SAVED")
print("=" * 78)

print(OUTPUT_FILE)
print(SUMMARY_FILE)

print("\nValidation integration experiment complete.")
print("=" * 78)