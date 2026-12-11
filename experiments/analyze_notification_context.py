from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analyzer import analyze_message


INPUT_FILE = (
    PROJECT_ROOT
    / "datasets"
    / "processed"
    / "notification_challenge_set.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "metrics"

OUTPUT_FILE = OUTPUT_DIR / "notification_context_analysis.csv"
SUMMARY_FILE = OUTPUT_DIR / "notification_context_analysis.json"


def contains_any(text: str, patterns: list[str]) -> bool:
    text = text.lower()
    return any(re.search(pattern, text) for pattern in patterns)


PATTERNS = {
    "urgency": [
        r"\burgent\b",
        r"\burgently\b",
        r"\basap\b",
        r"\bimmediately\b",
        r"\bnow\b",
        r"\bfinal\b",
        r"\btoday\b",
    ],

    "verification_request": [
        r"\bverify\b",
        r"\bverification\b",
        r"\bconfirm\b",
        r"\bconfirmation\b",
        r"\bvalidate\b",
        r"\bauthenticate\b",
    ],

    "action_request": [
        r"\bclick\b",
        r"\bvisit\b",
        r"\bopen\b",
        r"\bupdate\b",
        r"\bcomplete\b",
        r"\bpay\b",
        r"\bsend\b",
        r"\bprovide\b",
    ],

    "threat_or_consequence": [
        r"\bsuspend\b",
        r"\bsuspension\b",
        r"\bblocked\b",
        r"\bblock\b",
        r"\brestricted\b",
        r"\brestriction\b",
        r"\bexpire\b",
        r"\bexpired\b",
        r"\bavoid\b",
        r"\breturn\b",
    ],

    "security_context": [
        r"\blogin\b",
        r"\blogged in\b",
        r"\bdevice\b",
        r"\bsecurity\b",
        r"\bpassword\b",
        r"\baccount\b",
        r"\bsign in\b",
    ],

    "financial_context": [
        r"\bpayment\b",
        r"\bpaid\b",
        r"\btransaction\b",
        r"\bbank\b",
        r"\baccount\b",
        r"\brs\.\b",
        r"\binr\b",
        r"\brefund\b",
        r"\bdebit\b",
        r"\btransfer\b",
    ],

    "delivery_context": [
        r"\bpackage\b",
        r"\bparcel\b",
        r"\bdelivery\b",
        r"\bdelivered\b",
        r"\bshipment\b",
        r"\barrive\b",
        r"\baddress\b",
    ],

    "support_reference": [
        r"\bsupport\b",
        r"\bcontact\b",
        r"\bhelp\b",
        r"\bservice\b",
    ],

    "notification_language": [
        r"\bsuccessfully\b",
        r"\bcompleted\b",
        r"\breceived\b",
        r"\bprocessed\b",
        r"\bscheduled\b",
        r"\bexpected\b",
        r"\barrive\b",
        r"\bdelivered\b",
        r"\bupdated\b",
        r"\bwas changed\b",
        r"\bwas updated\b",
        r"\bno action is required\b",
        r"\bif this was you\b",
    ],

    "url_presence": [
        r"https?://",
        r"\bwww\.",
        r"<url>",
    ],
}


print("=" * 78)
print("SmishSentinel - Notification Context Feature Audit")
print("=" * 78)

df = pd.read_csv(INPUT_FILE)

print(f"\nInput: {INPUT_FILE}")
print(f"Total messages: {len(df)}")

rows = []

for _, row in df.iterrows():

    message = str(row["message"])

    result = analyze_message(message)

    text_result = result["text_analysis"]
    social_result = result["social_engineering_analysis"]
    url_result = result["url_analysis"]
    preprocessing = result["preprocessing"]

    features = {
        "id": row["id"],
        "category": row["category"],
        "label": int(row["label"]),
        "message": message,

        "roberta_probability": float(
            text_result["smishing_score"]
        ),

        "social_engineering_score": float(
            social_result["risk_score"]
        ),

        "url_risk_score": float(
            url_result["risk_score"]
        ),

        "obfuscation_detected": bool(
            preprocessing["obfuscation_detected"]
        ),
    }

    for feature_name, patterns in PATTERNS.items():

        features[feature_name] = contains_any(
            message,
            patterns,
        )

    # A broader contextual malicious-intent indicator.
    features["malicious_intent_signal"] = (
        features["verification_request"]
        or features["action_request"]
        or features["threat_or_consequence"]
        or features["url_presence"]
    )

    # Notification-style signal.
    features["notification_signal"] = (
        features["notification_language"]
        and not features["malicious_intent_signal"]
    )

    rows.append(features)


result_df = pd.DataFrame(rows)

result_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8",
)


FEATURES = [
    "urgency",
    "verification_request",
    "action_request",
    "threat_or_consequence",
    "security_context",
    "financial_context",
    "delivery_context",
    "support_reference",
    "notification_language",
    "url_presence",
    "malicious_intent_signal",
    "notification_signal",
]


print("\n" + "=" * 78)
print("FEATURE COVERAGE")
print("=" * 78)

for feature in FEATURES:

    legit = int(
        result_df.loc[
            result_df["label"] == 0,
            feature,
        ].sum()
    )

    smishing = int(
        result_df.loc[
            result_df["label"] == 1,
            feature,
        ].sum()
    )

    print(
        f"{feature:<30} "
        f"Legitimate={legit:>2} "
        f"Smishing={smishing:>2}"
    )


print("\n" + "=" * 78)
print("GROUP COMPARISON")
print("=" * 78)


for label, name in [(0, "LEGITIMATE"), (1, "SMISHING")]:

    subset = result_df[result_df["label"] == label]

    print(f"\n{name}")
    print("-" * 50)

    print(
        f"Mean RoBERTa probability : "
        f"{subset['roberta_probability'].mean():.6f}"
    )

    print(
        f"Mean social-engineering  : "
        f"{subset['social_engineering_score'].mean():.6f}"
    )

    print(
        f"Mean URL risk            : "
        f"{subset['url_risk_score'].mean():.6f}"
    )

    for feature in FEATURES:

        count = int(subset[feature].sum())

        print(
            f"{feature:<30}: "
            f"{count}/{len(subset)}"
        )


print("\n" + "=" * 78)
print("MESSAGE-LEVEL ANALYSIS")
print("=" * 78)

display_columns = [
    "id",
    "label",
    "category",
    "roberta_probability",
    "urgency",
    "verification_request",
    "action_request",
    "threat_or_consequence",
    "notification_language",
    "malicious_intent_signal",
    "notification_signal",
]

print(
    result_df[display_columns].to_string(
        index=False
    )
)


summary = {
    "experiment": "Notification Context Feature Audit v1",
    "methodology": {
        "model": "Frozen RoBERTa",
        "training_performed": False,
        "retraining_performed": False,
        "threshold_tuning": False,
        "dataset_modification": False,
    },
    "dataset": {
        "total": int(len(result_df)),
        "legitimate": int(
            (result_df["label"] == 0).sum()
        ),
        "smishing": int(
            (result_df["label"] == 1).sum()
        ),
    },
    "feature_coverage": {},
    "group_statistics": {},
}


for feature in FEATURES:

    summary["feature_coverage"][feature] = {
        "legitimate": int(
            result_df.loc[
                result_df["label"] == 0,
                feature,
            ].sum()
        ),
        "smishing": int(
            result_df.loc[
                result_df["label"] == 1,
                feature,
            ].sum()
        ),
    }


for label, name in [(0, "legitimate"), (1, "smishing")]:

    subset = result_df[
        result_df["label"] == label
    ]

    summary["group_statistics"][name] = {
        "mean_roberta_probability": float(
            subset["roberta_probability"].mean()
        ),
        "mean_social_engineering_score": float(
            subset["social_engineering_score"].mean()
        ),
        "mean_url_risk_score": float(
            subset["url_risk_score"].mean()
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


print("\n" + "=" * 78)
print("FILES SAVED")
print("=" * 78)

print(OUTPUT_FILE)
print(SUMMARY_FILE)

print("\nAudit complete.")
print("=" * 78)