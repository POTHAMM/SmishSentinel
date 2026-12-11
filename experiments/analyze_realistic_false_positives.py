from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analyzer import analyze_message


FALSE_POSITIVES = [
    {
        "id": "LEGIT01",
        "category": "legitimate_security_notification",
        "message": (
            "Your login was successful from a new device. "
            "If this wasn't you, contact support."
        ),
    },
    {
        "id": "LEGIT02",
        "category": "legitimate_delivery_notification",
        "message": (
            "Your package will arrive tomorrow between 2 PM and 5 PM."
        ),
    },
    {
        "id": "LEGIT03",
        "category": "legitimate_transaction",
        "message": (
            "Your payment of Rs. 500 was successfully processed."
        ),
    },
    {
        "id": "LEGIT04",
        "category": "legitimate_account_notification",
        "message": (
            "Your password was changed successfully. "
            "Contact support if you did not make this change."
        ),
    },
]


print("=" * 78)
print("SmishSentinel - Realistic False Positive Root-Cause Analysis")
print("=" * 78)

for case in FALSE_POSITIVES:
    print("\n" + "-" * 78)
    print(f"{case['id']} | {case['category']}")
    print("-" * 78)

    print(f"Message:\n{case['message']}")

    result = analyze_message(case["message"])

    text = result["text_analysis"]
    social = result["social_engineering_analysis"]
    url = result["url_analysis"]
    preprocessing = result["preprocessing"]
    fusion = result["risk_assessment"]
    report = result["threat_report"]

    print("\nTEXT CLASSIFIER")
    print(f"  Model                 : {text['model']}")
    print(f"  Smishing probability  : {text['smishing_score']:.6f}")
    print(f"  Legitimate probability: {text['legitimate_score']:.6f}")
    print(f"  Prediction            : {text['predicted_label']}")
    print(f"  Confidence            : {text['confidence']:.6f}")

    print("\nSOCIAL ENGINEERING")
    print(f"  Risk score            : {social['risk_score']:.6f}")
    print(f"  Risk level            : {social['risk_level']}")
    print(f"  Signals               : {social['signals']}")

    print("\nURL INTELLIGENCE")
    print(f"  URL count             : {url['url_count']}")
    print(f"  Risk score            : {url['risk_score']:.6f}")
    print(f"  Risk level            : {url['risk_level']}")

    if url.get("urls"):
        for detected_url in url["urls"]:
            print(f"  URL                   : {detected_url}")

    print("\nOBFUSCATION")
    print(
        f"  Detected              : "
        f"{preprocessing['obfuscation_detected']}"
    )
    print(f"  Zero-width chars      : {preprocessing['zero_width_characters']}")
    print(f"  Leetspeak             : {preprocessing['leetspeak']}")
    print(f"  Defanged URL          : {preprocessing['defanged_url']}")

    print("\nRISK FUSION")
    print(f"  Final risk score      : {fusion['risk_score']:.6f}")
    print(f"  Final risk level      : {fusion['risk_level']}")
    print(f"  Confidence            : {fusion['confidence']}")

    print("  Components:")
    for name, value in fusion["components"].items():
        print(f"    {name:<25}: {value:.6f}")

    print("  Weights:")
    for name, value in fusion["weights"].items():
        print(f"    {name:<25}: {value:.6f}")

    print(f"  Evidence              : {fusion['evidence']}")

    print("\nTHREAT REPORT")
    print(f"  Verdict               : {report['verdict']}")
    print(f"  Risk score            : {report['risk_score']:.6f}")
    print(f"  Confidence            : {report['confidence']}")

    print("  Reasons:")
    for reason in report["reasons"]:
        print(f"    - {reason}")

print("\n" + "=" * 78)
print("Analysis complete.")
print("=" * 78)