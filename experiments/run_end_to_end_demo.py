"""
SmishSentinel - End-to-End Demonstration

Runs representative messages through the complete pipeline:

Message
    ↓
Security-Aware Normalization
    ↓
RoBERTa Text Detection
    ↓
Social Engineering Detection
    ↓
URL Intelligence
    ↓
Risk Fusion
    ↓
Final Threat Assessment
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


# -------------------------------------------------------------------
# Project root
# -------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# -------------------------------------------------------------------
# SmishSentinel analyzer
# -------------------------------------------------------------------

from app.analyzer import analyze_message


# -------------------------------------------------------------------
# Test cases
# -------------------------------------------------------------------

test_cases = [
    {
        "id": "DEMO01",
        "name": "Safe",
        "message": "Hey, are you free for dinner tonight?",
    },
    {
        "id": "DEMO02",
        "name": "Suspicious",
        "message": (
            "Please call me when you get a chance. "
            "We need to discuss something."
        ),
    },
    {
        "id": "DEMO03",
        "name": "Smishing",
        "message": (
            "URGENT! Your bank account has been locked. "
            "Verify your account immediately."
        ),
    },
    {
        "id": "DEMO04",
        "name": "Zero-link Social Engineering",
        "message": (
            "Hi Dad, I damaged my phone. "
            "This is my new number. "
            "Please WhatsApp me ASAP."
        ),
    },
    {
        "id": "DEMO05",
        "name": "Obfuscated Smishing",
        "message": (
            "URGENT! Your acc0unt is locked. "
            "Ver1fy your l0gin immediately."
        ),
    },
    {
        "id": "DEMO06",
        "name": "Delivery Social Engineering",
        "message": (
            "I'm trying to deliver your parcel. "
            "Please send me your delivery details ASAP."
        ),
    },
    {
        "id": "DEMO07",
        "name": "Smishing with URL",
        "message": (
            "URGENT! Your bank account is locked. "
            "Verify immediately at "
            "https://secure-account.xyz/verify/login"
        ),
    },
    {
        "id": "DEMO08",
        "name": "Defanged URL Smishing",
        "message": (
            "URGENT! Verify your account now: "
            "hxxps://secure-bank[.]com/login"
        ),
    },
    {
        "id": "DEMO09",
        "name": "Benign URL",
        "message": (
            "Check out the event details here: "
            "https://www.google.com"
        ),
    },
]


# -------------------------------------------------------------------
# Output helpers
# -------------------------------------------------------------------

def print_result(case: dict, result: dict) -> None:
    """Print a human-readable analysis result."""

    risk = result["risk_assessment"]
    text = result["text_analysis"]
    social = result["social_engineering_analysis"]
    preprocessing = result["preprocessing"]
    url = result["url_analysis"]

    print()
    print(f"[{case['id']}] {case['name']}")
    print("-" * 80)

    print(f"Message: {case['message']}")

    print(
        f"Predicted Risk: "
        f"{risk['risk_level'].upper()}"
    )

    print(
        f"Risk Score: "
        f"{risk['risk_score']:.3f}"
    )

    print(
        f"Confidence: "
        f"{risk['confidence']}"
    )

    print(
        f"RoBERTa: "
        f"{text['predicted_label']} "
        f"(smishing={text['smishing_score']:.3f})"
    )

    print(
        f"Social Engineering: "
        f"{social['risk_level']} "
        f"(score={social['risk_score']:.3f})"
    )

    print(
        f"URL Intelligence: "
        f"{url['risk_level']} "
        f"(score={url['risk_score']:.3f})"
    )

    print(
        f"URLs Detected: "
        f"{url['url_count']}"
    )

    if url["signals"]:
        print(
            f"URL Signals: "
            f"{url['signals']}"
        )
    else:
        print("URL Signals: []")

    print(
        f"Social Engineering Signals: "
        f"{social['signals']}"
    )

    print(
        f"Obfuscation: "
        f"{preprocessing['obfuscation_detected']}"
    )

    print(
        f"Reconstructed URLs: "
        f"{preprocessing['reconstructed_urls']}"
    )

    print(
        f"Evidence: "
        f"{risk['evidence']}"
    )


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------

def main() -> None:

    print("=" * 80)
    print("SmishSentinel - End-to-End Demonstration")
    print("=" * 80)

    print(
        "Loading SmishSentinel pipeline..."
    )

    results = []

    for case in test_cases:

        result = analyze_message(
            case["message"]
        )

        print_result(
            case,
            result
        )

        results.append(
            {
                "id": case["id"],
                "name": case["name"],
                "message": case["message"],
                "result": result,
            }
        )

    # ---------------------------------------------------------------
    # Save results
    # ---------------------------------------------------------------

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "metrics"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir
        / "end_to_end_demo.json"
    )

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False
        )

    print()
    print("=" * 80)
    print(
        "End-to-end demonstration completed successfully."
    )
    print(
        f"Saved results to: {output_file}"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()