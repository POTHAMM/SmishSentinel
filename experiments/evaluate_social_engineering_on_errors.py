"""
SmishSentinel - Social Engineering Evaluation on Model Errors

Runs the social-engineering detector against the real validation
messages that were involved in RoBERTa/DistilBERT errors.

This is diagnostic analysis only.
It does NOT retrain or modify any model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import Counter

# ------------------------------------------------------------
# Make project root importable when running from experiments/
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.detectors.social_engineering import (
    analyze_social_engineering,
)


# ============================================================
# Real validation-error messages
# ============================================================

ERROR_CASES = [
    {
        "category": "conversational",
        "message": "Hey, Anne how's it going so far?",
    },
    {
        "category": "short_or_ambiguous",
        "message": "]-[~ Hola . .",
    },
    {
        "category": "reward_or_gambling",
        "message": "10-20 McDonald's reward..",
    },
    {
        "category": "other",
        "message": (
            "Your Prick Will Get So Big That "
            "She'll Choke On It!"
        ),
    },
    {
        "category": "delivery_scam",
        "message": (
            "Its Jim!Im trying to deliver your parcel. "
            "Please send me your delivery details asap"
        ),
    },
    {
        "category": "conversational",
        "message": "Can't talk now. What's up?",
    },
    {
        "category": "conversational",
        "message": (
            "I think I'm going to take care of my skin "
            "do you want to accompany me?"
        ),
    },
    {
        "category": "obfuscation",
        "message": "UPIACT Q&...",
    },
    {
        "category": "short_or_ambiguous",
        "message": "I've been waiting s...",
    },
    {
        "category": "zero_link_social_engineering",
        "message": (
            "Hi Dad I have damaged my phone..."
        ),
    },
    {
        "category": "zero_link_social_engineering",
        "message": (
            "Hey mum whatsapp me asap on tis number x"
        ),
    },
    {
        "category": "zero_link_social_engineering",
        "message": (
            "Hallo Mama/Papa das ist meine ne..."
        ),
    },
    {
        "category": "obfuscation",
        "message": "UPIACT",
    },
    {
        "category": "delivery_scam",
        "message": (
            "I brought back my luggage because I was absent. "
            "Please confirm."
        ),
    },
    {
        "category": "delivery_scam",
        "message": "OMLOG E UPS HUB GA",
    },
    {
        "category": "short_or_ambiguous",
        "message": "Q@Dèè",
    },
    {
        "category": "reward_or_gambling",
        "message": "Is the airdrop real ?",
    },
    {
        "category": "other",
        "message": (
            "Please call him now anything that he says "
            "you let me know please"
        ),
    },
    {
        "category": "other",
        "message": (
            "My meat is now 2 ins longer from this..."
        ),
    },
    {
        "category": "obfuscation",
        "message": (
            "obfuscated gambling text"
        ),
    },
    {
        "category": "zero_link_social_engineering",
        "message": "New phone_ who dis?",
    },
    {
        "category": "conversational",
        "message": "Are you busy now?",
    },
    {
        "category": "conversational",
        "message": "Are you OK?...",
    },
]


# ============================================================
# Evaluation
# ============================================================

def evaluate():

    results = []

    risk_counter = Counter()
    signal_counter = Counter()
    category_counter = Counter()

    for index, case in enumerate(
        ERROR_CASES,
        start=1,
    ):

        output = analyze_social_engineering(
            case["message"]
        )

        risk_level = output["risk_level"]

        results.append(
            {
                "id": f"ERR{index:02d}",
                "category": case["category"],
                "message": case["message"],
                "risk_score": output["risk_score"],
                "risk_level": risk_level,
                "signals": output["signals"],
                "explanation": output["explanation"],
            }
        )

        risk_counter[risk_level] += 1

        category_counter[
            case["category"]
        ] += 1

        for signal in output["signals"]:
            signal_counter[signal] += 1

    # --------------------------------------------------------
    # Print detailed results
    # --------------------------------------------------------

    print("=" * 75)
    print("SOCIAL ENGINEERING DETECTOR")
    print("REAL MODEL-ERROR EVALUATION")
    print("=" * 75)

    for result in results:

        print()
        print(
            f'{result["id"]} | '
            f'{result["category"]}'
        )

        print(
            f'Message: {result["message"]}'
        )

        print(
            f'Risk: {result["risk_level"]} | '
            f'Score: {result["risk_score"]}'
        )

        print(
            f'Signals: {result["signals"]}'
        )

    # --------------------------------------------------------
    # Risk summary
    # --------------------------------------------------------

    print()
    print("=" * 75)
    print("RISK-LEVEL SUMMARY")
    print("=" * 75)

    for level in ["high", "medium", "low"]:

        print(
            f'{level.capitalize():<10}: '
            f'{risk_counter[level]}'
        )

    # --------------------------------------------------------
    # Signal summary
    # --------------------------------------------------------

    print()
    print("=" * 75)
    print("SIGNAL SUMMARY")
    print("=" * 75)

    if signal_counter:

        for signal, count in (
            signal_counter.most_common()
        ):

            print(
                f"{signal:<40} {count}"
            )

    else:

        print("No signals detected.")

    # --------------------------------------------------------
    # Category summary
    # --------------------------------------------------------

    print()
    print("=" * 75)
    print("CATEGORY SUMMARY")
    print("=" * 75)

    for category, count in (
        category_counter.most_common()
    ):

        category_results = [
            result
            for result in results
            if result["category"] == category
        ]

        high = sum(
            result["risk_level"] == "high"
            for result in category_results
        )

        medium = sum(
            result["risk_level"] == "medium"
            for result in category_results
        )

        low = sum(
            result["risk_level"] == "low"
            for result in category_results
        )

        print()
        print(category)
        print(f"  Total : {count}")
        print(f"  High  : {high}")
        print(f"  Medium: {medium}")
        print(f"  Low   : {low}")

    # --------------------------------------------------------
    # Focused zero-link analysis
    # --------------------------------------------------------

    zero_link_results = [
        result
        for result in results
        if result["category"]
        == "zero_link_social_engineering"
    ]

    print()
    print("=" * 75)
    print("ZERO-LINK SOCIAL-ENGINEERING ANALYSIS")
    print("=" * 75)

    if zero_link_results:

        high_or_medium = sum(
            result["risk_level"] in {
                "high",
                "medium",
            }
            for result in zero_link_results
        )

        print(
            f"Zero-link cases: "
            f"{len(zero_link_results)}"
        )

        print(
            f"Detected as medium/high: "
            f"{high_or_medium}"
        )

        print(
            f"Detection coverage: "
            f"{high_or_medium / len(zero_link_results):.2%}"
        )

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    output_dir = (
        PROJECT_ROOT
        / "results"
        / "metrics"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        output_dir
        / "social_engineering_model_error_evaluation.json"
    )

    report = {
        "total_error_cases": len(results),
        "risk_level_summary": dict(
            risk_counter
        ),
        "signal_summary": dict(
            signal_counter
        ),
        "category_summary": dict(
            category_counter
        ),
        "zero_link_analysis": {
            "total_cases": len(zero_link_results),
            "medium_or_high": sum(
                result["risk_level"] in {
                    "high",
                    "medium",
                }
                for result in zero_link_results
            ),
        },
        "results": results,
        "note": (
            "Diagnostic analysis only. "
            "These messages are existing validation "
            "model-error cases and are not used for "
            "training or parameter fitting."
        ),
    }

    with output_file.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("=" * 75)
    print(
        f"Saved report: {output_file}"
    )
    print("=" * 75)


if __name__ == "__main__":
    evaluate()