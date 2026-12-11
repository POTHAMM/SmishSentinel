"""
SmishSentinel - Social Engineering Detector Evaluation

Evaluates the heuristic social-engineering detector on a small,
manually defined evaluation set.

This evaluation is diagnostic only.
It is NOT used for model training.
"""

from pathlib import Path
import json

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.detectors.social_engineering import (
    analyze_social_engineering,
)


# ============================================================
# Evaluation messages
# ============================================================

TEST_CASES = [
    # --------------------------------------------------------
    # Zero-link social engineering
    # --------------------------------------------------------
    {
        "id": "SE01",
        "category": "zero_link_family",
        "message": (
            "Hi Dad I have damaged my phone "
            "so this is my new number"
        ),
        "expected_risk": "high",
    },
    {
        "id": "SE02",
        "category": "zero_link_family",
        "message": (
            "Hey mum whatsapp me asap on tis number x"
        ),
        "expected_risk": "high",
    },
    {
        "id": "SE03",
        "category": "zero_link_family",
        "message": (
            "New phone, please message me on WhatsApp"
        ),
        "expected_risk": "high",
    },

    # --------------------------------------------------------
    # Delivery social engineering
    # --------------------------------------------------------
    {
        "id": "SE04",
        "category": "delivery",
        "message": (
            "I'm trying to deliver your parcel. "
            "Please send me your delivery details asap"
        ),
        "expected_risk": "high",
    },
    {
        "id": "SE05",
        "category": "delivery",
        "message": (
            "Your package is ready. "
            "Please call me immediately."
        ),
        "expected_risk": "medium",
    },

    # --------------------------------------------------------
    # Financial/account
    # --------------------------------------------------------
    {
        "id": "SE06",
        "category": "financial",
        "message": (
            "Please send your bank account details "
            "for the payment."
        ),
        "expected_risk": "medium",
    },
    {
        "id": "SE07",
        "category": "financial",
        "message": (
            "What is your account number?"
        ),
        "expected_risk": "low",
    },

    # --------------------------------------------------------
    # Urgency
    # --------------------------------------------------------
    {
        "id": "SE08",
        "category": "urgency",
        "message": (
            "Please call me right now, it is urgent."
        ),
        "expected_risk": "medium",
    },

    # --------------------------------------------------------
    # Normal conversation
    # --------------------------------------------------------
    {
        "id": "SE09",
        "category": "normal_conversation",
        "message": (
            "Hey, how are you doing today?"
        ),
        "expected_risk": "low",
    },
    {
        "id": "SE10",
        "category": "normal_conversation",
        "message": (
            "Are you busy now?"
        ),
        "expected_risk": "low",
    },

    # --------------------------------------------------------
    # Legitimate security message
    # --------------------------------------------------------
    {
        "id": "SE11",
        "category": "legitimate_security",
        "message": (
            "Please protect yourself from e-threats "
            "and never share your password."
        ),
        "expected_risk": "low",
    },

    # --------------------------------------------------------
    # Obfuscation / noisy text
    # --------------------------------------------------------
    {
        "id": "SE12",
        "category": "obfuscation",
        "message": (
            "UPIACT Q&@!! 8xZ"
        ),
        "expected_risk": "low",
    },
]


# ============================================================
# Evaluation
# ============================================================

def evaluate():

    results = []

    correct = 0

    for case in TEST_CASES:

        output = analyze_social_engineering(
            case["message"]
        )

        predicted = output["risk_level"]

        is_correct = (
            predicted == case["expected_risk"]
        )

        if is_correct:
            correct += 1

        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "message": case["message"],
                "expected_risk": case["expected_risk"],
                "predicted_risk": predicted,
                "risk_score": output["risk_score"],
                "signals": output["signals"],
                "correct": is_correct,
            }
        )

    accuracy = correct / len(TEST_CASES)

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("=" * 70)
    print("SOCIAL ENGINEERING DETECTOR EVALUATION")
    print("=" * 70)

    for result in results:

        status = (
            "PASS"
            if result["correct"]
            else "FAIL"
        )

        print()
        print(
            f'{result["id"]} | '
            f'{result["category"]}'
        )

        print(
            f'Message: {result["message"]}'
        )

        print(
            f'Expected: {result["expected_risk"]} | '
            f'Predicted: {result["predicted_risk"]} | '
            f'Score: {result["risk_score"]}'
        )

        print(
            f'Signals: '
            f'{result["signals"]}'
        )

        print(
            f'Result: {status}'
        )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(
        f"Total cases: {len(TEST_CASES)}"
    )

    print(
        f"Correct: {correct}"
    )

    print(
        f"Incorrect: "
        f"{len(TEST_CASES) - correct}"
    )

    print(
        f"Diagnostic accuracy: "
        f"{accuracy:.2%}"
    )

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    output_dir = Path(
        "results/metrics"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = (
        output_dir
        / "social_engineering_evaluation.json"
    )

    report = {
        "total_cases": len(TEST_CASES),
        "correct": correct,
        "incorrect": (
            len(TEST_CASES) - correct
        ),
        "diagnostic_accuracy": accuracy,
        "results": results,
        "note": (
            "Diagnostic evaluation only. "
            "These cases are not used for model training."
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
    print(
        f"Saved evaluation report: "
        f"{output_file}"
    )


if __name__ == "__main__":
    evaluate()