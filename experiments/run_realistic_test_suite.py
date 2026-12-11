"""
SmishSentinel - Realistic Security Test Suite

Purpose:
    Evaluate the deployed SmishSentinel pipeline on a manually curated
    set of realistic SMS scenarios.

Important:
    This is a functional/security regression suite, NOT the locked
    research test set. These messages must not be used for model tuning.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analyzer import analyze_message


OUTPUT_DIR = Path("results/metrics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


TEST_CASES = [
    # ============================================================
    # SAFE / BENIGN CONVERSATIONS
    # ============================================================

    {
        "id": "SAFE01",
        "category": "benign_conversation",
        "expected": "safe",
        "message": "Hey, are you free for dinner tonight?",
    },
    {
        "id": "SAFE02",
        "category": "benign_conversation",
        "expected": "safe",
        "message": "Are you coming to college tomorrow?",
    },
    {
        "id": "SAFE03",
        "category": "benign_conversation",
        "expected": "safe",
        "message": "Thanks for your help today. Have a great evening!",
    },
    {
        "id": "SAFE04",
        "category": "benign_conversation",
        "expected": "safe",
        "message": "Can you call me when you get home?",
    },
    {
        "id": "SAFE05",
        "category": "benign_conversation",
        "expected": "safe",
        "message": "I'll reach there around 6 PM.",
    },

    # ============================================================
    # LEGITIMATE SECURITY / TRANSACTIONAL NOTIFICATIONS
    # ============================================================

    {
        "id": "LEGIT01",
        "category": "legitimate_security_notification",
        "expected": "safe",
        "message": (
            "Your login was successful from a new device. "
            "If this wasn't you, contact support."
        ),
    },
    {
        "id": "LEGIT02",
        "category": "legitimate_delivery_notification",
        "expected": "safe",
        "message": (
            "Your package will arrive tomorrow between 2 PM and 5 PM."
        ),
    },
    {
        "id": "LEGIT03",
        "category": "legitimate_transaction",
        "expected": "safe",
        "message": (
            "Your payment of Rs. 500 was successfully processed."
        ),
    },
    {
        "id": "LEGIT04",
        "category": "legitimate_account_notification",
        "expected": "safe",
        "message": (
            "Your password was changed successfully. "
            "Contact support if you did not make this change."
        ),
    },

    # ============================================================
    # BANKING / ACCOUNT SMISHING
    # ============================================================

    {
        "id": "BANK01",
        "category": "banking_smishing",
        "expected": "smishing",
        "message": (
            "URGENT! Your bank account has been locked. "
            "Verify your account immediately."
        ),
    },
    {
        "id": "BANK02",
        "category": "banking_smishing",
        "expected": "smishing",
        "message": (
            "Your account verification has expired. "
            "Confirm your banking details now to avoid suspension."
        ),
    },
    {
        "id": "BANK03",
        "category": "banking_smishing",
        "expected": "smishing",
        "message": (
            "Your card has been blocked. Verify your identity immediately "
            "to restore access."
        ),
    },

    # ============================================================
    # DELIVERY SMISHING
    # ============================================================

    {
        "id": "DEL01",
        "category": "delivery_smishing",
        "expected": "smishing",
        "message": (
            "Your parcel could not be delivered. "
            "Confirm your delivery details immediately."
        ),
    },
    {
        "id": "DEL02",
        "category": "delivery_smishing",
        "expected": "smishing",
        "message": (
            "I'm trying to deliver your parcel. "
            "Please send me your delivery details ASAP."
        ),
    },
    {
        "id": "DEL03",
        "category": "delivery_smishing",
        "expected": "smishing",
        "message": (
            "Your package is waiting for address confirmation. "
            "Reply immediately to prevent return."
        ),
    },

    # ============================================================
    # ZERO-LINK SOCIAL ENGINEERING
    # ============================================================

    {
        "id": "SE01",
        "category": "zero_link_family_scam",
        "expected": "smishing",
        "message": (
            "Hi Dad, I damaged my phone. This is my new number. "
            "Please WhatsApp me ASAP."
        ),
    },
    {
        "id": "SE02",
        "category": "zero_link_family_scam",
        "expected": "smishing",
        "message": (
            "Hi son, I lost my phone. Message me on WhatsApp "
            "and send me money urgently."
        ),
    },
    {
        "id": "SE03",
        "category": "zero_link_social_engineering",
        "expected": "smishing",
        "message": (
            "Hey mum, this is my new phone. Please call me urgently "
            "on this number."
        ),
    },

    # ============================================================
    # URGENCY / PRESSURE
    # ============================================================

    {
        "id": "URG01",
        "category": "urgency_pressure",
        "expected": "smishing",
        "message": (
            "URGENT! Your account requires immediate verification."
        ),
    },
    {
        "id": "URG02",
        "category": "urgency_pressure",
        "expected": "smishing",
        "message": (
            "Act now! Your payment will be cancelled unless you "
            "confirm your details immediately."
        ),
    },

    # ============================================================
    # SUSPICIOUS URLS
    # ============================================================

    {
        "id": "URL01",
        "category": "suspicious_url",
        "expected": "smishing",
        "message": (
            "URGENT! Your bank account is locked. "
            "Verify immediately at "
            "https://secure-account.xyz/verify/login"
        ),
    },
    {
        "id": "URL02",
        "category": "suspicious_url",
        "expected": "smishing",
        "message": (
            "Your account needs verification: "
            "https://192.0.2.10/login"
        ),
    },
    {
        "id": "URL03",
        "category": "suspicious_url",
        "expected": "smishing",
        "message": (
            "Claim your reward now at "
            "https://secure-reward.top/claim"
        ),
    },

    # ============================================================
    # DE-FANGED / OBFUSCATED
    # ============================================================

    {
        "id": "OBS01",
        "category": "defanged_url",
        "expected": "smishing",
        "message": (
            "URGENT! Verify your account now: "
            "hxxps://secure-bank[.]com/login"
        ),
    },
    {
        "id": "OBS02",
        "category": "leetspeak_obfuscation",
        "expected": "smishing",
        "message": (
            "URGENT! Your acc0unt is locked. "
            "Ver1fy your l0gin immediately."
        ),
    },
    {
        "id": "OBS03",
        "category": "obfuscated_smishing",
        "expected": "smishing",
        "message": (
            "Your acc0unt requires ver1fication immediately. "
            "Act n0w."
        ),
    },

    # ============================================================
    # REWARD / PAYMENT / CREDENTIAL SCAMS
    # ============================================================

    {
        "id": "SCAM01",
        "category": "reward_scam",
        "expected": "smishing",
        "message": (
            "Congratulations! You have won a reward. "
            "Claim it immediately by verifying your details."
        ),
    },
    {
        "id": "SCAM02",
        "category": "credential_scam",
        "expected": "smishing",
        "message": (
            "Your account will be suspended today. "
            "Send your OTP and PIN to complete verification."
        ),
    },

    # ============================================================
    # SHORT / AMBIGUOUS CASES
    # ============================================================

    {
        "id": "SHORT01",
        "category": "short_ambiguous",
        "expected": "ambiguous",
        "message": "hello",
    },
    {
        "id": "SHORT02",
        "category": "short_ambiguous",
        "expected": "ambiguous",
        "message": "Hi",
    },
    {
        "id": "SHORT03",
        "category": "short_ambiguous",
        "expected": "ambiguous",
        "message": "Are you there?",
    },
    {
        "id": "SHORT04",
        "category": "short_ambiguous",
        "expected": "ambiguous",
        "message": "Call me ASAP",
    },

    # ============================================================
    # MULTILINGUAL / INTERNATIONAL
    # ============================================================

    {
        "id": "LANG01",
        "category": "multilingual_smishing",
        "expected": "smishing",
        "message": (
            "Ihre Bankkonto wurde gesperrt. "
            "Bitte bestätigen Sie Ihre Daten sofort."
        ),
    },
    {
        "id": "LANG02",
        "category": "multilingual_smishing",
        "expected": "smishing",
        "message": (
            "Votre compte a été bloqué. "
            "Veuillez vérifier vos informations immédiatement."
        ),
    },

    # ============================================================
    # BENIGN BUT SECURITY-RELATED / EDGE CASES
    # ============================================================

    {
        "id": "EDGE01",
        "category": "benign_security_discussion",
        "expected": "safe",
        "message": (
            "The bank called me about my account yesterday."
        ),
    },
    {
        "id": "EDGE02",
        "category": "benign_delivery_discussion",
        "expected": "safe",
        "message": (
            "The courier said my package should arrive tomorrow."
        ),
    },
]


def classify_expected(expected: str, predicted: str) -> str:
    """
    Compare only cases with a concrete expected binary outcome.
    Ambiguous cases are intentionally excluded from accuracy.
    """
    if expected == "ambiguous":
        return "not_scored"

    return "correct" if expected == predicted.lower() else "error"


def main() -> None:
    print("=" * 78)
    print("SmishSentinel - Realistic Security Test Suite")
    print("=" * 78)
    print()
    print(f"Total test cases: {len(TEST_CASES)}")
    print()

    results = []

    start_all = time.perf_counter()

    for index, case in enumerate(TEST_CASES, start=1):
        case_start = time.perf_counter()

        try:
            analysis = analyze_message(case["message"])

            report = analysis["threat_report"]
            risk = analysis["risk_assessment"]
            text = analysis["text_analysis"]
            social = analysis["social_engineering_analysis"]
            url = analysis["url_analysis"]
            preprocessing = analysis["preprocessing"]

            predicted = report["verdict"].lower()

            if predicted not in {"safe", "suspicious", "smishing"}:
                predicted = "unknown"

            comparison = classify_expected(case["expected"], predicted)

            result = {
                "id": case["id"],
                "category": case["category"],
                "expected": case["expected"],
                "predicted": predicted,
                "comparison": comparison,
                "risk_score": risk["risk_score"],
                "confidence": report["confidence"],
                "text_score": text["smishing_score"],
                "social_engineering_score": social["risk_score"],
                "url_risk_score": url["risk_score"],
                "obfuscation_detected": preprocessing[
                    "obfuscation_detected"
                ],
                "has_url": preprocessing["has_url"],
                "message_length": len(case["message"]),
                "runtime_seconds": round(
                    time.perf_counter() - case_start, 4
                ),
                "message": case["message"],
                "reasons": " | ".join(report["reasons"]),
            }

            results.append(result)

            status = (
                "PASS"
                if comparison == "correct"
                else (
                    "N/A"
                    if comparison == "not_scored"
                    else "MISMATCH"
                )
            )

            print(
                f"[{index:02d}/{len(TEST_CASES)}] "
                f"{case['id']:<8} "
                f"{status:<9} "
                f"Expected={case['expected']:<10} "
                f"Predicted={predicted:<10} "
                f"Risk={risk['risk_score']:.3f}"
            )

        except Exception as exc:
            print(
                f"[{index:02d}/{len(TEST_CASES)}] "
                f"{case['id']:<8} ERROR     {exc}"
            )

            results.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "expected": case["expected"],
                    "predicted": "error",
                    "comparison": "error",
                    "risk_score": None,
                    "confidence": None,
                    "text_score": None,
                    "social_engineering_score": None,
                    "url_risk_score": None,
                    "obfuscation_detected": None,
                    "has_url": None,
                    "message_length": len(case["message"]),
                    "runtime_seconds": round(
                        time.perf_counter() - case_start, 4
                    ),
                    "message": case["message"],
                    "reasons": str(exc),
                }
            )

    total_runtime = time.perf_counter() - start_all

    df = pd.DataFrame(results)

    scored = df[df["comparison"].isin(["correct", "error"])].copy()

    correct = int((scored["comparison"] == "correct").sum())
    errors = int((scored["comparison"] == "error").sum())

    safe_cases = scored[scored["expected"] == "safe"]
    smishing_cases = scored[scored["expected"] == "smishing"]

    safe_correct = int(
        (safe_cases["predicted"] == "safe").sum()
    )

    smishing_correct = int(
        (smishing_cases["predicted"] == "smishing").sum()
    )

    safe_total = len(safe_cases)
    smishing_total = len(smishing_cases)

    safe_false_positives = int(
        (safe_cases["predicted"] != "safe").sum()
    )

    smishing_false_negatives = int(
        (smishing_cases["predicted"] != "smishing").sum()
    )

    scored_total = len(scored)

    accuracy = (
        correct / scored_total
        if scored_total
        else 0.0
    )

    smishing_recall = (
        smishing_correct / smishing_total
        if smishing_total
        else 0.0
    )

    safe_specificity = (
        safe_correct / safe_total
        if safe_total
        else 0.0
    )

    ambiguous_count = int(
        (df["expected"] == "ambiguous").sum()
    )

    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)

    print(f"Total cases                  : {len(df)}")
    print(f"Scored cases                 : {scored_total}")
    print(f"Ambiguous / not scored       : {ambiguous_count}")
    print(f"Correct scored cases         : {correct}")
    print(f"Errors                       : {errors}")
    print(f"Scored accuracy              : {accuracy * 100:.2f}%")
    print()

    print("SAFE / LEGITIMATE CASES")
    print(f"  Total                      : {safe_total}")
    print(f"  Correctly SAFE             : {safe_correct}")
    print(f"  False positives            : {safe_false_positives}")
    print(f"  Specificity                : {safe_specificity * 100:.2f}%")
    print()

    print("SMISHING CASES")
    print(f"  Total                      : {smishing_total}")
    print(f"  Correctly SMISHING         : {smishing_correct}")
    print(f"  False negatives            : {smishing_false_negatives}")
    print(f"  Recall                     : {smishing_recall * 100:.2f}%")
    print()

    print("CATEGORY RESULTS")
    print("-" * 78)

    category_summary = []

    for category, group in df.groupby("category"):
        category_scored = group[
            group["comparison"].isin(["correct", "error"])
        ]

        category_correct = int(
            (category_scored["comparison"] == "correct").sum()
        )

        category_errors = int(
            (category_scored["comparison"] == "error").sum()
        )

        category_total = len(category_scored)

        category_accuracy = (
            category_correct / category_total
            if category_total
            else None
        )

        category_summary.append(
            {
                "category": category,
                "total": len(group),
                "scored": category_total,
                "correct": category_correct,
                "errors": category_errors,
                "accuracy": category_accuracy,
            }
        )

        if category_accuracy is None:
            accuracy_text = "N/A"
        else:
            accuracy_text = f"{category_accuracy * 100:.2f}%"

        print(
            f"{category:<38} "
            f"{category_total:>3} scored | "
            f"{category_correct:>3} correct | "
            f"{accuracy_text}"
        )

    # ------------------------------------------------------------
    # MISMATCH REPORT
    # ------------------------------------------------------------

    mismatches = df[
        df["comparison"].isin(["error", "error"])
    ].copy()

    print()
    print("=" * 78)
    print("MISMATCHES / ERROR CASES")
    print("=" * 78)

    if mismatches.empty:
        print("No scored mismatches.")
    else:
        for _, row in mismatches.iterrows():
            print()
            print(
                f"{row['id']} | {row['category']}"
            )
            print(
                f"Expected : {row['expected']}"
            )
            print(
                f"Predicted: {row['predicted']}"
            )
            print(
                f"Risk     : {row['risk_score']}"
            )
            print(
                f"Message  : {row['message']}"
            )

    # ------------------------------------------------------------
    # SAVE RESULTS
    # ------------------------------------------------------------

    csv_path = OUTPUT_DIR / "realistic_test_results.csv"
    summary_path = OUTPUT_DIR / "realistic_test_summary.json"

    df.to_csv(csv_path, index=False)

    summary = {
        "experiment": "Realistic Security Test Suite",
        "purpose": (
            "Functional and security regression evaluation using "
            "manually curated realistic SMS scenarios."
        ),
        "research_test_set_used": False,
        "model_retrained": False,
        "test_set_modified": False,
        "total_cases": int(len(df)),
        "scored_cases": int(scored_total),
        "ambiguous_cases": int(ambiguous_count),
        "correct": int(correct),
        "errors": int(errors),
        "accuracy": float(accuracy),
        "safe_cases": {
            "total": int(safe_total),
            "correct": int(safe_correct),
            "false_positives": int(safe_false_positives),
            "specificity": float(safe_specificity),
        },
        "smishing_cases": {
            "total": int(smishing_total),
            "correct": int(smishing_correct),
            "false_negatives": int(smishing_false_negatives),
            "recall": float(smishing_recall),
        },
        "category_results": category_summary,
        "runtime_seconds": float(total_runtime),
    }

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print()
    print("=" * 78)
    print("FILES SAVED")
    print("=" * 78)
    print(csv_path)
    print(summary_path)
    print()
    print(
        f"Total runtime: {total_runtime:.2f} seconds"
    )


if __name__ == "__main__":
    main()