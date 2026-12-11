from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from notification_intent_detector import analyze_notification_intent


TEST_CASES = [
    (
        "ADV01",
        "Your account was successfully restored. Verify your identity immediately: <URL>",
        "malicious_notification",
    ),
    (
        "ADV02",
        "Your payment was successfully processed. Click here to claim your refund: <URL>",
        "malicious_notification",
    ),
    (
        "ADV03",
        "Your package was successfully scheduled. Pay the outstanding delivery fee now: <URL>",
        "malicious_notification",
    ),
    (
        "ADV04",
        "Security notification: your account was successfully updated. No action is required.",
        "benign_notification",
    ),
    (
        "ADV05",
        "Your transaction was successfully completed. Thank you for using our service.",
        "benign_notification",
    ),
    (
        "ADV06",
        "Your package was successfully delivered. Thank you for choosing our service.",
        "benign_notification",
    ),
    (
        "ADV07",
        "Your password was successfully changed. Click here immediately if you did not request this: <URL>",
        "malicious_notification",
    ),
    (
        "ADV08",
        "Your payment was received successfully. No action is required.",
        "benign_notification",
    ),
    (
        "ADV09",
        "Your delivery is scheduled successfully. Confirm your address immediately: <URL>",
        "malicious_notification",
    ),
    (
        "ADV10",
        "Your account security settings were updated successfully.",
        "benign_notification",
    ),
]


print("=" * 78)
print("SmishSentinel - Notification Intent Adversarial Test")
print("=" * 78)

correct = 0

for case_id, message, expected in TEST_CASES:

    result = analyze_notification_intent(message)

    predicted = result["intent"]

    passed = predicted == expected

    if passed:
        correct += 1

    status = "PASS" if passed else "FAIL"

    print(
        f"\n{case_id}  {status}"
    )

    print(
        f"Message       : {message}"
    )

    print(
        f"Expected      : {expected}"
    )

    print(
        f"Predicted     : {predicted}"
    )

    print(
        f"Notification  : "
        f"{result['notification_score']:.3f}"
    )

    print(
        f"Malicious     : "
        f"{result['malicious_intent_score']:.3f}"
    )

    print(
        f"Signals       : "
        f"{result['signals']}"
    )

    print(
        f"Evidence      : "
        f"{result['evidence']}"
    )


accuracy = correct / len(TEST_CASES)

print("\n" + "=" * 78)
print("SUMMARY")
print("=" * 78)

print(
    f"Correct : {correct}/{len(TEST_CASES)}"
)

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)

print("=" * 78)