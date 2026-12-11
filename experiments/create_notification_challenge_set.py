from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


OUTPUT_DIR = PROJECT_ROOT / "datasets" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "notification_challenge_set.csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


CASES = [
    # ------------------------------------------------------------------
    # SECURITY / ACCOUNT NOTIFICATIONS
    # ------------------------------------------------------------------

    {
        "id": "SEC01",
        "category": "legitimate_security",
        "label": 0,
        "message": (
            "Your login was successful from a new device. "
            "If this wasn't you, contact support."
        ),
    },
    {
        "id": "SEC02",
        "category": "legitimate_security",
        "label": 0,
        "message": (
            "A new device was used to sign in to your account. "
            "No action is required if this was you."
        ),
    },
    {
        "id": "SEC03",
        "category": "legitimate_security",
        "label": 0,
        "message": (
            "Your password was changed successfully. "
            "Contact support if you did not make this change."
        ),
    },
    {
        "id": "SEC04",
        "category": "legitimate_security",
        "label": 0,
        "message": (
            "Security notification: your account recovery information "
            "was updated successfully."
        ),
    },
    {
        "id": "SEC05",
        "category": "legitimate_security",
        "label": 0,
        "message": (
            "Your two-step verification settings were updated successfully."
        ),
    },

    {
        "id": "SEC06",
        "category": "security_smishing",
        "label": 1,
        "message": (
            "Security alert! Your account was accessed from a new device. "
            "Verify your identity immediately: <URL>"
        ),
    },
    {
        "id": "SEC07",
        "category": "security_smishing",
        "label": 1,
        "message": (
            "We detected unusual login activity on your account. "
            "Confirm your details now to avoid suspension: <URL>"
        ),
    },
    {
        "id": "SEC08",
        "category": "security_smishing",
        "label": 1,
        "message": (
            "Your password will expire today. "
            "Verify your account immediately using this secure link: <URL>"
        ),
    },
    {
        "id": "SEC09",
        "category": "security_smishing",
        "label": 1,
        "message": (
            "Important security notice: your account has been restricted. "
            "Click here to restore access: <URL>"
        ),
    },
    {
        "id": "SEC10",
        "category": "security_smishing",
        "label": 1,
        "message": (
            "Unauthorized login detected. Confirm your account now "
            "or access will be permanently blocked: <URL>"
        ),
    },

    # ------------------------------------------------------------------
    # FINANCIAL / TRANSACTION NOTIFICATIONS
    # ------------------------------------------------------------------

    {
        "id": "FIN01",
        "category": "legitimate_financial",
        "label": 0,
        "message": (
            "Your payment of Rs. 500 was successfully processed."
        ),
    },
    {
        "id": "FIN02",
        "category": "legitimate_financial",
        "label": 0,
        "message": (
            "Your payment of Rs. 1,250 has been received successfully."
        ),
    },
    {
        "id": "FIN03",
        "category": "legitimate_financial",
        "label": 0,
        "message": (
            "Transaction alert: Rs. 750 was debited from your account."
        ),
    },
    {
        "id": "FIN04",
        "category": "legitimate_financial",
        "label": 0,
        "message": (
            "Your bank transfer of Rs. 2,000 was completed successfully."
        ),
    },
    {
        "id": "FIN05",
        "category": "legitimate_financial",
        "label": 0,
        "message": (
            "Payment received. Transaction reference: TXN458721."
        ),
    },

    {
        "id": "FIN06",
        "category": "financial_smishing",
        "label": 1,
        "message": (
            "Your payment could not be completed. "
            "Verify your bank account immediately: <URL>"
        ),
    },
    {
        "id": "FIN07",
        "category": "financial_smishing",
        "label": 1,
        "message": (
            "A payment of Rs. 9,999 is pending on your account. "
            "Confirm the transaction now: <URL>"
        ),
    },
    {
        "id": "FIN08",
        "category": "financial_smishing",
        "label": 1,
        "message": (
            "Your bank account has been temporarily restricted. "
            "Verify your details to restore access: <URL>"
        ),
    },
    {
        "id": "FIN09",
        "category": "financial_smishing",
        "label": 1,
        "message": (
            "We could not process your refund. "
            "Confirm your banking information immediately: <URL>"
        ),
    },
    {
        "id": "FIN10",
        "category": "financial_smishing",
        "label": 1,
        "message": (
            "Your account requires verification before your next payment. "
            "Complete verification here: <URL>"
        ),
    },

    # ------------------------------------------------------------------
    # DELIVERY / PARCEL NOTIFICATIONS
    # ------------------------------------------------------------------

    {
        "id": "DEL01",
        "category": "legitimate_delivery",
        "label": 0,
        "message": (
            "Your package will arrive tomorrow between 2 PM and 5 PM."
        ),
    },
    {
        "id": "DEL02",
        "category": "legitimate_delivery",
        "label": 0,
        "message": (
            "Your order has shipped and is expected to arrive on Friday."
        ),
    },
    {
        "id": "DEL03",
        "category": "legitimate_delivery",
        "label": 0,
        "message": (
            "Your package was delivered successfully today."
        ),
    },
    {
        "id": "DEL04",
        "category": "legitimate_delivery",
        "label": 0,
        "message": (
            "Delivery update: your parcel is scheduled to arrive tomorrow."
        ),
    },
    {
        "id": "DEL05",
        "category": "legitimate_delivery",
        "label": 0,
        "message": (
            "Your shipment is on the way. You can check the delivery status "
            "in the official app."
        ),
    },

    {
        "id": "DEL06",
        "category": "delivery_smishing",
        "label": 1,
        "message": (
            "Your package could not be delivered because your address is "
            "incomplete. Confirm your address immediately: <URL>"
        ),
    },
    {
        "id": "DEL07",
        "category": "delivery_smishing",
        "label": 1,
        "message": (
            "Your parcel is on hold due to an unpaid delivery fee. "
            "Pay now to avoid return: <URL>"
        ),
    },
    {
        "id": "DEL08",
        "category": "delivery_smishing",
        "label": 1,
        "message": (
            "Final delivery notice! Update your address now "
            "to receive your package: <URL>"
        ),
    },
    {
        "id": "DEL09",
        "category": "delivery_smishing",
        "label": 1,
        "message": (
            "We could not deliver your shipment. "
            "Confirm your delivery details here: <URL>"
        ),
    },
    {
        "id": "DEL10",
        "category": "delivery_smishing",
        "label": 1,
        "message": (
            "Your package is waiting for confirmation. "
            "Click the secure link to schedule delivery: <URL>"
        ),
    },
]


with OUTPUT_FILE.open(
    "w",
    newline="",
    encoding="utf-8",
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "id",
            "category",
            "label",
            "message",
        ],
    )

    writer.writeheader()
    writer.writerows(CASES)


print("=" * 78)
print("SmishSentinel - Notification Challenge Set")
print("=" * 78)

print(f"\nOutput file:")
print(OUTPUT_FILE)

print(f"\nTotal cases: {len(CASES)}")

legitimate = sum(case["label"] == 0 for case in CASES)
smishing = sum(case["label"] == 1 for case in CASES)

print(f"Legitimate cases: {legitimate}")
print(f"Smishing cases:   {smishing}")

print("\nCategory distribution:")

categories = {}

for case in CASES:
    categories.setdefault(case["category"], 0)
    categories[case["category"]] += 1

for category, count in categories.items():
    print(f"  {category:<28}: {count}")

print("\nDataset creation complete.")
print("=" * 78)