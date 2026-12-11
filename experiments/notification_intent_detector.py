from __future__ import annotations

import re
from typing import Any


def _contains_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)


# ----------------------------------------------------------------------
# Notification / benign-status language
# ----------------------------------------------------------------------

NOTIFICATION_PATTERNS = [
    # Generic status/completion language
    r"\bsuccessful\b",
    r"\bsuccessfully\b",
    r"\bprocessed\b",
    r"\bcompleted\b",
    r"\breceived\b",
    r"\bscheduled\b",
    r"\bexpected to\b",
    r"\bwill arrive\b",
    r"\bwas delivered\b",
    r"\bis on the way\b",

    # Security/account status notifications
    r"\blogin was successful\b",
    r"\bsign[ -]?in was successful\b",
    r"\bwas changed successfully\b",
    r"\bwas updated successfully\b",
    r"\bwas changed\b",
    r"\bwas updated\b",
    r"\bno action is required\b",
    r"\bif this was you\b",
    r"\bcontact support\b",

    # Financial status notifications
    r"\btransaction alert\b",
    r"\bpayment received\b",
    r"\bpayment of\b",
    r"\bwas debited\b",
    r"\bwas credited\b",
    r"\bdebited from\b",
    r"\bcredited to\b",
    r"\btransaction reference\b",

    # Delivery status notifications
    r"\bwas delivered successfully\b",
    r"\bdelivery update\b",
    r"\bis scheduled to arrive\b",
    r"\bshipment is on the way\b",
]


# ----------------------------------------------------------------------
# Security / financial / delivery domains
# ----------------------------------------------------------------------

SECURITY_PATTERNS = [
    r"\blogin\b",
    r"\bsign[ -]?in\b",
    r"\bsecurity\b",
    r"\bpassword\b",
    r"\bdevice\b",
    r"\baccount\b",
    r"\bverification\b",
    r"\bverification settings\b",
]

FINANCIAL_PATTERNS = [
    r"\bpayment\b",
    r"\btransaction\b",
    r"\bdebited\b",
    r"\bcredited\b",
    r"\btransfer\b",
    r"\brefund\b",
    r"\bbank\b",
    r"\brs\.\b",
    r"\binr\b",
]

DELIVERY_PATTERNS = [
    r"\bpackage\b",
    r"\bparcel\b",
    r"\bdelivery\b",
    r"\bdelivered\b",
    r"\bshipment\b",
    r"\bshipping\b",
    r"\barrive\b",
]


# ----------------------------------------------------------------------
# Explicit action / malicious-intent indicators
# ----------------------------------------------------------------------

VERIFICATION_PATTERNS = [
    r"\bverify\b",
    r"\bconfirm\b",
    r"\bvalidate\b",
    r"\bauthenticate\b",
    r"\bconfirm your details\b",
    r"\bverify your identity\b",
]


ACTION_PATTERNS = [
    r"\bclick\b",
    r"\bvisit\b",
    r"\bopen\b",
    r"\bpay\b",
    r"\bsend\b",
    r"\bprovide\b",
    r"\bupdate your\b",
    r"\bcomplete verification\b",
]


URGENCY_PATTERNS = [
    r"\burgent\b",
    r"\burgently\b",
    r"\basap\b",
    r"\bimmediately\b",
    r"\bact now\b",
    r"\bhurry\b",
    r"\btoday\b",
    r"\bfinal\b",
]


CONSEQUENCE_PATTERNS = [
    r"\bsuspend\b",
    r"\bsuspension\b",
    r"\bblocked\b",
    r"\bblock\b",
    r"\brestricted\b",
    r"\brestriction\b",
    r"\bexpire\b",
    r"\bexpired\b",
    r"\bavoid\b",
    r"\bpermanently\b",
    r"\bon hold\b",
    r"\breturn\b",
]


URL_PATTERNS = [
    r"https?://",
    r"\bwww\.",
    r"<url>",
]


def analyze_notification_intent(message: str) -> dict[str, Any]:
    """
    Experimental notification-vs-malicious intent detector.

    IMPORTANT:
    This module is an isolated research experiment.

    It does NOT make the production SmishSentinel security decision.
    It does NOT replace RoBERTa.
    """

    if not isinstance(message, str):
        raise TypeError("message must be a string.")

    text = message.strip()

    if not text:
        return {
            "notification_score": 0.0,
            "malicious_intent_score": 0.0,
            "intent": "unknown",
            "signals": [],
            "evidence": [],
        }

    notification = _contains_any(
        text,
        NOTIFICATION_PATTERNS,
    )

    security = _contains_any(
        text,
        SECURITY_PATTERNS,
    )

    financial = _contains_any(
        text,
        FINANCIAL_PATTERNS,
    )

    delivery = _contains_any(
        text,
        DELIVERY_PATTERNS,
    )

    verification = _contains_any(
        text,
        VERIFICATION_PATTERNS,
    )

    action = _contains_any(
        text,
        ACTION_PATTERNS,
    )

    urgency = _contains_any(
        text,
        URGENCY_PATTERNS,
    )

    consequence = _contains_any(
        text,
        CONSEQUENCE_PATTERNS,
    )

    url = _contains_any(
        text,
        URL_PATTERNS,
    )

    domain_present = (
        security
        or financial
        or delivery
    )

    malicious_intent_score = 0.0
    notification_score = 0.0

    signals: list[str] = []
    evidence: list[str] = []

    # --------------------------------------------------------------
    # Explicit malicious-intent signals
    # --------------------------------------------------------------

    if verification:
        malicious_intent_score += 0.25
        signals.append("verification_request")

    if action:
        malicious_intent_score += 0.20
        signals.append("action_request")

    if urgency:
        malicious_intent_score += 0.15
        signals.append("urgency_or_pressure")

    if consequence:
        malicious_intent_score += 0.20
        signals.append("negative_consequence")

    if url:
        malicious_intent_score += 0.25
        signals.append("url_presence")

    # --------------------------------------------------------------
    # Domain + intent combinations
    # --------------------------------------------------------------

    if domain_present and verification:
        malicious_intent_score += 0.15
        evidence.append(
            "domain_context_combined_with_verification"
        )

    if domain_present and action:
        malicious_intent_score += 0.10
        evidence.append(
            "domain_context_combined_with_action"
        )

    if domain_present and urgency:
        malicious_intent_score += 0.10
        evidence.append(
            "domain_context_combined_with_urgency"
        )

    if verification and urgency:
        malicious_intent_score += 0.10
        evidence.append(
            "verification_combined_with_urgency"
        )

    if url and (verification or action):
        malicious_intent_score += 0.15
        evidence.append(
            "url_combined_with_user_action"
        )

    if consequence and (verification or action):
        malicious_intent_score += 0.10
        evidence.append(
            "consequence_combined_with_action"
        )

    # --------------------------------------------------------------
    # Benign notification evidence
    # --------------------------------------------------------------

    if notification:
        notification_score += 0.35
        signals.append("notification_language")

    if domain_present and notification:
        notification_score += 0.20
        evidence.append(
            "domain_context_with_status_notification"
        )

    # Strong benign status patterns.
    if _contains_any(
        text,
        [
            r"\bsuccessfully processed\b",
            r"\bsuccessfully completed\b",
            r"\bpayment received\b",
            r"\bwas delivered successfully\b",
            r"\bno action is required\b",
            r"\bno action is required if this was you\b",
        ],
    ):
        notification_score += 0.25
        evidence.append(
            "strong_transactional_status_language"
        )

    # --------------------------------------------------------------
    # Reduce benign interpretation when malicious intent is explicit
    # --------------------------------------------------------------

    if malicious_intent_score >= 0.40:
        notification_score *= 0.25

    # --------------------------------------------------------------
    # Conservative normalization
    # --------------------------------------------------------------

    malicious_intent_score = min(
        malicious_intent_score,
        1.0,
    )

    notification_score = min(
        notification_score,
        1.0,
    )

    # --------------------------------------------------------------
    # Final experimental interpretation
    # --------------------------------------------------------------

    if (
        malicious_intent_score >= 0.60
        and malicious_intent_score > notification_score
    ):
        intent = "malicious_notification"

    elif (
        notification_score >= 0.50
        and notification_score > malicious_intent_score
    ):
        intent = "benign_notification"

    elif (
        malicious_intent_score >= 0.40
        and malicious_intent_score > notification_score
    ):
        intent = "suspicious_notification"

    else:
        intent = "ambiguous"

    return {
        "notification_score": round(
            notification_score,
            4,
        ),
        "malicious_intent_score": round(
            malicious_intent_score,
            4,
        ),
        "intent": intent,
        "signals": signals,
        "evidence": evidence,
        "domains": {
            "security": security,
            "financial": financial,
            "delivery": delivery,
        },
    }