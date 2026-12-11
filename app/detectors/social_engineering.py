"""
SmishSentinel - Social Engineering Detector

Detects contextual social-engineering indicators in SMS messages.

Important:
This module produces security signals and evidence.
It does NOT make the final Safe/Suspicious/Smishing decision.
"""

from __future__ import annotations

import re
from typing import Any


# ============================================================
# Pattern definitions
# ============================================================

FAMILY_TERMS = [
    "mum",
    "mom",
    "mama",
    "papa",
    "dad",
    "father",
    "mother",
    "brother",
    "sister",
    "son",
    "daughter",
    "uncle",
    "aunt",
    "grandma",
    "grandfather",
    "grandmother",
]

# Device/number change context.
DEVICE_CHANGE_PATTERNS = [
    r"\bnew\s+number\b",
    r"\bnew[_\s-]+phone\b",
    r"\bnew\s+mobile\b",
    r"\btemporary\s+number\b",
    r"\btemp\s+number\b",
    r"\bthis\s+is\s+my\s+new\b",
    r"\bsave\s+(?:my|this)\s+(?:new\s+)?number\b",
    r"\bdamaged\s+(?:my\s+)?phone\b",
    r"\bbroke[n]?\s+(?:my\s+)?phone\b",
    r"\blost\s+(?:my\s+)?phone\b",
    r"\bphone\s+(?:is\s+)?(?:broken|damaged)\b",
    r"\bphone\s+stopped\s+working\b",
    r"\bchanged\s+(?:my\s+)?number\b",
]

MESSAGING_PLATFORM_TERMS = [
    "whatsapp",
    "telegram",
    "signal",
    "messenger",
    "viber",
]

MESSAGING_REDIRECT_PATTERNS = [
    r"\bmessage\s+me\b",
    r"\btext\s+me\b",
    r"\bcontact\s+me\b",
    r"\bchat\s+with\s+me\b",
]

CALL_REQUEST_PATTERNS = [
    r"\bcall\s+me\b",
    r"\bcall\s+us\b",
    r"\bcall\s+him\b",
    r"\bcall\s+her\b",
    r"\bcall\s+back\b",
    r"\bplease\s+call\b",
]

HELP_REQUEST_PATTERNS = [
    r"\bhelp\s+me\b",
    r"\bneed\s+your\s+help\b",
    r"\bcan\s+you\s+help\b",
    r"\bcould\s+you\s+help\b",
    r"\bi\s+need\s+help\b",
    r"\bsend\s+me\b",
    r"\bplease\s+send\b",
    r"\bcan\s+you\s+send\b",
    r"\bcould\s+you\s+send\b",
]

# Generic words such as "now" and "today" are intentionally
# excluded because they frequently occur in harmless messages.
STRONG_URGENCY_TERMS = [
    "urgent",
    "urgently",
    "asap",
    "immediately",
    "act now",
    "hurry",
    "emergency",
]

DELIVERY_TERMS = [
    "parcel",
    "package",
    "delivery",
    "courier",
    "shipment",
    "tracking",
    "luggage",
    "ups hub",
]

FINANCIAL_CONTEXT_TERMS = [
    "bank",
    "account",
    "upi",
    "payment",
    "money",
    "cash",
    "transfer",
    "transaction",
    "sort code",
]

FINANCIAL_SENSITIVE_TERMS = [
    "password",
    "pin",
    "otp",
    "cvv",
    "card number",
]

FINANCIAL_ACTION_PATTERNS = [
    r"\bsend\b.{0,50}\b(bank|account|payment|money|cash|transfer|upi)\b",
    r"\bshare\b.{0,50}\b(bank|account|payment|money|cash|transfer|upi)\b",
    r"\bprovide\b.{0,50}\b(bank|account|payment|money|cash|transfer|upi)\b",
    r"\btransfer\b.{0,50}\b(money|cash)\b",
    r"\bpay\b.{0,50}\b(account|bank|money)\b",
]


# ============================================================
# Helper functions
# ============================================================

def _contains_any(
    text: str,
    terms: list[str],
) -> list[str]:
    """Return terms occurring as meaningful words/phrases."""

    text_lower = text.lower()

    matches = []

    for term in terms:
        pattern = (
            r"(?<!\w)"
            + re.escape(term)
            + r"(?!\w)"
        )

        if re.search(
            pattern,
            text_lower,
        ):
            matches.append(term)

    return matches


def _matches_any_pattern(
    text: str,
    patterns: list[str],
) -> list[str]:
    """Return regex patterns that match the message."""

    matches = []

    for pattern in patterns:
        if re.search(
            pattern,
            text,
            flags=re.IGNORECASE,
        ):
            matches.append(pattern)

    return matches


# ============================================================
# Main detector
# ============================================================

def analyze_social_engineering(
    message: str,
) -> dict[str, Any]:
    """
    Analyze an SMS for contextual social-engineering indicators.

    Returns:
        risk_score
        risk_level
        signals
        evidence
        explanation

    The score is a heuristic diagnostic signal only.
    It is NOT the final SmishSentinel risk score.
    """

    if not isinstance(message, str):
        raise TypeError(
            "message must be a string"
        )

    text = message.strip()

    if not text:
        return {
            "risk_score": 0.0,
            "risk_level": "low",
            "signals": [],
            "evidence": {},
            "explanation": (
                "No message content was provided."
            ),
        }

    # --------------------------------------------------------
    # Base indicators
    # --------------------------------------------------------

    family_matches = _contains_any(
        text,
        FAMILY_TERMS,
    )

    device_change_matches = _matches_any_pattern(
        text,
        DEVICE_CHANGE_PATTERNS,
    )

    messaging_matches = _contains_any(
        text,
        MESSAGING_PLATFORM_TERMS,
    )

    messaging_redirect_matches = _matches_any_pattern(
        text,
        MESSAGING_REDIRECT_PATTERNS,
    )

    call_matches = _matches_any_pattern(
        text,
        CALL_REQUEST_PATTERNS,
    )

    help_matches = _matches_any_pattern(
        text,
        HELP_REQUEST_PATTERNS,
    )

    urgency_matches = _contains_any(
        text,
        STRONG_URGENCY_TERMS,
    )

    delivery_matches = _contains_any(
        text,
        DELIVERY_TERMS,
    )

    financial_context_matches = _contains_any(
        text,
        FINANCIAL_CONTEXT_TERMS,
    )

    sensitive_matches = _contains_any(
        text,
        FINANCIAL_SENSITIVE_TERMS,
    )

    financial_action_matches = _matches_any_pattern(
        text,
        FINANCIAL_ACTION_PATTERNS,
    )

    # --------------------------------------------------------
    # Signals
    # --------------------------------------------------------

    signals = []

    if family_matches:
        signals.append(
            "relationship_reference"
        )

    if device_change_matches:
        signals.append(
            "device_change_context"
        )

    if messaging_matches:
        signals.append(
            "messaging_platform_reference"
        )

    if messaging_redirect_matches:
        signals.append(
            "messaging_or_contact_redirect"
        )

    if call_matches:
        signals.append(
            "call_request"
        )

    if help_matches:
        signals.append(
            "help_or_action_request"
        )

    if urgency_matches:
        signals.append(
            "urgency_or_pressure"
        )

    if delivery_matches:
        signals.append(
            "delivery_context"
        )

    if financial_context_matches:
        signals.append(
            "financial_context"
        )

    if financial_action_matches:
        signals.append(
            "financial_action_request"
        )

    # --------------------------------------------------------
    # Scoring
    # --------------------------------------------------------

    score = 0.0

    # Basic contextual indicators.
    if family_matches:
        score += 0.10

    if messaging_matches:
        score += 0.10

    if messaging_redirect_matches:
        score += 0.05

    if call_matches:
        score += 0.05

    if delivery_matches:
        score += 0.10

    # Strong device-change indicator.
    if device_change_matches:
        score += 0.40

    if help_matches:
        score += 0.10

    if urgency_matches:
        score += 0.15

    if financial_action_matches:
        score += 0.30

    # Financial context by itself remains weak.
    if financial_context_matches:
        score += 0.05

    # --------------------------------------------------------
    # Interaction bonuses
    # --------------------------------------------------------

    # Classic family-impersonation pattern:
    # family reference + device/number change.
    if (
        family_matches
        and device_change_matches
    ):
        score += 0.20

    # New phone/number + messaging platform.
    if (
        device_change_matches
        and messaging_matches
    ):
        score += 0.20

    # New phone/number + request to contact/message.
    if (
        device_change_matches
        and messaging_redirect_matches
    ):
        score += 0.15

    # Family + messaging platform.
    if (
        family_matches
        and messaging_matches
    ):
        score += 0.10

    # Family + messaging + urgency.
    if (
        family_matches
        and messaging_matches
        and urgency_matches
    ):
        score += 0.15

    # Device change + urgency.
    if (
        device_change_matches
        and urgency_matches
    ):
        score += 0.10

    # Delivery + action request + urgency.
    if (
        delivery_matches
        and (help_matches or call_matches)
        and urgency_matches
    ):
        score += 0.20

    # Financial context + action.
    if (
        financial_context_matches
        and (
            help_matches
            or financial_action_matches
        )
    ):
        score += 0.15

    # --------------------------------------------------------
    # Conservative safeguards
    # --------------------------------------------------------

    # Isolated financial context is weak.
    if (
        len(signals) == 1
        and financial_context_matches
        and not financial_action_matches
    ):
        score = min(
            score,
            0.15,
        )

    # Sensitive credentials alone are not social engineering.
    if (
        sensitive_matches
        and len(signals) == 1
    ):
        score = min(
            score,
            0.10,
        )

    # A call request + urgency without another contextual
    # indicator is deliberately kept moderate/low.
    if (
        call_matches
        and urgency_matches
        and not (
            family_matches
            or device_change_matches
            or delivery_matches
            or financial_context_matches
            or messaging_matches
        )
    ):
        score = min(
            score,
            0.30,
        )

    score = min(
        score,
        1.0,
    )

    # --------------------------------------------------------
    # Risk level
    # --------------------------------------------------------

    if score >= 0.70:
        risk_level = "high"

    elif score >= 0.40:
        risk_level = "medium"

    else:
        risk_level = "low"

    # --------------------------------------------------------
    # Evidence
    # --------------------------------------------------------

    evidence = {
        "relationship_terms": family_matches,
        "device_change_patterns": (
            device_change_matches
        ),
        "messaging_platforms": messaging_matches,
        "messaging_redirect_patterns": (
            messaging_redirect_matches
        ),
        "call_requests": call_matches,
        "help_requests": help_matches,
        "urgency_terms": urgency_matches,
        "delivery_terms": delivery_matches,
        "financial_context_terms": (
            financial_context_matches
        ),
        "financial_sensitive_terms": (
            sensitive_matches
        ),
        "financial_action_patterns": (
            financial_action_matches
        ),
    }

    # --------------------------------------------------------
    # Explanation
    # --------------------------------------------------------

    if (
        family_matches
        and device_change_matches
    ):
        explanation = (
            "Potential relationship-based social "
            "engineering: a family relationship reference "
            "is combined with a device or number change."
        )

    elif (
        device_change_matches
        and messaging_matches
    ):
        explanation = (
            "Potential social engineering: a device or "
            "number change is combined with a messaging "
            "platform reference."
        )

    elif (
        delivery_matches
        and (
            help_matches
            or call_matches
        )
        and urgency_matches
    ):
        explanation = (
            "Potential delivery-related social engineering: "
            "the message combines delivery context with an "
            "action request and urgency."
        )

    elif financial_action_matches:
        explanation = (
            "Financial action language was detected, "
            "indicating a request involving financial "
            "information or transactions."
        )

    elif signals:
        explanation = (
            "Detected contextual indicators: "
            + ", ".join(signals)
            + "."
        )

    else:
        explanation = (
            "No strong social-engineering indicators "
            "were detected."
        )

    return {
        "risk_score": round(
            score,
            3,
        ),
        "risk_level": risk_level,
        "signals": signals,
        "evidence": evidence,
        "explanation": explanation,
    }