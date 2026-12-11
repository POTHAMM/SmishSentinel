"""
SmishSentinel - Explainability Layer

Converts detector and risk-fusion outputs into a structured,
human-readable threat explanation.

The explanation layer does NOT make the security decision.
The decision is made by the detection and risk-fusion layers.
"""

from __future__ import annotations

from typing import Any


def _add_unique(items: list[str], item: str) -> None:
    """Add an explanation only if it is not already present."""

    if item not in items:
        items.append(item)


def _build_reasons(
    text_analysis: dict[str, Any],
    social_analysis: dict[str, Any],
    url_analysis: dict[str, Any],
    preprocessing: dict[str, Any],
    risk_assessment: dict[str, Any],
) -> list[str]:
    """Build evidence-based reasons for the final assessment."""

    reasons: list[str] = []

    text_score = text_analysis.get(
        "smishing_score",
        0.0,
    )

    social_score = social_analysis.get(
        "risk_score",
        0.0,
    )

    url_score = url_analysis.get(
        "risk_score",
        0.0,
    )

    risk_score = risk_assessment.get(
        "risk_score",
        0.0,
    )

    # ---------------------------------------------------------------
    # Text classifier evidence
    # ---------------------------------------------------------------

    if text_score >= 0.90:
        _add_unique(
            reasons,
            "The AI text classifier detected strong smishing characteristics.",
        )

    elif text_score >= 0.60:
        _add_unique(
            reasons,
            "The AI text classifier detected elevated smishing characteristics.",
        )

    # ---------------------------------------------------------------
    # Social-engineering evidence
    # ---------------------------------------------------------------

    social_signals = social_analysis.get(
        "signals",
        [],
    )

    if social_score >= 0.70:
        _add_unique(
            reasons,
            "The message contains strong social-engineering indicators.",
        )

    elif social_score >= 0.40:
        _add_unique(
            reasons,
            "The message contains moderate social-engineering indicators.",
        )

    signal_explanations = {
        "relationship_reference":
            "It references a personal relationship such as a family member.",

        "device_change_context":
            "It claims a phone or device change that may be used to establish a false identity.",

        "messaging_platform_reference":
            "It asks the recipient to continue the interaction through a messaging platform.",

        "urgency_or_pressure":
            "It uses urgency or pressure to encourage rapid action.",

        "help_or_action_request":
            "It asks the recipient to perform an action.",

        "delivery_context":
            "It uses a delivery or parcel-related scenario.",

        "financial_context":
            "It contains financial or account-related context.",

        "call_request":
            "It asks the recipient to make contact by phone.",
    }

    for signal in social_signals:

        explanation = signal_explanations.get(signal)

        if explanation:
            _add_unique(
                reasons,
                explanation,
            )

    # ---------------------------------------------------------------
    # URL evidence
    # ---------------------------------------------------------------

    url_signals = url_analysis.get(
        "signals",
        [],
    )

    if url_score >= 0.70:
        _add_unique(
            reasons,
            "The message contains a high-risk URL.",
        )

    elif url_score >= 0.40:
        _add_unique(
            reasons,
            "The message contains a suspicious URL with multiple risk indicators.",
        )

    elif url_score > 0.0:
        _add_unique(
            reasons,
            "The message contains a URL with suspicious characteristics.",
        )

    url_signal_explanations = {
        "ip_address_hostname":
            "The URL uses an IP address instead of a conventional domain name.",

        "suspicious_tld":
            "The URL uses a TLD that is treated as a suspicious heuristic indicator.",

        "url_shortener":
            "The URL uses a known URL-shortening service.",

        "punycode_domain":
            "The URL uses a Punycode/IDN domain representation.",

        "excessive_subdomains":
            "The URL contains an unusually deep subdomain structure.",

        "userinfo_in_url":
            "The URL contains embedded user information.",

        "non_standard_port":
            "The URL uses a non-standard network port.",

        "suspicious_keywords":
            "The URL contains security-sensitive keywords.",

        "very_long_url":
            "The URL is unusually long.",

        "high_hostname_entropy":
            "The hostname has unusually high character entropy.",

        "unencrypted_http":
            "The URL uses unencrypted HTTP.",

        "ip_with_security_context":
            "An IP-based URL is combined with security-sensitive context.",

        "http_ip_combination":
            "An IP-based URL is combined with unencrypted HTTP.",

        "suspicious_tld_with_security_context":
            "A suspicious-TLD indicator is combined with security-sensitive URL context.",

        "punycode_with_security_context":
            "A Punycode domain is combined with security-sensitive URL context.",

        "shortener_with_security_context":
            "A URL shortener is combined with security-sensitive URL context.",

        "multiple_suspicious_indicators":
            "Multiple independent URL risk indicators are present.",
    }

    for signal in url_signals:

        explanation = url_signal_explanations.get(signal)

        if explanation:
            _add_unique(
                reasons,
                explanation,
            )

    # ---------------------------------------------------------------
    # Obfuscation evidence
    # ---------------------------------------------------------------

    if preprocessing.get(
        "obfuscation_detected",
        False,
    ):
        _add_unique(
            reasons,
            "The message contains an obfuscation indicator such as URL defanging, zero-width characters, or leetspeak.",
        )

    # ---------------------------------------------------------------
    # Fusion evidence
    # ---------------------------------------------------------------

    fusion_evidence = risk_assessment.get(
        "evidence",
        [],
    )

    fusion_explanations = {
        "strong_text_classifier_signal":
            "The final assessment was strongly influenced by the AI text classifier.",

        "strong_social_engineering_signal":
            "The final assessment was strongly influenced by social-engineering evidence.",

        "strong_url_signal":
            "The final assessment was strongly influenced by URL intelligence.",

        "moderate_social_engineering_signal":
            "Social-engineering evidence contributed materially to the final assessment.",

        "moderate_url_signal":
            "URL intelligence contributed materially to the final assessment.",

        "strong_obfuscation_signal":
            "Message obfuscation contributed materially to the final assessment.",
    }

    for evidence in fusion_evidence:

        explanation = fusion_explanations.get(evidence)

        if explanation:
            _add_unique(
                reasons,
                explanation,
            )

    # ---------------------------------------------------------------
    # Fallback
    # ---------------------------------------------------------------

    if not reasons and risk_score < 0.40:
        reasons.append(
            "No strong threat indicators were detected by the current analysis layers."
        )

    return reasons


def _build_recommendation(
    risk_level: str,
) -> str:
    """Generate a user-facing recommendation."""

    if risk_level == "smishing":
        return (
            "Do not click links, provide credentials, send sensitive "
            "information, or follow instructions in this message. "
            "Verify the request through a trusted channel."
        )

    if risk_level == "suspicious":
        return (
            "Treat this message with caution. Avoid interacting with "
            "links or sharing sensitive information until the sender "
            "and request have been independently verified."
        )

    return (
        "No strong threat indicators were detected. "
        "Continue to use normal security precautions."
    )


def generate_threat_report(
    analysis_result: dict[str, Any],
) -> dict[str, Any]:
    """
    Generate a structured explainable threat report.

    This function consumes the outputs of the existing detection
    pipeline and does not modify the security decision.
    """

    if not isinstance(analysis_result, dict):
        raise TypeError(
            "analysis_result must be a dictionary."
        )

    preprocessing = analysis_result.get(
        "preprocessing",
        {},
    )

    text_analysis = analysis_result.get(
        "text_analysis",
        {},
    )

    social_analysis = analysis_result.get(
        "social_engineering_analysis",
        {},
    )

    url_analysis = analysis_result.get(
        "url_analysis",
        {},
    )

    risk_assessment = analysis_result.get(
        "risk_assessment",
        {},
    )

    risk_level = risk_assessment.get(
        "risk_level",
        "safe",
    )

    risk_score = risk_assessment.get(
        "risk_score",
        0.0,
    )

    confidence = risk_assessment.get(
        "confidence",
        "low",
    )

    reasons = _build_reasons(
        text_analysis=text_analysis,
        social_analysis=social_analysis,
        url_analysis=url_analysis,
        preprocessing=preprocessing,
        risk_assessment=risk_assessment,
    )

    recommendation = _build_recommendation(
        risk_level,
    )

    return {
        "verdict": risk_level.upper(),
        "risk_score": round(
            risk_score,
            4,
        ),
        "confidence": confidence,

        "reasons": reasons,

        "recommendation": recommendation,

        "detector_summary": {
            "text_model": text_analysis.get(
                "predicted_label"
            ),
            "smishing_score": text_analysis.get(
                "smishing_score",
                0.0,
            ),
            "social_engineering_score": social_analysis.get(
                "risk_score",
                0.0,
            ),
            "url_risk_score": url_analysis.get(
                "risk_score",
                0.0,
            ),
            "obfuscation_detected": preprocessing.get(
                "obfuscation_detected",
                False,
            ),
        },

        "evidence": risk_assessment.get(
            "evidence",
            [],
        ),
    }