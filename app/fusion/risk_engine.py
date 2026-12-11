"""
SmishSentinel - Risk Fusion Engine

Combines independent detector signals into a final
risk assessment.

The fusion engine does not replace the underlying
detectors. It combines their outputs transparently.
"""

from __future__ import annotations

from typing import Any


def _clamp(value: float) -> float:
    """Keep a score between 0 and 1."""
    return max(0.0, min(1.0, float(value)))


def fuse_risk(
    text_score: float,
    social_engineering_score: float = 0.0,
    url_score: float = 0.0,
    obfuscation_score: float = 0.0,
) -> dict[str, Any]:
    """
    Combine detector scores into a final SmishSentinel risk score.

    Parameters
    ----------
    text_score:
        Score produced by the primary text classifier.

    social_engineering_score:
        Contextual social-engineering detector score.

    url_score:
        URL intelligence score.

    obfuscation_score:
        Obfuscation/anomaly score.

    Returns
    -------
    dict
        Final score, verdict, confidence, evidence,
        and component scores.

    Notes
    -----
    Initial weights are deliberately transparent and should
    be evaluated later through ablation experiments.
    """

    # --------------------------------------------------------
    # Normalize and clamp all detector scores
    # --------------------------------------------------------

    text_score = _clamp(text_score)

    social_engineering_score = _clamp(
        social_engineering_score
    )

    url_score = _clamp(
        url_score
    )

    obfuscation_score = _clamp(
        obfuscation_score
    )

    # --------------------------------------------------------
    # Initial transparent fusion weights
    # --------------------------------------------------------

    weights = {
        "text": 0.60,
        "social_engineering": 0.20,
        "url": 0.15,
        "obfuscation": 0.05,
    }

    # --------------------------------------------------------
    # Weighted fusion
    # --------------------------------------------------------

    weighted_score = (
        text_score * weights["text"]
        + social_engineering_score
        * weights["social_engineering"]
        + url_score
        * weights["url"]
        + obfuscation_score
        * weights["obfuscation"]
    )

    # --------------------------------------------------------
    # Strong primary-model confidence safeguard
    # --------------------------------------------------------
    #
    # The text classifier is the primary detector.
    #
    # If it is highly confident, the weighted fusion should
    # not dilute that signal into a lower-risk verdict simply
    # because the other detectors have little or no evidence.
    #
    # This is intentionally conservative:
    #
    #     text >= 0.90
    #         ↓
    #     preserve at least 80% of that confidence
    #
    # Example:
    #
    #     text_score = 0.95
    #     0.95 * 0.80 = 0.76
    #
    #     0.76 >= 0.70 → smishing
    #

    if text_score >= 0.90:
        weighted_score = max(
            weighted_score,
            text_score * 0.80,
        )

    # --------------------------------------------------------
    # Contextual escalation
    # --------------------------------------------------------
    #
    # If the primary model is uncertain but another detector
    # has strong evidence, allow contextual evidence to
    # influence the final result.
    #
    # Example:
    #
    #     text = 0.20
    #     social engineering = 0.90
    #
    # The contextual detector can therefore prevent a
    # strong social-engineering attack from being dismissed
    # solely because the text classifier is uncertain.
    #

    strong_context = max(
        social_engineering_score,
        url_score,
    )

    if (
        text_score < 0.50
        and strong_context >= 0.80
    ):
        weighted_score = max(
            weighted_score,
            strong_context * 0.70,
        )

    # --------------------------------------------------------
    # Final score
    # --------------------------------------------------------

    final_score = _clamp(
        weighted_score
    )

    # --------------------------------------------------------
    # Verdict
    # --------------------------------------------------------
    #
    # >= 0.70  → Smishing
    # >= 0.40  → Suspicious
    # <  0.40  → Safe
    #

    if final_score >= 0.70:
        verdict = "smishing"

    elif final_score >= 0.40:
        verdict = "suspicious"

    else:
        verdict = "safe"

    # --------------------------------------------------------
    # Confidence
    # --------------------------------------------------------

    if (
        final_score >= 0.85
        or final_score <= 0.15
    ):
        confidence = "high"

    elif (
        final_score >= 0.65
        or final_score <= 0.30
    ):
        confidence = "medium"

    else:
        confidence = "low"

    # --------------------------------------------------------
    # Evidence generation
    # --------------------------------------------------------

    evidence: list[str] = []

    # Text classifier evidence
    if text_score >= 0.70:
        evidence.append(
            "strong_text_classifier_signal"
        )

    elif text_score >= 0.40:
        evidence.append(
            "moderate_text_classifier_signal"
        )

    # Social-engineering evidence
    if social_engineering_score >= 0.70:
        evidence.append(
            "strong_social_engineering_signal"
        )

    elif social_engineering_score >= 0.40:
        evidence.append(
            "moderate_social_engineering_signal"
        )

    # URL evidence
    if url_score >= 0.70:
        evidence.append(
            "strong_url_signal"
        )

    elif url_score >= 0.40:
        evidence.append(
            "moderate_url_signal"
        )

    # Obfuscation evidence
    if obfuscation_score >= 0.70:
        evidence.append(
            "strong_obfuscation_signal"
        )

    elif obfuscation_score >= 0.40:
        evidence.append(
            "moderate_obfuscation_signal"
        )

    # --------------------------------------------------------
    # Return structured assessment
    # --------------------------------------------------------

    return {
        "risk_score": round(
            final_score,
            4,
        ),

        "risk_level": verdict,

        "confidence": confidence,

        "evidence": evidence,

        "components": {
            "text_score": round(
                text_score,
                4,
            ),

            "social_engineering_score": round(
                social_engineering_score,
                4,
            ),

            "url_score": round(
                url_score,
                4,
            ),

            "obfuscation_score": round(
                obfuscation_score,
                4,
            ),
        },

        "weights": weights,
    }