"""
SmishSentinel - End-to-End Message Analyzer

Complete detection pipeline:

SMS
 ↓
Security-Aware Normalization
 ↓
 ┌──────────────────────────────────────┐
 │                                      │
 ↓                                      ↓
RoBERTa Text Detector          URL Intelligence
 ↓                                      ↓
 └───────────────┬──────────────────────┘
                 ↓
        Social Engineering
                 ↓
            Risk Fusion
                 ↓
          Explainability
                 ↓
       Structured Threat Report
"""


from __future__ import annotations

from typing import Any

from app.preprocessing.normalizer import normalize_message
from app.detectors.text_detector import analyze_text
from app.detectors.social_engineering import analyze_social_engineering
from app.detectors.url_detector import analyze_urls
from app.fusion.risk_engine import fuse_risk
from app.explanation.explainer import generate_threat_report


def analyze_message(message: str) -> dict[str, Any]:
    """
    Analyze one message through the complete SmishSentinel pipeline.

    Detection layers:
    - Security-aware preprocessing
    - RoBERTa text classification
    - URL intelligence
    - Social-engineering analysis
    - Risk fusion
    - Explainable threat reporting

    The explanation layer does not make the security decision.
    It explains the decision produced by the detection pipeline.
    """

    if not isinstance(message, str):
        raise TypeError("message must be a string.")

    # ---------------------------------------------------------------
    # 1. Security-aware preprocessing
    # ---------------------------------------------------------------

    preprocessing_result = normalize_message(message)

    normalized_text = preprocessing_result["normalized_text"]

    # ---------------------------------------------------------------
    # 2. AI text detection
    # ---------------------------------------------------------------

    text_result = analyze_text(normalized_text)

    text_score = text_result["smishing_score"]

    # ---------------------------------------------------------------
    # 3. Social-engineering detection
    # ---------------------------------------------------------------

    social_result = analyze_social_engineering(normalized_text)

    social_score = social_result["risk_score"]

    # ---------------------------------------------------------------
    # 4. URL intelligence
    # ---------------------------------------------------------------

    detected_urls = list(
        preprocessing_result.get("urls", [])
    )

    reconstructed_urls = list(
        preprocessing_result.get("reconstructed_urls", [])
    )

    # Prevent duplicate URL analysis.
    all_urls = list(
        dict.fromkeys(
            detected_urls + reconstructed_urls
        )
    )

    url_result = analyze_urls(all_urls)

    url_score = url_result["risk_score"]

    # ---------------------------------------------------------------
    # 5. Obfuscation analysis
    # ---------------------------------------------------------------

    if preprocessing_result["obfuscation_detected"]:
        obfuscation_score = 1.0
    else:
        obfuscation_score = 0.0

    # ---------------------------------------------------------------
    # 6. Risk fusion
    # ---------------------------------------------------------------

    risk_result = fuse_risk(
        text_score=text_score,
        social_engineering_score=social_score,
        url_score=url_score,
        obfuscation_score=obfuscation_score,
    )

    # ---------------------------------------------------------------
    # 7. Build complete analysis result
    # ---------------------------------------------------------------

    analysis_result = {
        "message": message,

        "preprocessing": preprocessing_result,

        "text_analysis": text_result,

        "social_engineering_analysis": social_result,

        "url_analysis": url_result,

        "risk_assessment": risk_result,
    }

    # ---------------------------------------------------------------
    # 8. Generate explainable threat report
    # ---------------------------------------------------------------

    threat_report = generate_threat_report(
        analysis_result
    )

    analysis_result["threat_report"] = threat_report

    return analysis_result