from app.explanation.explainer import generate_threat_report


def test_smishing_report_contains_reasons():
    analysis = {
        "preprocessing": {
            "obfuscation_detected": False,
        },
        "text_analysis": {
            "predicted_label": "smishing",
            "smishing_score": 0.99,
        },
        "social_engineering_analysis": {
            "risk_score": 0.50,
            "risk_level": "medium",
            "signals": [
                "urgency_or_pressure",
                "financial_context",
            ],
        },
        "url_analysis": {
            "risk_score": 0.45,
            "risk_level": "medium",
            "signals": [
                "suspicious_tld",
                "suspicious_keywords",
                "suspicious_tld_with_security_context",
            ],
        },
        "risk_assessment": {
            "risk_level": "smishing",
            "risk_score": 0.80,
            "confidence": "medium",
            "evidence": [
                "strong_text_classifier_signal",
                "moderate_url_signal",
            ],
        },
    }

    report = generate_threat_report(analysis)

    assert report["verdict"] == "SMISHING"
    assert report["risk_score"] == 0.80
    assert report["confidence"] == "medium"

    assert len(report["reasons"]) > 0

    assert any(
        "AI text classifier" in reason
        for reason in report["reasons"]
    )

    assert any(
        "URL" in reason
        for reason in report["reasons"]
    )

    assert "Do not click" in report["recommendation"]


def test_safe_report():
    analysis = {
        "preprocessing": {
            "obfuscation_detected": False,
        },
        "text_analysis": {
            "predicted_label": "legitimate",
            "smishing_score": 0.01,
        },
        "social_engineering_analysis": {
            "risk_score": 0.0,
            "risk_level": "low",
            "signals": [],
        },
        "url_analysis": {
            "risk_score": 0.0,
            "risk_level": "low",
            "signals": [],
        },
        "risk_assessment": {
            "risk_level": "safe",
            "risk_score": 0.01,
            "confidence": "high",
            "evidence": [],
        },
    }

    report = generate_threat_report(analysis)

    assert report["verdict"] == "SAFE"
    assert report["risk_score"] == 0.01
    assert report["confidence"] == "high"

    assert len(report["reasons"]) == 1
    assert "No strong threat indicators" in report["reasons"][0]

    assert "normal security precautions" in report["recommendation"]


def test_obfuscation_is_explained():
    analysis = {
        "preprocessing": {
            "obfuscation_detected": True,
        },
        "text_analysis": {
            "predicted_label": "smishing",
            "smishing_score": 0.95,
        },
        "social_engineering_analysis": {
            "risk_score": 0.15,
            "risk_level": "low",
            "signals": [],
        },
        "url_analysis": {
            "risk_score": 0.0,
            "risk_level": "low",
            "signals": [],
        },
        "risk_assessment": {
            "risk_level": "smishing",
            "risk_score": 0.80,
            "confidence": "medium",
            "evidence": [
                "strong_text_classifier_signal",
                "strong_obfuscation_signal",
            ],
        },
    }

    report = generate_threat_report(analysis)

    assert report["verdict"] == "SMISHING"

    assert any(
        "obfuscation" in reason.lower()
        for reason in report["reasons"]
    )


def test_invalid_input():
    try:
        generate_threat_report("invalid")
    except TypeError:
        return

    assert False