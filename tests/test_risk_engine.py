from app.fusion.risk_engine import fuse_risk


def test_strong_text_signal():

    result = fuse_risk(
        text_score=0.95,
    )

    assert result["risk_level"] == "smishing"
    assert result["risk_score"] > 0.50


def test_social_engineering_escalation():

    result = fuse_risk(
        text_score=0.20,
        social_engineering_score=0.90,
    )

    assert result["risk_level"] in {
        "suspicious",
        "smishing",
    }

    assert result["risk_score"] >= 0.40


def test_safe_message():

    result = fuse_risk(
        text_score=0.05,
        social_engineering_score=0.0,
        url_score=0.0,
        obfuscation_score=0.0,
    )

    assert result["risk_level"] == "safe"
    assert result["risk_score"] < 0.40


def test_strong_url_signal():

    result = fuse_risk(
        text_score=0.30,
        url_score=0.90,
    )

    assert result["risk_score"] >= 0.40


def test_scores_are_clamped():

    result = fuse_risk(
        text_score=2.0,
        social_engineering_score=-1.0,
        url_score=5.0,
    )

    assert 0.0 <= result["risk_score"] <= 1.0

    for value in result["components"].values():
        assert 0.0 <= value <= 1.0