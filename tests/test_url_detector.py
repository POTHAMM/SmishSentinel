from app.detectors.url_detector import analyze_url, analyze_urls


def test_legitimate_https_url():
    result = analyze_url("https://www.google.com")

    assert result["risk_score"] == 0.0
    assert result["risk_level"] == "low"
    assert result["signals"] == []


def test_security_keywords_alone_are_not_high_risk():
    result = analyze_url("https://secure-bank.com/login")

    assert result["risk_score"] < 0.40
    assert result["risk_level"] == "low"
    assert "suspicious_keywords" in result["signals"]


def test_ip_http_security_combination():
    result = analyze_url(
        "http://192.168.1.10/login"
    )

    assert result["risk_score"] >= 0.40
    assert result["risk_level"] == "medium"
    assert "ip_address_hostname" in result["signals"]
    assert "http_ip_combination" in result["signals"]


def test_suspicious_tld_with_security_context():
    result = analyze_url(
        "https://secure-account.xyz/verify/login"
    )

    assert result["risk_score"] >= 0.40
    assert result["risk_level"] == "medium"
    assert "suspicious_tld" in result["signals"]
    assert "suspicious_tld_with_security_context" in result["signals"]


def test_punycode_with_security_context():
    result = analyze_url(
        "https://xn--pple-43d.com/login"
    )

    assert result["risk_score"] >= 0.40
    assert result["risk_level"] == "medium"
    assert "punycode_domain" in result["signals"]
    assert "punycode_with_security_context" in result["signals"]


def test_high_risk_multiple_indicators():
    result = analyze_url(
        "http://192.168.1.10/verify/account/login"
    )

    assert result["risk_score"] >= 0.70
    assert result["risk_level"] == "high"


def test_url_shortener_detected():
    result = analyze_url(
        "https://bit.ly/3Example"
    )

    assert result["risk_score"] >= 0.20
    assert "url_shortener" in result["signals"]


def test_empty_url():
    result = analyze_url("")

    assert result["risk_score"] == 0.0
    assert result["risk_level"] == "low"
    assert result["signals"] == []


def test_multiple_urls_uses_highest_risk():
    urls = [
        "https://www.google.com",
        "https://secure-account.xyz/verify/login",
    ]

    result = analyze_urls(urls)

    assert result["url_count"] == 2
    assert result["risk_score"] == 0.45
    assert result["risk_level"] == "medium"
    assert len(result["analyses"]) == 2