"""
SmishSentinel - URL Intelligence Detector

Analyzes extracted/reconstructed URLs for suspicious
characteristics commonly associated with phishing and
smishing campaigns.

This module does NOT extract URLs from messages.
URL extraction and defanged-URL reconstruction are
handled by the security-aware normalizer.
"""

from __future__ import annotations

import ipaddress
import math
import re
from urllib.parse import urlparse


# -------------------------------------------------------------------
# Known suspicious indicators
# -------------------------------------------------------------------

SUSPICIOUS_TLDS = {
    "top",
    "xyz",
    "click",
    "link",
    "work",
    "live",
    "buzz",
    "gq",
    "tk",
    "ml",
    "cf",
    "ga",
}

URL_SHORTENERS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "is.gd",
    "cutt.ly",
    "bit.do",
    "shorturl.at",
    "ow.ly",
    "buff.ly",
    "rebrand.ly",
}

SUSPICIOUS_KEYWORDS = {
    "login",
    "verify",
    "verification",
    "account",
    "secure",
    "security",
    "update",
    "confirm",
    "password",
    "signin",
    "bank",
    "payment",
    "wallet",
    "reward",
    "claim",
    "refund",
    "delivery",
    "invoice",
    "unlock",
}


# -------------------------------------------------------------------
# Basic URL helpers
# -------------------------------------------------------------------

def _clean_url(url: str) -> str:
    """Remove common punctuation accidentally captured with a URL."""

    return url.rstrip(".,!?;:)]}")


def _get_hostname(url: str) -> str:
    """Return the normalized hostname."""

    parsed = urlparse(url)

    hostname = parsed.hostname

    if not hostname:
        return ""

    return hostname.lower().rstrip(".")


def _is_ip_address(hostname: str) -> bool:
    """Check whether the hostname is an IPv4 or IPv6 address."""

    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        return False


def _calculate_entropy(value: str) -> float:
    """Calculate Shannon entropy."""

    if not value:
        return 0.0

    frequencies = {
        character: value.count(character)
        for character in set(value)
    }

    length = len(value)

    entropy = 0.0

    for count in frequencies.values():
        probability = count / length
        entropy -= probability * math.log2(probability)

    return entropy


# -------------------------------------------------------------------
# URL feature detectors
# -------------------------------------------------------------------

def _has_suspicious_tld(hostname: str) -> bool:
    """Detect commonly abused/suspicious TLDs."""

    parts = hostname.split(".")

    if len(parts) < 2:
        return False

    return parts[-1] in SUSPICIOUS_TLDS


def _is_shortener(hostname: str) -> bool:
    """Detect known URL-shortening services."""

    return hostname in URL_SHORTENERS


def _has_punycode(hostname: str) -> bool:
    """Detect IDN domains represented using xn--."""

    return "xn--" in hostname


def _count_subdomains(hostname: str) -> int:
    """Count subdomain labels."""

    if not hostname:
        return 0

    return max(0, len(hostname.split(".")) - 2)


def _has_excessive_subdomains(hostname: str) -> bool:
    """Detect unusually deep subdomain structures."""

    return _count_subdomains(hostname) >= 3


def _has_suspicious_keywords(url: str) -> list[str]:
    """Find security-sensitive keywords in the URL."""

    lowered = url.lower()

    return sorted(
        keyword
        for keyword in SUSPICIOUS_KEYWORDS
        if keyword in lowered
    )


def _has_userinfo(url: str) -> bool:
    """Detect username/password information embedded in a URL."""

    parsed = urlparse(url)

    return (
        parsed.username is not None
        or parsed.password is not None
    )


def _has_non_standard_port(url: str) -> bool:
    """Detect explicitly specified non-standard ports."""

    parsed = urlparse(url)

    if parsed.port is None:
        return False

    if parsed.scheme.lower() == "http":
        return parsed.port != 80

    if parsed.scheme.lower() == "https":
        return parsed.port != 443

    return True


# -------------------------------------------------------------------
# Single URL analysis
# -------------------------------------------------------------------

def analyze_url(url: str) -> dict:
    """
    Analyze one URL using transparent heuristic indicators.

    A single weak indicator should not automatically make a URL
    malicious. Stronger combinations of independent indicators
    increase the risk score.
    """

    if not isinstance(url, str):
        raise TypeError("URL must be a string.")

    url = _clean_url(url)

    if not url:
        return {
            "url": "",
            "risk_score": 0.0,
            "risk_level": "low",
            "signals": [],
            "features": {},
        }

    parsed = urlparse(url)
    hostname = _get_hostname(url)

    signals: list[str] = []

    # ---------------------------------------------------------------
    # Extract features
    # ---------------------------------------------------------------

    is_ip = _is_ip_address(hostname)
    suspicious_tld = _has_suspicious_tld(hostname)
    shortener = _is_shortener(hostname)
    punycode = _has_punycode(hostname)
    excessive_subdomains = _has_excessive_subdomains(hostname)
    userinfo = _has_userinfo(url)
    non_standard_port = _has_non_standard_port(url)

    suspicious_keywords = _has_suspicious_keywords(url)

    entropy = _calculate_entropy(hostname)
    url_length = len(url)

    keyword_count = len(suspicious_keywords)

    # ---------------------------------------------------------------
    # Base risk scoring
    # ---------------------------------------------------------------

    score = 0.0

    if is_ip:
        score += 0.30
        signals.append("ip_address_hostname")

    if suspicious_tld:
        score += 0.15
        signals.append("suspicious_tld")

    if shortener:
        score += 0.20
        signals.append("url_shortener")

    if punycode:
        score += 0.25
        signals.append("punycode_domain")

    if excessive_subdomains:
        score += 0.10
        signals.append("excessive_subdomains")

    if userinfo:
        score += 0.20
        signals.append("userinfo_in_url")

    if non_standard_port:
        score += 0.10
        signals.append("non_standard_port")

    if keyword_count > 0:
        score += min(
            0.15,
            0.05 * keyword_count,
        )
        signals.append("suspicious_keywords")

    if url_length >= 150:
        score += 0.10
        signals.append("very_long_url")

    if entropy >= 4.0 and len(hostname) >= 12:
        score += 0.10
        signals.append("high_hostname_entropy")

    if parsed.scheme.lower() == "http":
        score += 0.05
        signals.append("unencrypted_http")

    # ---------------------------------------------------------------
    # Contextual escalation
    # ---------------------------------------------------------------

    # Raw IP + credential/security keyword
    if is_ip and keyword_count > 0:
        score += 0.15
        signals.append("ip_with_security_context")

    # Suspicious TLD + credential/security keyword
    if suspicious_tld and keyword_count >= 1:
        score += 0.15
        signals.append("suspicious_tld_with_security_context")

    # Punycode + security keyword
    if punycode and keyword_count > 0:
        score += 0.15
        signals.append("punycode_with_security_context")

    # Shortener + security keyword
    if shortener and keyword_count > 0:
        score += 0.10
        signals.append("shortener_with_security_context")

    # HTTP + IP address
    if is_ip and parsed.scheme.lower() == "http":
        score += 0.10
        signals.append("http_ip_combination")

    # Multiple independent suspicious characteristics
    independent_indicators = sum(
        [
            is_ip,
            suspicious_tld,
            shortener,
            punycode,
            excessive_subdomains,
            userinfo,
            non_standard_port,
            url_length >= 150,
            entropy >= 4.0 and len(hostname) >= 12,
            parsed.scheme.lower() == "http",
        ]
    )

    if independent_indicators >= 3:
        score += 0.10
        signals.append("multiple_suspicious_indicators")

    # ---------------------------------------------------------------
    # Clamp score
    # ---------------------------------------------------------------

    score = min(
        1.0,
        max(0.0, score),
    )

    # ---------------------------------------------------------------
    # Risk level
    # ---------------------------------------------------------------

    if score >= 0.70:
        risk_level = "high"
    elif score >= 0.40:
        risk_level = "medium"
    else:
        risk_level = "low"

    # ---------------------------------------------------------------
    # Structured features
    # ---------------------------------------------------------------

    features = {
        "scheme": parsed.scheme.lower(),
        "hostname": hostname,
        "url_length": url_length,
        "hostname_length": len(hostname),
        "hostname_entropy": round(entropy, 4),
        "is_ip_address": is_ip,
        "suspicious_tld": suspicious_tld,
        "url_shortener": shortener,
        "punycode": punycode,
        "subdomain_count": _count_subdomains(hostname),
        "excessive_subdomains": excessive_subdomains,
        "userinfo_present": userinfo,
        "non_standard_port": non_standard_port,
        "suspicious_keywords": suspicious_keywords,
        "keyword_count": keyword_count,
        "https": parsed.scheme.lower() == "https",
    }

    return {
        "url": url,
        "risk_score": round(score, 4),
        "risk_level": risk_level,
        "signals": signals,
        "features": features,
    }


# -------------------------------------------------------------------
# Multiple URL analysis
# -------------------------------------------------------------------

def analyze_urls(urls: list[str]) -> dict:
    """
    Analyze all URLs associated with an SMS.

    The highest-risk URL determines the aggregate URL risk.
    """

    if not isinstance(urls, list):
        raise TypeError("urls must be a list.")

    analyses = [
        analyze_url(url)
        for url in urls
        if isinstance(url, str)
        and url.strip()
    ]

    if not analyses:
        return {
            "url_count": 0,
            "risk_score": 0.0,
            "risk_level": "low",
            "analyses": [],
            "signals": [],
        }

    highest_risk = max(
        analyses,
        key=lambda result: result["risk_score"],
    )

    combined_signals = sorted(
        {
            signal
            for result in analyses
            for signal in result["signals"]
        }
    )

    return {
        "url_count": len(analyses),
        "risk_score": highest_risk["risk_score"],
        "risk_level": highest_risk["risk_level"],
        "analyses": analyses,
        "signals": combined_signals,
    }


# -------------------------------------------------------------------
# Local demonstration
# -------------------------------------------------------------------

if __name__ == "__main__":

    test_urls = [
        "https://www.google.com",
        "https://secure-bank.com/login",
        "http://192.168.1.10/login",
        "https://bit.ly/3Example",
        "https://secure-account.xyz/verify/login",
        "https://xn--pple-43d.com/login",
        "http://192.168.1.10/verify/account/login",
    ]

    print()
    print("=== SmishSentinel URL Intelligence Test ===")

    for test_url in test_urls:

        result = analyze_url(test_url)

        print()
        print(f"URL: {test_url}")
        print(f"Risk Score: {result['risk_score']:.3f}")
        print(f"Risk Level: {result['risk_level']}")
        print(f"Signals: {result['signals']}")
        print(f"Features: {result['features']}")