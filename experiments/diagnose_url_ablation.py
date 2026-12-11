import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.analyzer import analyze_message


pairs = [
    (
        "PAIR01",
        "Check this website: https://www.google.com",
        "Check this website.",
    ),
    (
        "PAIR02",
        "Here is the university website: https://www.karnavatiuniversity.com",
        "Here is the university website.",
    ),
    (
        "PAIR03",
        "Read this article: https://www.wikipedia.org",
        "Read this article.",
    ),
    (
        "PAIR04",
        "Here is the documentation: https://docs.python.org",
        "Here is the documentation.",
    ),
    (
        "PAIR05",
        "Meeting link: https://meet.google.com",
        "Meeting link.",
    ),
    (
        "PAIR06",
        "Please visit our company website at https://example.com",
        "Please visit our company website.",
    ),
]


print("=" * 80)
print("SmishSentinel - URL Ablation Diagnostic")
print("=" * 80)

for pair_id, with_url, without_url in pairs:

    result_with = analyze_message(with_url)
    result_without = analyze_message(without_url)

    report_with = result_with["threat_report"]
    report_without = result_without["threat_report"]

    text_with = result_with["text_analysis"]["smishing_score"]
    text_without = result_without["text_analysis"]["smishing_score"]

    print(f"\n[{pair_id}]")

    print("WITH URL")
    print(f"  Message : {with_url}")
    print(f"  Verdict : {report_with['verdict']}")
    print(f"  Risk    : {report_with['risk_score']:.3f}")
    print(f"  Text    : {text_with:.3f}")

    print("WITHOUT URL")
    print(f"  Message : {without_url}")
    print(f"  Verdict : {report_without['verdict']}")
    print(f"  Risk    : {report_without['risk_score']:.3f}")
    print(f"  Text    : {text_without:.3f}")

    print(f"TEXT DIFFERENCE: {text_with - text_without:+.3f}")


print("\n" + "=" * 80)
print("Diagnostic completed.")
print("=" * 80)