from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(__file__).resolve().parent

DATASETS_DIR = ROOT / "datasets"
PROCESSED_DIR = DATASETS_DIR / "processed"

RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"


# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="SmishSentinel | AI Smishing Defense",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# ANALYZER
# =============================================================================

try:
    from app.analyzer import analyze_message

    ANALYZER_AVAILABLE = True
    ANALYZER_ERROR = ""

except Exception as exc:
    ANALYZER_AVAILABLE = False
    ANALYZER_ERROR = str(exc)


# =============================================================================
# FILE HELPERS
# =============================================================================

def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, dict):
            return data

    except Exception:
        pass

    return {}


def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except Exception:
        return pd.DataFrame()


# =============================================================================
# FORMATTING
# =============================================================================

def esc(value: Any) -> str:
    return html.escape(str(value))


def number(value: Any, decimals: int = 2) -> str:
    try:
        return f"{float(value):.{decimals}f}"
    except Exception:
        return "—"


def percentage(value: Any, decimals: int = 2) -> str:
    try:
        value = float(value)

        if abs(value) <= 1:
            value *= 100

        return f"{value:.{decimals}f}%"

    except Exception:
        return "—"


def probability(value: Any) -> str:
    return percentage(value, 1)


# =============================================================================
# HTML RENDER HELPER
# =============================================================================
#
# IMPORTANT:
# Every f-string below is written inside indented Python function bodies,
# so its lines carry the surrounding Python indentation (4, 8, 12+ spaces).
# Markdown treats any line indented 4+ spaces as a *code block*, so passing
# that indentation straight into st.markdown(..., unsafe_allow_html=True)
# causes Streamlit to render the raw HTML tags as literal text instead of
# parsing them (this was the "raw <div> tags visible on screen" bug).
#
# render_html() strips the Python indentation from every line before
# handing the HTML to st.markdown, so it always renders as intended.

def render_html(content: str) -> None:
    lines = content.strip("\n").split("\n")
    cleaned = "\n".join(line.strip() for line in lines)
    st.markdown(cleaned, unsafe_allow_html=True)


# =============================================================================
# FINAL MODEL METRICS
# =============================================================================

def get_final_metrics() -> dict[str, Any]:

    metrics_path = (
        METRICS_DIR
        / "final_test_roberta_v2_evaluation.json"
    )

    metrics = load_json(metrics_path)

    defaults = {
        "accuracy": 0.994164,
        "precision": 0.998413,
        "recall": 0.994729,
        "f1": 0.996567,
        "specificity": 0.990923,
        "roc_auc": 0.999383,
        "average_precision": 0.999899,
        "tn": 655,
        "fp": 6,
        "fn": 20,
        "tp": 3774,
        "test_samples": 4455,
    }

    for key, value in defaults.items():
        metrics.setdefault(key, value)

    return metrics


# =============================================================================
# RESULT HELPERS
# =============================================================================

def get_report(result: dict[str, Any]) -> dict[str, Any]:
    return result.get("threat_report", {}) or {}


def get_risk(result: dict[str, Any]) -> dict[str, Any]:
    return result.get("risk_assessment", {}) or {}


def get_text(result: dict[str, Any]) -> dict[str, Any]:
    return result.get("text_analysis", {}) or {}


def get_social(result: dict[str, Any]) -> dict[str, Any]:
    return result.get("social_engineering_analysis", {}) or {}


def get_url(result: dict[str, Any]) -> dict[str, Any]:
    return result.get("url_analysis", {}) or {}


# =============================================================================
# THEME
# =============================================================================

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"


# =============================================================================
# SIDEBAR THEME SELECTOR
# =============================================================================

with st.sidebar:

    selected_theme = st.selectbox(
        "🎨 Appearance",
        ["Dark", "Light"],
        index=0 if st.session_state.theme == "Dark" else 1,
        key="appearance_selector",
    )

    st.session_state.theme = selected_theme


# =============================================================================
# THEME COLORS
# =============================================================================

if selected_theme == "Dark":

    COLORS = {
        "app_bg": "#070b12",
        "sidebar_bg": "#081019",
        "card": "#0d151f",
        "card_alt": "#0b131c",
        "border": "#1b2a38",
        "text": "#f2f5f8",
        "heading": "#f5f7fa",
        "muted": "#8192a3",
        "secondary": "#aab7c4",
        "cyan": "#24c9f2",
        "teal": "#2dd4bf",
        "red": "#ff5a64",
        "yellow": "#f5b942",
        "input_bg": "#0b121a",
        "input_text": "#f4f7fa",
        "hero_start": "#0c1e2b",
        "hero_end": "#0a111a",
        "panel_bg": "#111923",
        "panel_text": "#edf3f7",
    }

else:

    COLORS = {
        "app_bg": "#f3f7fa",
        "sidebar_bg": "#ffffff",
        "card": "#ffffff",
        "card_alt": "#f8fafc",
        "border": "#d9e2ea",
        "text": "#17202a",
        "heading": "#101820",
        "muted": "#667786",
        "secondary": "#526372",
        "cyan": "#008db5",
        "teal": "#008f7a",
        "red": "#d93445",
        "yellow": "#a66a00",
        "input_bg": "#ffffff",
        "input_text": "#17202a",
        "hero_start": "#e8f6fb",
        "hero_end": "#ffffff",
        "panel_bg": "#f8fafc",
        "panel_text": "#17202a",
    }


# =============================================================================
# GLOBAL CSS
# =============================================================================

st.markdown(
    f"""
<style>

/* ========================================================================== */
/* GLOBAL                                                                    */
/* ========================================================================== */

html,
body,
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > .main {{
    background: {COLORS["app_bg"]} !important;
}}

.stApp {{
    background:
        radial-gradient(
            circle at 85% 5%,
            rgba(0, 180, 220, 0.07),
            transparent 25%
        ),
        {COLORS["app_bg"]} !important;

    color: {COLORS["text"]} !important;
}}

.main .block-container {{
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}}


/* ========================================================================== */
/* SIDEBAR                                                                   */
/* ========================================================================== */

section[data-testid="stSidebar"] {{
    background: {COLORS["sidebar_bg"]} !important;
    border-right: 1px solid {COLORS["border"]} !important;
}}

section[data-testid="stSidebar"] > div {{
    background: {COLORS["sidebar_bg"]} !important;
}}

section[data-testid="stSidebar"] hr {{
    border-color: {COLORS["border"]} !important;
}}


/* ========================================================================== */
/* TYPOGRAPHY                                                                */
/* ========================================================================== */

h1,
h2,
h3,
h4,
h5,
h6 {{
    color: {COLORS["heading"]} !important;
}}

p {{
    color: {COLORS["secondary"]};
}}

label {{
    color: {COLORS["secondary"]} !important;
}}


/* ========================================================================== */
/* SIDEBAR BRAND                                                             */
/* ========================================================================== */

.brand-title {{
    color: {COLORS["heading"]};
    font-size: 1.35rem;
    font-weight: 850;
    margin-bottom: 5px;
}}

.brand-subtitle {{
    color: {COLORS["muted"]};
    font-size: 0.78rem;
    line-height: 1.5;
}}

.status-pill {{
    display: inline-block;
    padding: 5px 10px;
    border-radius: 999px;
    border: 1px solid {COLORS["teal"]};
    color: {COLORS["teal"]};
    background: rgba(0, 143, 122, 0.08);
    font-size: 0.68rem;
    font-weight: 800;
    letter-spacing: 0.07em;
}}


/* ========================================================================== */
/* HERO                                                                      */
/* ========================================================================== */

.hero-box {{
    background:
        linear-gradient(
            135deg,
            {COLORS["hero_start"]},
            {COLORS["hero_end"]}
        );

    border: 1px solid {COLORS["cyan"]};
    border-radius: 18px;
    padding: 32px;
    margin-bottom: 28px;
}}

.hero-kicker {{
    color: {COLORS["cyan"]};
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    margin-bottom: 8px;
}}

.hero-title {{
    color: {COLORS["heading"]};
    font-size: 2.8rem;
    font-weight: 850;
    line-height: 1.05;
    margin: 0;
}}

.hero-description {{
    color: {COLORS["secondary"]};
    font-size: 1rem;
    line-height: 1.65;
    margin-top: 10px;
}}


/* ========================================================================== */
/* SECTION LABELS                                                            */
/* ========================================================================== */

.section-kicker {{
    color: {COLORS["cyan"]};
    font-size: 0.7rem;
    font-weight: 800;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 4px;
}}

.section-title {{
    color: {COLORS["heading"]};
    font-size: 1.45rem;
    font-weight: 800;
    margin-bottom: 4px;
}}

.muted {{
    color: {COLORS["muted"]};
    font-size: 0.88rem;
}}


/* ========================================================================== */
/* STREAMLIT CONTAINERS                                                      */
/* ========================================================================== */

div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: {COLORS["card"]} !important;
    border: 1px solid {COLORS["border"]} !important;
    border-radius: 14px !important;
}}


/* ========================================================================== */
/* METRIC CARDS                                                             */
/* ========================================================================== */

.metric-card {{
    background: {COLORS["card"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 14px;
    padding: 18px;
    min-height: 112px;
    box-sizing: border-box;
}}

.metric-label {{
    color: {COLORS["muted"]};
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    margin-bottom: 8px;
}}

.metric-value {{
    color: {COLORS["heading"]};
    font-size: 1.5rem;
    font-weight: 850;
    line-height: 1.15;
}}

.metric-sub {{
    color: {COLORS["muted"]};
    font-size: 0.74rem;
    margin-top: 7px;
}}


/* ========================================================================== */
/* SELECTBOX                                                                 */
/* ========================================================================== */

.stSelectbox [data-baseweb="select"] > div {{
    background: {COLORS["input_bg"]} !important;
    color: {COLORS["input_text"]} !important;
    border: 1px solid {COLORS["border"]} !important;
    border-radius: 9px !important;
}}

.stSelectbox [data-baseweb="select"] input {{
    color: {COLORS["input_text"]} !important;
}}

.stSelectbox [data-baseweb="select"] svg {{
    fill: {COLORS["input_text"]} !important;
}}

div[data-baseweb="popover"] {{
    background: {COLORS["card"]} !important;
    border: 1px solid {COLORS["border"]} !important;
}}

div[data-baseweb="popover"] > div {{
    background: {COLORS["card"]} !important;
}}

div[data-baseweb="menu"] {{
    background: {COLORS["card"]} !important;
    border: 1px solid {COLORS["border"]} !important;
}}

div[data-baseweb="menu"] ul {{
    background: {COLORS["card"]} !important;
}}

div[data-baseweb="menu"] li {{
    background: {COLORS["card"]} !important;
    color: {COLORS["input_text"]} !important;
}}

div[data-baseweb="menu"] li:hover {{
    background: {COLORS["card_alt"]} !important;
}}

[role="listbox"] {{
    background: {COLORS["card"]} !important;
}}

[role="option"] {{
    background: {COLORS["card"]} !important;
    color: {COLORS["input_text"]} !important;
}}

[role="option"]:hover {{
    background: {COLORS["card_alt"]} !important;
}}


/* ========================================================================== */
/* SIDEBAR NAVIGATION                                                        */
/* ========================================================================== */

section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    color: {COLORS["secondary"]} !important;
}}

section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
    color: {COLORS["heading"]} !important;
}}

section[data-testid="stSidebar"] div[role="radiogroup"] label div[data-testid="stMarkdownContainer"] {{
    color: {COLORS["secondary"]} !important;
}}

section[data-testid="stSidebar"] div[role="radiogroup"] label span {{
    border-color: {COLORS["muted"]} !important;
}}


/* ========================================================================== */
/* HEADER                                                                    */
/* ========================================================================== */

header[data-testid="stHeader"] {{
    background: {COLORS["sidebar_bg"]} !important;
    border-bottom: 1px solid {COLORS["border"]} !important;
}}

header[data-testid="stHeader"] button {{
    color: {COLORS["secondary"]} !important;
}}


/* ========================================================================== */
/* BUTTONS                                                                   */
/* ========================================================================== */

.stButton > button {{
    background: {COLORS["card"]} !important;
    color: {COLORS["heading"]} !important;
    border: 1px solid {COLORS["border"]} !important;
    border-radius: 9px !important;
    font-weight: 700;
    min-height: 42px;
}}

.stButton > button:hover {{
    background: {COLORS["card_alt"]} !important;
    color: {COLORS["cyan"]} !important;
    border-color: {COLORS["cyan"]} !important;
}}


/* ========================================================================== */
/* TEXT INPUTS                                                               */
/* ========================================================================== */

textarea,
input {{
    background: {COLORS["input_bg"]} !important;
    color: {COLORS["input_text"]} !important;
    border-color: {COLORS["border"]} !important;
    border-radius: 10px !important;
}}

textarea::placeholder,
input::placeholder {{
    color: {COLORS["muted"]} !important;
}}


/* ========================================================================== */
/* THEMED CODE / TECHNICAL PANELS                                            */
/* ========================================================================== */

/*
   IMPORTANT:
   We deliberately do NOT use st.code() for architecture panels.
   Streamlit's native code block can remain dark in Light Mode.
*/

.ss-code-panel {{
    background: {COLORS["panel_bg"]};
    color: {COLORS["panel_text"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 12px;
    padding: 18px 20px;
    font-family:
        "JetBrains Mono",
        "Cascadia Code",
        Consolas,
        monospace;
    font-size: 0.82rem;
    line-height: 1.65;
    white-space: pre-wrap;
    overflow-x: auto;
}}


/* ========================================================================== */
/* VERDICT CARDS                                                             */
/* ========================================================================== */

.verdict-safe {{
    border-left: 4px solid {COLORS["teal"]};
    background: rgba(0, 143, 122, 0.08);
    padding: 22px;
    border-radius: 12px;
}}

.verdict-suspicious {{
    border-left: 4px solid {COLORS["yellow"]};
    background: rgba(166, 106, 0, 0.08);
    padding: 22px;
    border-radius: 12px;
}}

.verdict-smishing {{
    border-left: 4px solid {COLORS["red"]};
    background: rgba(217, 52, 69, 0.08);
    padding: 22px;
    border-radius: 12px;
}}

.verdict-name {{
    color: {COLORS["heading"]};
    font-size: 1.7rem;
    font-weight: 850;
}}

.verdict-meta {{
    color: {COLORS["secondary"]};
    margin-top: 7px;
}}


/* ========================================================================== */
/* EVIDENCE                                                                  */
/* ========================================================================== */

.evidence-item {{
    background: {COLORS["card_alt"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 8px;
    color: {COLORS["text"]};
    font-size: 0.88rem;
}}


/* ========================================================================== */
/* TABS                                                                      */
/* ========================================================================== */

button[data-baseweb="tab"] {{
    color: {COLORS["secondary"]} !important;
}}

button[data-baseweb="tab"][aria-selected="true"] {{
    color: {COLORS["cyan"]} !important;
}}


/* ========================================================================== */
/* NATIVE METRICS                                                            */
/* ========================================================================== */

div[data-testid="stMetric"] label {{
    color: {COLORS["muted"]} !important;
}}

div[data-testid="stMetricValue"] {{
    color: {COLORS["heading"]} !important;
}}


/* ========================================================================== */
/* DATAFRAME                                                                 */
/* ========================================================================== */

div[data-testid="stDataFrame"] {{
    border: 1px solid {COLORS["border"]} !important;
    border-radius: 10px !important;
}}


/* ========================================================================== */
/* ALERTS                                                                    */
/* ========================================================================== */

div[data-testid="stAlert"] {{
    border-radius: 10px !important;
}}


/* ========================================================================== */
/* FOOTER                                                                    */
/* ========================================================================== */

.footer {{
    color: {COLORS["muted"]};
    text-align: center;
    font-size: 0.78rem;
    padding: 18px 0;
}}

</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# UI HELPERS
# =============================================================================

def render_metric_card(
    label: str,
    value: str,
    subtext: str = "",
) -> None:

    render_html(
        f"""
        <div class="metric-card">
            <div class="metric-label">{esc(label)}</div>
            <div class="metric-value">{esc(value)}</div>
            <div class="metric-sub">{esc(subtext)}</div>
        </div>
        """
    )


def render_section(
    kicker: str,
    title: str,
    description: str = "",
) -> None:

    render_html(
        f"""
        <div class="section-kicker">{esc(kicker)}</div>
        <div class="section-title">{esc(title)}</div>
        """
    )

    if description:
        render_html(
            f"""
            <div class="muted">{esc(description)}</div>
            """
        )


def render_code_panel(
    content: str,
    label: str | None = None,
) -> None:

    if label:
        st.markdown(
            f"**{esc(label)}**",
            unsafe_allow_html=True,
        )

    render_html(
        f"""
        <div class="ss-code-panel">{esc(content)}</div>
        """
    )


def render_pipeline() -> None:

    steps = [
        (
            "01",
            "Normalize",
            "Security-aware text normalization",
        ),
        (
            "02",
            "RoBERTa V2",
            "Transformer text classification",
        ),
        (
            "03",
            "Context",
            "Social-engineering signals",
        ),
        (
            "04",
            "URL",
            "URL intelligence",
        ),
        (
            "05",
            "Risk Fusion",
            "Multi-signal assessment",
        ),
        (
            "06",
            "Explain",
            "Evidence + recommendation",
        ),
    ]

    columns = st.columns(6)

    for column, (
        step,
        title,
        detail,
    ) in zip(columns, steps):

        with column:

            with st.container(border=True):

                render_html(
                    f"""
                    <div style="
                        text-align:center;
                        color:{COLORS["cyan"]};
                        font-size:0.68rem;
                        font-weight:800;
                        letter-spacing:0.10em;
                        margin-bottom:8px;
                    ">
                        {esc(step)}
                    </div>
                    """
                )

                render_html(
                    f"""
                    <div style="
                        text-align:center;
                        color:{COLORS["heading"]};
                        font-size:0.92rem;
                        font-weight:750;
                        margin-bottom:7px;
                    ">
                        {esc(title)}
                    </div>
                    """
                )

                render_html(
                    f"""
                    <div style="
                        text-align:center;
                        color:{COLORS["muted"]};
                        font-size:0.72rem;
                        line-height:1.5;
                        min-height:42px;
                    ">
                        {esc(detail)}
                    </div>
                    """
                )


def render_hero(
    kicker: str,
    title: str,
    description: str,
) -> None:

    render_html(
        f"""
        <div class="hero-box">
            <div class="hero-kicker">{esc(kicker)}</div>

            <div class="hero-title">
                {esc(title)}
            </div>

            <div class="hero-description">
                {esc(description)}
            </div>
        </div>
        """
    )


# =============================================================================
# THREAT REPORT
# =============================================================================

def render_threat_report(
    result: dict[str, Any],
) -> None:

    report = get_report(result)
    risk = get_risk(result)
    text = get_text(result)
    social = get_social(result)
    url = get_url(result)

    verdict = str(
        report.get(
            "verdict",
            risk.get(
                "risk_level",
                "UNKNOWN",
            ),
        )
    ).upper()

    risk_score = float(
        report.get(
            "risk_score",
            risk.get(
                "risk_score",
                0,
            ),
        )
        or 0
    )

    confidence = str(
        report.get(
            "confidence",
            risk.get(
                "confidence",
                "UNKNOWN",
            ),
        )
    ).upper()

    if verdict == "SMISHING":
        box_class = "verdict-smishing"

    elif verdict == "SUSPICIOUS":
        box_class = "verdict-suspicious"

    else:
        box_class = "verdict-safe"

    render_html(
        f"""
        <div class="{box_class}">

            <div class="section-kicker">
                THREAT ASSESSMENT
            </div>

            <div class="verdict-name">
                ● {esc(verdict)}
            </div>

            <div class="verdict-meta">
                Risk score:
                <strong>{risk_score * 100:.1f}/100</strong>
                &nbsp; • &nbsp;
                Assessment confidence:
                <strong>{esc(confidence)}</strong>
            </div>

        </div>
        """
    )

    st.write("")

    text_score = float(
        text.get(
            "smishing_score",
            0,
        )
        or 0
    )

    social_score = float(
        social.get(
            "risk_score",
            0,
        )
        or 0
    )

    url_score = float(
        url.get(
            "risk_score",
            0,
        )
        or 0
    )

    preprocessing = result.get(
        "preprocessing",
        {},
    ) or {}

    obfuscation = bool(
        preprocessing.get(
            "obfuscation_detected",
            False,
        )
    )

    cols = st.columns(4)

    with cols[0]:

        render_metric_card(
            "RoBERTa V2",
            probability(text_score),
            "Smishing probability",
        )

    with cols[1]:

        render_metric_card(
            "Social Engineering",
            probability(social_score),
            "Contextual risk",
        )

    with cols[2]:

        render_metric_card(
            "URL Intelligence",
            probability(url_score),
            "URL risk",
        )

    with cols[3]:

        render_metric_card(
            "Obfuscation",
            "DETECTED" if obfuscation else "NONE",
            "Security-aware normalization",
        )

    st.write("")

    left, right = st.columns([1.15, 0.85])

    with left:

        with st.container(border=True):

            st.markdown("### Evidence")

            reasons = report.get(
                "reasons",
                [],
            ) or []

            evidence = report.get(
                "evidence",
                [],
            ) or []

            if reasons:

                for reason in reasons:

                    render_html(
                        f"""
                        <div class="evidence-item">
                            • {esc(reason)}
                        </div>
                        """
                    )

            if evidence:

                for item in evidence:

                    render_html(
                        f"""
                        <div class="evidence-item">
                            • {esc(item)}
                        </div>
                        """
                    )

            if not reasons and not evidence:
                st.caption(
                    "No additional evidence returned."
                )

    with right:

        with st.container(border=True):

            st.markdown("### Recommendation")

            recommendation = report.get(
                "recommendation",
                "Review the message carefully before taking action.",
            )

            if verdict == "SMISHING":

                st.error(recommendation)

            elif verdict == "SUSPICIOUS":

                st.warning(recommendation)

            else:

                st.success(recommendation)

    st.write("")

    with st.container(border=True):

        st.markdown("### Detector Summary")

        summary = pd.DataFrame(
            [
                {
                    "Detector": "RoBERTa V2",
                    "Result": str(
                        text.get(
                            "predicted_label",
                            "unknown",
                        )
                    ).upper(),
                    "Score": probability(
                        text_score
                    ),
                },
                {
                    "Detector": "Social Engineering",
                    "Result": (
                        "HIGH"
                        if social_score >= 0.7
                        else (
                            "MEDIUM"
                            if social_score >= 0.4
                            else "LOW"
                        )
                    ),
                    "Score": probability(
                        social_score
                    ),
                },
                {
                    "Detector": "URL Intelligence",
                    "Result": (
                        "HIGH"
                        if url_score >= 0.7
                        else (
                            "MEDIUM"
                            if url_score >= 0.4
                            else "LOW"
                        )
                    ),
                    "Score": probability(
                        url_score
                    ),
                },
                {
                    "Detector": "Obfuscation",
                    "Result": (
                        "DETECTED"
                        if obfuscation
                        else "NOT DETECTED"
                    ),
                    "Score": (
                        "100%"
                        if obfuscation
                        else "0%"
                    ),
                },
            ]
        )

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True,
        )


# =============================================================================
# CONFUSION MATRIX
# =============================================================================

def render_confusion_matrix(
    metrics: dict[str, Any],
) -> None:

    tn = int(metrics["tn"])
    fp = int(metrics["fp"])
    fn = int(metrics["fn"])
    tp = int(metrics["tp"])

    matrix = np.array(
        [
            [tn, fp],
            [fn, tp],
        ],
        dtype=float,
    )

    row_totals = matrix.sum(
        axis=1,
        keepdims=True,
    )

    normalized = np.divide(
        matrix,
        row_totals,
        out=np.zeros_like(matrix),
        where=row_totals != 0,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "🔥 Confusion Matrix",
            "📊 Normalized Heatmap",
            "📋 Raw Counts",
        ]
    )

    with tab1:

        fig, ax = plt.subplots(
            figsize=(7, 5.5)
        )

        image = ax.imshow(
            matrix,
            interpolation="nearest",
        )

        ax.set_title(
            "RoBERTa V2 — Held-Out Test Confusion Matrix",
            fontweight="bold",
            fontsize=13,
        )

        ax.set_xlabel(
            "Predicted Label"
        )

        ax.set_ylabel(
            "Actual Label"
        )

        ax.set_xticks([0, 1])

        ax.set_xticklabels(
            [
                "Legitimate",
                "Smishing",
            ]
        )

        ax.set_yticks([0, 1])

        ax.set_yticklabels(
            [
                "Legitimate",
                "Smishing",
            ]
        )

        threshold = matrix.max() / 2

        for row in range(2):

            for col in range(2):

                value = int(
                    matrix[row, col]
                )

                ax.text(
                    col,
                    row,
                    f"{value:,}",
                    ha="center",
                    va="center",
                    fontsize=18,
                    fontweight="bold",
                    color=(
                        "white"
                        if value > threshold
                        else "black"
                    ),
                )

        fig.colorbar(
            image,
            ax=ax,
            fraction=0.046,
            pad=0.04,
        )

        fig.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True,
        )

        plt.close(fig)

    with tab2:

        fig, ax = plt.subplots(
            figsize=(7, 5.5)
        )

        image = ax.imshow(
            normalized,
            interpolation="nearest",
        )

        ax.set_title(
            "Row-Normalized Confusion Matrix",
            fontweight="bold",
            fontsize=13,
        )

        ax.set_xlabel(
            "Predicted Label"
        )

        ax.set_ylabel(
            "Actual Label"
        )

        ax.set_xticks([0, 1])

        ax.set_xticklabels(
            [
                "Legitimate",
                "Smishing",
            ]
        )

        ax.set_yticks([0, 1])

        ax.set_yticklabels(
            [
                "Legitimate",
                "Smishing",
            ]
        )

        threshold = normalized.max() / 2

        for row in range(2):

            for col in range(2):

                value = normalized[
                    row,
                    col,
                ]

                ax.text(
                    col,
                    row,
                    f"{value * 100:.2f}%",
                    ha="center",
                    va="center",
                    fontsize=17,
                    fontweight="bold",
                    color=(
                        "white"
                        if value > threshold
                        else "black"
                    ),
                )

        fig.colorbar(
            image,
            ax=ax,
            fraction=0.046,
            pad=0.04,
        )

        fig.tight_layout()

        st.pyplot(
            fig,
            use_container_width=True,
        )

        plt.close(fig)

    with tab3:

        raw = pd.DataFrame(
            {
                "Predicted Legitimate": [
                    tn,
                    fn,
                ],
                "Predicted Smishing": [
                    fp,
                    tp,
                ],
            },
            index=[
                "Actual Legitimate",
                "Actual Smishing",
            ],
        )

        st.dataframe(
            raw,
            use_container_width=True,
        )

        st.caption(
            "Rows represent actual labels. Columns represent predicted labels."
        )


# =============================================================================
# SIDEBAR
# =============================================================================

with st.sidebar:

    render_html(
        """
        <div class="brand-title">
            🛡️ SmishSentinel
        </div>

        <div class="brand-subtitle">
            AI-powered smishing detection and contextual threat analysis
        </div>

        <br>

        <span class="status-pill">
            ● LOCAL ANALYSIS
        </span>
        """
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Message Analyzer",
            "Conversation Analyzer",
            "Threat Intelligence",
            "Research Dashboard",
            "About",
        ],
        label_visibility="collapsed",
    )

    st.divider()

    st.markdown("### 🎨 Theme")

    if selected_theme == "Dark":

        st.caption(
            "🌙 Dark security console"
        )

    else:

        st.caption(
            "☀️ Light research dashboard"
        )

    st.divider()

    st.markdown("### Detection Stack")

    st.caption("RoBERTa V2 text classifier")
    st.caption("Social-engineering analysis")
    st.caption("URL intelligence")
    st.caption("Obfuscation detection")
    st.caption("Risk fusion")
    st.caption("Explainable threat report")

    st.divider()

    st.caption(
        "SmishSentinel • Semester 5 Research Prototype"
    )


# =============================================================================
# OVERVIEW
# =============================================================================

if page == "Overview":

    render_hero(
        "AI SECURITY RESEARCH PLATFORM",
        "SmishSentinel",
        (
            "Explainable, context-aware AI defense against SMS phishing, "
            "social engineering, malicious URLs and obfuscated messages."
        ),
    )

    metrics = get_final_metrics()

    render_section(
        "Validated Model",
        "RoBERTa V2 — Held-Out Test",
        (
            "Final text-classification evaluation on the untouched "
            "SmishSentinel test split."
        ),
    )

    st.write("")

    metric_columns = st.columns(6)

    overview_metrics = [
        (
            "Accuracy",
            percentage(
                metrics["accuracy"],
                4,
            ),
        ),
        (
            "Precision",
            percentage(
                metrics["precision"],
                4,
            ),
        ),
        (
            "Recall",
            percentage(
                metrics["recall"],
                4,
            ),
        ),
        (
            "F1 Score",
            percentage(
                metrics["f1"],
                4,
            ),
        ),
        (
            "Specificity",
            percentage(
                metrics["specificity"],
                4,
            ),
        ),
        (
            "ROC-AUC",
            number(
                metrics["roc_auc"],
                6,
            ),
        ),
    ]

    for col, (
        label,
        value,
    ) in zip(
        metric_columns,
        overview_metrics,
    ):

        with col:

            render_metric_card(
                label,
                value,
            )

    st.write("")

    render_section(
        "Detection Pipeline",
        "How SmishSentinel analyzes a message",
        (
            "The production workflow combines the primary transformer "
            "detector with supporting security signals."
        ),
    )

    st.write("")

    render_pipeline()

    st.write("")

    left, right = st.columns(
        [1.2, 0.8]
    )

    with left:

        with st.container(border=True):

            st.markdown(
                "### What makes SmishSentinel different?"
            )

            features = [
                (
                    "Transformer-based detection",
                    "RoBERTa V2 is the primary text classifier.",
                ),
                (
                    "Zero-link detection",
                    "Social-engineering analysis targets attacks that do not require URLs.",
                ),
                (
                    "URL intelligence",
                    "URLs are independently inspected for structural risk indicators.",
                ),
                (
                    "Explainable output",
                    "The system provides evidence and recommendations instead of only a label.",
                ),
                (
                    "Research evaluation",
                    "Held-out, targeted and contrastive evaluations are kept separate.",
                ),
            ]

            for title, detail in features:

                st.markdown(
                    f"**{title}**"
                )

                st.caption(
                    detail
                )

    with right:

        with st.container(border=True):

            st.markdown(
                "### Final Test Snapshot"
            )

            st.metric(
                "Test messages",
                f"{int(metrics['test_samples']):,}",
            )

            st.metric(
                "False positives",
                str(
                    int(metrics["fp"])
                ),
            )

            st.metric(
                "False negatives",
                str(
                    int(metrics["fn"])
                ),
            )

            st.metric(
                "True positives",
                str(
                    int(metrics["tp"])
                ),
            )

    st.write("")

    with st.container(border=True):

        st.markdown(
            "### Research note"
        )

        st.info(
            "The 99.4164% result is the held-out performance of "
            "RoBERTa V2 on the constructed SmishSentinel evaluation "
            "distribution. It should not be presented as universal "
            "real-world smishing detection accuracy."
        )


# =============================================================================
# MESSAGE ANALYZER
# =============================================================================

elif page == "Message Analyzer":

    render_section(
        "Live Analysis",
        "Analyze a suspicious message",
        (
            "Run the complete SmishSentinel pipeline and inspect "
            "the evidence behind the result."
        ),
    )

    st.write("")

    examples = {
        "Custom message": "",

        "Zero-link family scam": (
            "Hi Dad, I damaged my phone. "
            "This is my new number. "
            "Please WhatsApp me ASAP."
        ),

        "Bank verification scam": (
            "URGENT! Your bank account has been locked. "
            "Verify your account immediately at "
            "https://secure-account.xyz/verify/login"
        ),

        "Legitimate security notification": (
            "Your password was changed successfully. "
            "No further action is required."
        ),

        "Legitimate delivery notification": (
            "Your package will arrive tomorrow between 2 PM and 5 PM."
        ),

        "Normal conversation": (
            "Good morning, how are you?"
        ),

        "Obfuscated message": (
            "URGENT! Your acc0unt is locked. "
            "Ver1fy your l0gin immediately."
        ),
    }

    selected_example = st.selectbox(
        "Demo / Example",
        list(examples.keys()),
    )

    message = st.text_area(
        "SMS message",
        value=examples[selected_example],
        height=170,
        placeholder="Paste the suspicious SMS here...",
    )

    run_analysis = st.button(
        "ANALYZE MESSAGE",
        type="primary",
    )

    if run_analysis:

        if not ANALYZER_AVAILABLE:

            st.error(
                "The analyzer could not be imported."
            )

            render_code_panel(
                ANALYZER_ERROR,
                "Analyzer error",
            )

        elif not message.strip():

            st.warning(
                "Enter a message before running the analysis."
            )

        else:

            with st.spinner(
                "Running SmishSentinel analysis..."
            ):

                try:

                    result = analyze_message(
                        message.strip()
                    )

                    st.success(
                        "Analysis completed."
                    )

                    st.write("")

                    render_threat_report(
                        result
                    )

                except Exception as exc:

                    st.error(
                        "Analysis failed."
                    )

                    st.exception(
                        exc
                    )

    else:

        with st.container(border=True):

            st.markdown(
                "### Detection Stack"
            )

            cols = st.columns(5)

            stack = [
                (
                    "AI",
                    "RoBERTa V2",
                ),
                (
                    "CTX",
                    "Social Engineering",
                ),
                (
                    "URL",
                    "URL Intelligence",
                ),
                (
                    "OBF",
                    "Obfuscation",
                ),
                (
                    "XAI",
                    "Explainable Results",
                ),
            ]

            for col, (
                short,
                name,
            ) in zip(
                cols,
                stack,
            ):

                with col:

                    st.markdown(
                        f"**{short}**"
                    )

                    st.caption(
                        name
                    )


# =============================================================================
# CONVERSATION ANALYZER
# =============================================================================

elif page == "Conversation Analyzer":

    render_section(
        "Multi-Message Investigation",
        "Conversation Analyzer",
        (
            "Analyze a sequence of messages independently and inspect "
            "how risk changes across the conversation."
        ),
    )

    st.write("")

    demo_conversation = (
        "Hi son\n"
        "I lost my phone\n"
        "This is my new number\n"
        "Please WhatsApp me ASAP\n"
        "Can you send me ₹10,000?"
    )

    conversation = st.text_area(
        "Conversation",
        value=demo_conversation,
        height=240,
        help="Enter one message per line.",
    )

    run_conversation = st.button(
        "ANALYZE CONVERSATION",
        type="primary",
    )

    if run_conversation:

        if not ANALYZER_AVAILABLE:

            st.error(
                "Analyzer unavailable."
            )

            render_code_panel(
                ANALYZER_ERROR,
                "Analyzer error",
            )

        else:

            messages = [
                line.strip()
                for line in conversation.splitlines()
                if line.strip()
            ]

            if not messages:

                st.warning(
                    "Enter at least one message."
                )

            else:

                results = []

                with st.spinner(
                    "Analyzing conversation..."
                ):

                    for index, message_text in enumerate(
                        messages,
                        start=1,
                    ):

                        try:

                            result = analyze_message(
                                message_text
                            )

                            report = get_report(
                                result
                            )

                            risk = get_risk(
                                result
                            )

                            verdict = str(
                                report.get(
                                    "verdict",
                                    risk.get(
                                        "risk_level",
                                        "UNKNOWN",
                                    ),
                                )
                            ).upper()

                            risk_score = float(
                                report.get(
                                    "risk_score",
                                    risk.get(
                                        "risk_score",
                                        0,
                                    ),
                                )
                                or 0
                            )

                            results.append(
                                {
                                    "Message": f"#{index}",
                                    "Text": message_text,
                                    "Verdict": verdict,
                                    "Risk": risk_score,
                                }
                            )

                        except Exception as exc:

                            results.append(
                                {
                                    "Message": f"#{index}",
                                    "Text": message_text,
                                    "Verdict": "ERROR",
                                    "Risk": 0,
                                    "Error": str(exc),
                                }
                            )

                dataframe = pd.DataFrame(
                    results
                )

                st.write("")

                total = len(
                    dataframe
                )

                smishing_count = int(
                    (
                        dataframe["Verdict"]
                        == "SMISHING"
                    ).sum()
                )

                suspicious_count = int(
                    (
                        dataframe["Verdict"]
                        == "SUSPICIOUS"
                    ).sum()
                )

                peak_risk = float(
                    dataframe["Risk"].max()
                )

                if smishing_count > 0:

                    overall = "SMISHING"

                elif suspicious_count > 0:

                    overall = "SUSPICIOUS"

                else:

                    overall = "SAFE"

                cols = st.columns(4)

                with cols[0]:

                    render_metric_card(
                        "Messages",
                        str(total),
                    )

                with cols[1]:

                    render_metric_card(
                        "Smishing",
                        str(smishing_count),
                    )

                with cols[2]:

                    render_metric_card(
                        "Suspicious",
                        str(suspicious_count),
                    )

                with cols[3]:

                    render_metric_card(
                        "Peak Risk",
                        f"{peak_risk * 100:.1f}/100",
                    )

                st.write("")

                if overall == "SMISHING":

                    st.error(
                        f"Overall conversation assessment: {overall}"
                    )

                elif overall == "SUSPICIOUS":

                    st.warning(
                        f"Overall conversation assessment: {overall}"
                    )

                else:

                    st.success(
                        f"Overall conversation assessment: {overall}"
                    )

                display = dataframe.copy()

                display["Risk"] = (
                    display["Risk"]
                    .apply(
                        lambda value:
                        f"{value * 100:.1f}%"
                    )
                )

                st.dataframe(
                    display,
                    use_container_width=True,
                    hide_index=True,
                )

                st.info(
                    "Research note: each message is evaluated independently "
                    "through the current SmishSentinel analyzer. This page "
                    "does not claim sequence-level conversational ML."
                )

    else:

        with st.container(border=True):

            st.markdown(
                "### Why conversation analysis matters"
            )

            st.write(
                "Modern social-engineering attacks can escalate over "
                "multiple messages by establishing familiarity, creating "
                "urgency, introducing a new device or number, and finally "
                "requesting money or sensitive information."
            )

            st.write(
                "The current implementation evaluates messages independently "
                "while exposing contextual signals that can support future "
                "sequence-level modeling."
            )


# =============================================================================
# THREAT INTELLIGENCE
# =============================================================================

elif page == "Threat Intelligence":

    render_section(
        "Security Signals",
        "Threat Intelligence",
        (
            "Inspect URL, social-engineering and obfuscation indicators "
            "extracted by the analyzer."
        ),
    )

    st.write("")

    threat_message = st.text_area(
        "Message for threat-intelligence inspection",
        value=(
            "URGENT! Your bank account has been suspended. "
            "Verify immediately at "
            "https://secure-bank.com/login"
        ),
        height=160,
    )

    run_intelligence = st.button(
        "INSPECT INDICATORS",
        type="primary",
    )

    if run_intelligence:

        if not ANALYZER_AVAILABLE:

            st.error(
                "Analyzer unavailable."
            )

            render_code_panel(
                ANALYZER_ERROR,
                "Analyzer error",
            )

        elif not threat_message.strip():

            st.warning(
                "Enter a message."
            )

        else:

            with st.spinner(
                "Inspecting security indicators..."
            ):

                try:

                    result = analyze_message(
                        threat_message.strip()
                    )

                    preprocessing = result.get(
                        "preprocessing",
                        {},
                    ) or {}

                    social = get_social(
                        result
                    )

                    url = get_url(
                        result
                    )

                    text = get_text(
                        result
                    )

                    tab1, tab2, tab3, tab4 = st.tabs(
                        [
                            "Message",
                            "URL Intelligence",
                            "Social Engineering",
                            "Obfuscation",
                        ]
                    )

                    with tab1:

                        with st.container(border=True):

                            st.markdown(
                                "### Normalized Message"
                            )

                            render_code_panel(
                                preprocessing.get(
                                    "normalized_text",
                                    threat_message,
                                )
                            )

                            st.markdown(
                                "### Model Result"
                            )

                            st.write(
                                "Prediction: "
                                f"**{str(text.get('predicted_label', 'unknown')).upper()}**"
                            )

                            st.write(
                                "Smishing probability: "
                                f"**{probability(text.get('smishing_score', 0))}**"
                            )

                    with tab2:

                        urls = list(
                            preprocessing.get(
                                "urls",
                                [],
                            )
                            or []
                        )

                        reconstructed = list(
                            preprocessing.get(
                                "reconstructed_urls",
                                [],
                            )
                            or []
                        )

                        all_urls = list(
                            dict.fromkeys(
                                urls
                                + reconstructed
                            )
                        )

                        st.markdown(
                            f"### URLs detected: {len(all_urls)}"
                        )

                        if not all_urls:

                            st.success(
                                "No URL detected in the message."
                            )

                        else:

                            for detected_url in all_urls:

                                render_code_panel(
                                    detected_url
                                )

                        url_score = float(
                            url.get(
                                "risk_score",
                                0,
                            )
                            or 0
                        )

                        st.metric(
                            "Aggregate URL Risk",
                            probability(
                                url_score
                            ),
                        )

                    with tab3:

                        social_score = float(
                            social.get(
                                "risk_score",
                                0,
                            )
                            or 0
                        )

                        st.metric(
                            "Social Engineering Risk",
                            probability(
                                social_score
                            ),
                        )

                        signals = social.get(
                            "signals",
                            [],
                        ) or []

                        if signals:

                            st.markdown(
                                "### Detected Signals"
                            )

                            for signal in signals:

                                render_html(
                                    f"""
                                    <div class="evidence-item">
                                        • {esc(signal)}
                                    </div>
                                    """
                                )

                        else:

                            st.success(
                                "No strong social-engineering signals detected."
                            )

                    with tab4:

                        detected = bool(
                            preprocessing.get(
                                "obfuscation_detected",
                                False,
                            )
                        )

                        if detected:

                            st.error(
                                "Obfuscation indicators detected."
                            )

                        else:

                            st.success(
                                "No obfuscation indicators detected."
                            )

                        st.write(
                            "The preprocessing layer checks for "
                            "security-relevant transformations such as "
                            "defanged URLs, zero-width characters and leetspeak."
                        )

                except Exception as exc:

                    st.error(
                        "Threat-intelligence inspection failed."
                    )

                    st.exception(
                        exc
                    )

    else:

        with st.container(border=True):

            st.markdown(
                "### Available intelligence layers"
            )

            cols = st.columns(3)

            with cols[0]:

                st.markdown(
                    "**URL Intelligence**"
                )

                st.caption(
                    "Checks extracted and reconstructed URLs for structural risk indicators."
                )

            with cols[1]:

                st.markdown(
                    "**Social Engineering**"
                )

                st.caption(
                    "Looks for urgency, family impersonation, device changes and requests for help."
                )

            with cols[2]:

                st.markdown(
                    "**Obfuscation**"
                )

                st.caption(
                    "Detects common attempts to hide URLs or manipulate message text."
                )


# =============================================================================
# RESEARCH DASHBOARD
# =============================================================================

elif page == "Research Dashboard":

    render_section(
        "Experimental Evaluation",
        "Research Dashboard",
        (
            "Authoritative held-out results and research experiments "
            "for SmishSentinel."
        ),
    )

    st.write("")

    metrics = get_final_metrics()

    # -------------------------------------------------------------------------
    # FINAL MODEL
    # -------------------------------------------------------------------------

    with st.container(border=True):

        st.markdown(
            "## Final Model — RoBERTa V2"
        )

        st.caption(
            "Primary text detector used by the current application."
        )

        st.write("")

        cols = st.columns(6)

        cards = [
            (
                "Accuracy",
                percentage(
                    metrics["accuracy"],
                    4,
                ),
            ),
            (
                "Precision",
                percentage(
                    metrics["precision"],
                    4,
                ),
            ),
            (
                "Recall",
                percentage(
                    metrics["recall"],
                    4,
                ),
            ),
            (
                "F1 Score",
                percentage(
                    metrics["f1"],
                    4,
                ),
            ),
            (
                "Specificity",
                percentage(
                    metrics["specificity"],
                    4,
                ),
            ),
            (
                "ROC-AUC",
                number(
                    metrics["roc_auc"],
                    6,
                ),
            ),
        ]

        for col, (
            label,
            value,
        ) in zip(
            cols,
            cards,
        ):

            with col:

                render_metric_card(
                    label,
                    value,
                )

        st.write("")

        cols = st.columns(4)

        with cols[0]:

            render_metric_card(
                "Test Samples",
                f"{int(metrics['test_samples']):,}",
            )

        with cols[1]:

            render_metric_card(
                "True Negatives",
                str(int(metrics["tn"])),
            )

        with cols[2]:

            render_metric_card(
                "False Positives",
                str(int(metrics["fp"])),
            )

        with cols[3]:

            render_metric_card(
                "False Negatives",
                str(int(metrics["fn"])),
            )

    st.write("")

    # -------------------------------------------------------------------------
    # CONFUSION MATRIX
    # -------------------------------------------------------------------------

    render_section(
        "Held-Out Test",
        "Confusion Matrix Heatmaps",
        (
            "RoBERTa V2 predictions on the untouched 4,455-message test set."
        ),
    )

    st.write("")

    left, right = st.columns(
        [1.2, 0.8]
    )

    with left:

        render_confusion_matrix(
            metrics
        )

    with right:

        with st.container(border=True):

            st.markdown(
                "### Test Set"
            )

            st.write(
                "**Legitimate:** 661"
            )

            st.write(
                "**Smishing:** 3,794"
            )

            st.write(
                f"**True negatives:** {int(metrics['tn'])}"
            )

            st.write(
                f"**False positives:** {int(metrics['fp'])}"
            )

            st.write(
                f"**False negatives:** {int(metrics['fn'])}"
            )

            st.write(
                f"**True positives:** {int(metrics['tp'])}"
            )

            st.divider()

            st.markdown(
                "**Interpretation:** The final model produced "
                "6 false positives and 20 false negatives on "
                "the held-out test set."
            )

    st.write("")

    # -------------------------------------------------------------------------
    # MODEL DIAGNOSTICS
    # -------------------------------------------------------------------------

    render_section(
        "Model Diagnostics",
        "Probability and Ranking Analysis",
        (
            "Additional evaluation figures generated from final "
            "RoBERTa V2 predictions."
        ),
    )

    st.write("")

    roc_col, pr_col = st.columns(2)

    roc_figure = (
        FIGURES_DIR
        / "roberta_v2_final_test_roc_curve.png"
    )

    pr_figure = (
        FIGURES_DIR
        / "roberta_v2_final_test_pr_curve.png"
    )

    with roc_col:

        if roc_figure.exists():

            st.image(
                str(roc_figure),
                caption=(
                    "ROC Curve — AUC "
                    f"{number(metrics['roc_auc'], 6)}"
                ),
                use_container_width=True,
            )

        else:

            st.info(
                "ROC figure not found in results/figures."
            )

    with pr_col:

        if pr_figure.exists():

            st.image(
                str(pr_figure),
                caption=(
                    "Precision–Recall Curve — AP "
                    f"{number(metrics['average_precision'], 6)}"
                ),
                use_container_width=True,
            )

        else:

            st.info(
                "Precision–Recall figure not found in results/figures."
            )

    probability_figure = (
        FIGURES_DIR
        / "roberta_v2_probability_distribution.png"
    )

    if probability_figure.exists():

        st.write("")

        with st.container(border=True):

            st.markdown(
                "### Probability Distribution"
            )

            st.image(
                str(probability_figure),
                use_container_width=True,
            )

    # -------------------------------------------------------------------------
    # MODEL COMPARISON
    # -------------------------------------------------------------------------

    st.write("")

    render_section(
        "Model Comparison",
        "Baseline vs Transformer Models",
        "Comparison on the final evaluation distribution.",
    )

    st.write("")

    comparison = load_csv(
        METRICS_DIR
        / "research_model_comparison.csv"
    )

    if not comparison.empty:

        display_comparison = comparison.copy()

        for column in [
            "accuracy",
            "precision",
            "recall",
            "f1",
            "specificity",
        ]:

            if column in display_comparison.columns:

                display_comparison[column] = (
                    display_comparison[column]
                    .apply(
                        lambda value:
                        percentage(
                            value,
                            2,
                        )
                    )
                )

        st.dataframe(
            display_comparison,
            use_container_width=True,
            hide_index=True,
        )

    else:

        fallback = pd.DataFrame(
            [
                {
                    "Model": "RoBERTa V2",
                    "Accuracy": "99.42%",
                    "Precision": "99.84%",
                    "Recall": "99.47%",
                    "F1": "99.66%",
                    "Specificity": "99.09%",
                },
                {
                    "Model": "DistilBERT",
                    "Accuracy": "99.30%",
                    "Precision": "99.66%",
                    "Recall": "99.53%",
                    "F1": "99.59%",
                    "Specificity": "98.64%",
                },
                {
                    "Model": "TF-IDF + Linear SVM",
                    "Accuracy": "98.27%",
                    "Precision": "99.42%",
                    "Recall": "98.55%",
                    "F1": "98.98%",
                    "Specificity": "98.64%",
                },
            ]
        )

        st.dataframe(
            fallback,
            use_container_width=True,
            hide_index=True,
        )

    comparison_figure = (
        FIGURES_DIR
        / "model_comparison_metrics.png"
    )

    if comparison_figure.exists():

        st.image(
            str(comparison_figure),
            use_container_width=True,
        )

    # -------------------------------------------------------------------------
    # ERROR ANALYSIS
    # -------------------------------------------------------------------------

    st.write("")

    render_section(
        "Failure Analysis",
        "RoBERTa V2 Held-Out Errors",
        "Categorization of the 26 held-out test errors.",
    )

    st.write("")

    error_summary = load_json(
        METRICS_DIR
        / "research_roberta_v2_error_summary.json"
    )

    cols = st.columns(3)

    with cols[0]:

        render_metric_card(
            "Total Errors",
            str(
                error_summary.get(
                    "total_errors",
                    26,
                )
            ),
        )

    with cols[1]:

        render_metric_card(
            "False Positives",
            str(
                error_summary.get(
                    "false_positives",
                    6,
                )
            ),
        )

    with cols[2]:

        render_metric_card(
            "False Negatives",
            str(
                error_summary.get(
                    "false_negatives",
                    20,
                )
            ),
        )

    error_categories = load_csv(
        METRICS_DIR
        / "research_roberta_v2_error_categories.csv"
    )

    if not error_categories.empty:

        st.write("")

        st.dataframe(
            error_categories,
            use_container_width=True,
            hide_index=True,
        )

    # -------------------------------------------------------------------------
    # ROBUSTNESS EXPERIMENTS
    # -------------------------------------------------------------------------

    st.write("")

    render_section(
        "Robustness Experiments",
        "Targeted & Contrastive Challenges",
        (
            "Independent challenge sets designed to probe "
            "identified failure modes."
        ),
    )

    st.write("")

    cols = st.columns(2)

    with cols[0]:

        with st.container(border=True):

            st.markdown(
                "### Targeted Challenge"
            )

            st.metric(
                "V1 Accuracy",
                "53.33%",
            )

            st.metric(
                "V2 Accuracy",
                "93.33%",
            )

            st.metric(
                "V1 False Positives",
                "19",
            )

            st.metric(
                "V2 False Positives",
                "3",
            )

            st.metric(
                "V2 False Negatives",
                "0",
            )

            st.caption(
                "45 independently constructed, leakage-audited cases."
            )

    with cols[1]:

        with st.container(border=True):

            st.markdown(
                "### Contrastive Intent Challenge"
            )

            st.metric(
                "V1 Accuracy",
                "60.00%",
            )

            st.metric(
                "V2 Accuracy",
                "96.67%",
            )

            st.metric(
                "V1 Specificity",
                "20.00%",
            )

            st.metric(
                "V2 Specificity",
                "93.33%",
            )

            st.metric(
                "Pair Consistency",
                "14 / 15",
            )

            st.caption(
                "30 messages arranged as 15 matched legitimate/smishing pairs."
            )

    st.write("")

    st.warning(
        "Targeted and contrastive challenge results are reported separately "
        "from the random held-out benchmark."
    )

    # -------------------------------------------------------------------------
    # RESEARCH INTERPRETATION
    # -------------------------------------------------------------------------

    st.write("")

    render_section(
        "Research Interpretation",
        "What the experiments show",
        (
            "The experiments are deliberately separated to avoid "
            "overstating benchmark results."
        ),
    )

    st.write("")

    notes = [
        (
            "RoBERTa V2 remains the authoritative model.",
            (
                "The V2 model achieved 99.4164% accuracy and 99.6567% "
                "F1 on the untouched held-out test set."
            ),
        ),
        (
            "Counterexample augmentation helped targeted robustness.",
            (
                "The targeted challenge improved from 53.33% to "
                "93.33% accuracy."
            ),
        ),
        (
            "Contrastive evaluation improved substantially.",
            (
                "The model improved from 60.00% to 96.67% accuracy "
                "and from 20.00% to 93.33% specificity."
            ),
        ),
        (
            "More augmentation is not automatically better.",
            (
                "The V3 ablation slightly degraded the pristine "
                "held-out test result, so V2 remains frozen."
            ),
        ),
        (
            "Auxiliary detectors are supporting evidence.",
            (
                "Context, URL and obfuscation detectors are not being "
                "presented as independently validated replacements "
                "for the primary classifier."
            ),
        ),
    ]

    for title, detail in notes:

        st.markdown(
            f"**{title}**"
        )

        st.caption(
            detail
        )

    st.write("")

    with st.container(border=True):

        st.markdown(
            "### Evaluation Caveat"
        )

        st.info(
            "The benchmark represents the constructed SmishSentinel "
            "evaluation distribution. It should not be interpreted "
            "as universal real-world detection accuracy."
        )


# =============================================================================
# ABOUT
# =============================================================================

elif page == "About":

    render_hero(
        "RESEARCH PROJECT",
        "SmishSentinel",
        (
            "An explainable multi-layer AI framework for "
            "context-aware smishing detection."
        ),
    )

    with st.container(border=True):

        st.markdown(
            "## Project Overview"
        )

        st.write(
            "SmishSentinel is a cybersecurity research and prototype "
            "system designed to detect SMS phishing and social-engineering attacks."
        )

        st.write(
            "The implementation combines a transformer-based text "
            "classifier with contextual security analysis, URL intelligence, "
            "obfuscation detection, risk fusion and an explainable threat report."
        )

    st.write("")

    with st.container(border=True):

        st.markdown(
            "## Architecture"
        )

        architecture = """
SMS / MMS / RCS
      │
      ▼
Security-aware normalization
      │
      ├─────────────────────────┐
      ▼                         ▼
RoBERTa V2               Context analysis
text detector            social engineering
      │                         │
      │                         ▼
      │                  URL intelligence
      │                         │
      └─────────────┬───────────┘
                    ▼
               Risk Fusion
                    │
                    ▼
             Explainable Report
                    │
                    ▼
         SAFE / SUSPICIOUS / SMISHING
"""

        render_code_panel(
            architecture.strip()
        )

    st.write("")

    with st.container(border=True):

        st.markdown(
            "## Detection Components"
        )

        architecture_df = pd.DataFrame(
            [
                {
                    "Component": "Preprocessing",
                    "Role": (
                        "Security-aware normalization and "
                        "obfuscation detection"
                    ),
                },
                {
                    "Component": "RoBERTa V2",
                    "Role": "Primary SMS text classification",
                },
                {
                    "Component": "Social Engineering",
                    "Role": (
                        "Contextual signals for zero-link attacks"
                    ),
                },
                {
                    "Component": "URL Intelligence",
                    "Role": "Structural URL risk analysis",
                },
                {
                    "Component": "Risk Fusion",
                    "Role": (
                        "Combines detector signals into final risk"
                    ),
                },
                {
                    "Component": "Explainability",
                    "Role": (
                        "Evidence, confidence and recommendation"
                    ),
                },
            ]
        )

        st.dataframe(
            architecture_df,
            use_container_width=True,
            hide_index=True,
        )

    st.write("")

    with st.container(border=True):

        st.markdown(
            "## Final Model"
        )

        st.write(
            "**RoBERTa V2** is the authoritative final text model."
        )

        st.write(
            "Counterexample augmentation was used to address "
            "identified false-positive and false-negative patterns."
        )

        st.write(
            "The original held-out test set remained untouched "
            "during augmentation and final evaluation."
        )

    st.write("")

    with st.container(border=True):

        st.markdown(
            "## Final Research Results"
        )

        final_metrics = get_final_metrics()

        results = pd.DataFrame(
            [
                {
                    "Metric": "Accuracy",
                    "Result": percentage(
                        final_metrics["accuracy"],
                        4,
                    ),
                },
                {
                    "Metric": "Precision",
                    "Result": percentage(
                        final_metrics["precision"],
                        4,
                    ),
                },
                {
                    "Metric": "Recall",
                    "Result": percentage(
                        final_metrics["recall"],
                        4,
                    ),
                },
                {
                    "Metric": "F1 Score",
                    "Result": percentage(
                        final_metrics["f1"],
                        4,
                    ),
                },
                {
                    "Metric": "Specificity",
                    "Result": percentage(
                        final_metrics["specificity"],
                        4,
                    ),
                },
                {
                    "Metric": "ROC-AUC",
                    "Result": number(
                        final_metrics["roc_auc"],
                        6,
                    ),
                },
            ]
        )

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True,
        )

    st.write("")

    with st.container(border=True):

        st.markdown(
            "## Research Limitations"
        )

        limitations = [
            (
                "The primary benchmark is a constructed dataset distribution "
                "and should not be interpreted as universal real-world accuracy."
            ),
            (
                "The Conversation Analyzer currently evaluates messages "
                "independently rather than using a sequence-level conversational model."
            ),
            (
                "URL intelligence currently provides supporting evidence; "
                "the final text-model evaluation does not claim a URL-specific "
                "performance gain."
            ),
            (
                "The notification-intent override remains experimental "
                "and is not used as a production override."
            ),
            (
                "Residual errors include short conversational messages, "
                "promotional language and ambiguous context."
            ),
            (
                "Real-world deployment would require continuous evaluation "
                "against new scam campaigns and adversarially modified messages."
            ),
        ]

        for limitation in limitations:

            st.markdown(
                f"• {esc(limitation)}",
                unsafe_allow_html=True,
            )

    st.write("")

    with st.container(border=True):

        st.markdown(
            "## Project Identity"
        )

        st.write(
            "**Working title:** SmishSentinel: An Explainable "
            "Multi-Layer AI Framework for Context-Aware Smishing Detection"
        )

        st.write(
            "**Primary model:** RoBERTa V2"
        )

        st.write(
            "**Evaluation:** 4,455 held-out test messages"
        )

        st.write(
            "**Application:** Streamlit-based cybersecurity analysis console"
        )

        st.write(
            "**Purpose:** Academic cybersecurity research and prototype development"
        )


# =============================================================================
# FOOTER
# =============================================================================

st.markdown("---")

render_html(
    """
    <div class="footer">
        SmishSentinel • Explainable AI-powered smishing detection • Research prototype
    </div>
    """
)