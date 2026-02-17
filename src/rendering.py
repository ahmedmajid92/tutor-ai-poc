"""Rich rendering utilities for TutorAI responses.

Handles: LaTeX blocks, chartjson extraction, matplotlib charts,
and orchestrated Streamlit rendering.
"""
from __future__ import annotations

import json
import re
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# ---------------------------------------------------------------------------
# LaTeX block parsing
# ---------------------------------------------------------------------------

# Matches display math: $$...$$ or \[...\]
_LATEX_BLOCK_RE = re.compile(
    r"(\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\])",
    re.MULTILINE,
)


def parse_latex_blocks(text: str) -> list[dict[str, str]]:
    """Split *text* into alternating markdown and latex segments.

    Returns list of ``{"type": "markdown"|"latex", "content": "..."}``.
    """
    segments: list[dict[str, str]] = []
    last_end = 0
    for m in _LATEX_BLOCK_RE.finditer(text):
        before = text[last_end : m.start()].strip()
        if before:
            segments.append({"type": "markdown", "content": before})
        raw = m.group(0)
        if raw.startswith("$$"):
            latex_content = raw[2:-2].strip()
        else:  # \[...\]
            latex_content = raw[2:-2].strip()
        segments.append({"type": "latex", "content": latex_content})
        last_end = m.end()
    remaining = text[last_end:].strip()
    if remaining:
        segments.append({"type": "markdown", "content": remaining})
    return segments


# ---------------------------------------------------------------------------
# chartjson extraction
# ---------------------------------------------------------------------------

_CHARTJSON_RE = re.compile(
    r"```chartjson\s*\n([\s\S]*?)\n\s*```",
    re.MULTILINE,
)


def extract_chartjson(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Extract ``chartjson`` fenced blocks from *text*.

    Returns ``(clean_text, chart_specs)`` where *clean_text* has the blocks
    removed and *chart_specs* is a list of parsed JSON dicts.  Malformed
    blocks are silently dropped.
    """
    charts: list[dict[str, Any]] = []
    for m in _CHARTJSON_RE.finditer(text):
        try:
            spec = json.loads(m.group(1))
            if isinstance(spec, dict):
                charts.append(spec)
        except (json.JSONDecodeError, ValueError):
            pass
    clean = _CHARTJSON_RE.sub("", text).strip()
    return clean, charts


# ---------------------------------------------------------------------------
# Matplotlib chart rendering
# ---------------------------------------------------------------------------


def render_chart(spec: dict[str, Any]) -> Figure:
    """Render a *chartjson* spec to a :class:`matplotlib.figure.Figure`.

    Supported keys
    ~~~~~~~~~~~~~~
    - ``type``:    ``"bar"`` | ``"line"`` (required, default ``"bar"``)
    - ``title``:   str (optional)
    - ``x_label``: str (optional)
    - ``y_label``: str (optional)
    - ``labels``:  list[str] (required)
    - ``values``:  list[number] (required)

    Uses matplotlib default colours only.
    """
    chart_type = spec.get("type", "bar")
    labels = spec.get("labels", [])
    values = spec.get("values", [])
    title = spec.get("title", "")
    x_label = spec.get("x_label", "")
    y_label = spec.get("y_label", "")

    fig, ax = plt.subplots(figsize=(7, 4))

    if chart_type == "line":
        ax.plot(labels, values, marker="o")
    else:
        ax.bar(labels, values)

    if title:
        ax.set_title(title)
    if x_label:
        ax.set_xlabel(x_label)
    if y_label:
        ax.set_ylabel(y_label)
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Streamlit orchestrator
# ---------------------------------------------------------------------------


def render_rich(text: str, enable_charts: bool = True) -> None:
    """Parse and render a rich tutor answer inside Streamlit.

    Must be called within an active Streamlit context
    (e.g. inside ``st.chat_message``).

    Pipeline: extract chartjson → parse LaTeX blocks → render segments
    with ``st.markdown`` / ``st.latex`` / ``st.pyplot``.
    """
    import streamlit as st  # local import to avoid import at module level when not in UI

    # 1) Extract chart blocks
    clean_text, chart_specs = extract_chartjson(text)

    # 2) Parse LaTeX segments
    segments = parse_latex_blocks(clean_text)

    # 3) Render segments
    for seg in segments:
        if seg["type"] == "latex":
            st.latex(seg["content"])
        else:
            st.markdown(seg["content"])

    # 4) Render charts
    if enable_charts and chart_specs:
        for spec in chart_specs:
            try:
                fig = render_chart(spec)
                st.pyplot(fig)
                plt.close(fig)
            except Exception:
                pass  # skip broken chart specs silently
