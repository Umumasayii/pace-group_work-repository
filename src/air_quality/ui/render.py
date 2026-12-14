"""
Render the HTML templates and stylesheet for the Streamlit app.

Templates live in ui/templates/*.html and use `$name` placeholders (string.Template).
Every value inserted into a template is HTML-escaped unless it is markup produced here
(icons, logo). Styling is in ui/static/css/styles.css.
"""
from __future__ import annotations

import html
import math
from functools import lru_cache
from pathlib import Path
from string import Template

UI_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = UI_DIR / "templates"
STATIC_DIR = UI_DIR / "static"

REPO_URL = "https://github.com/Umumasayii/pace-group_work-repository"

# Outlined icons (Lucide-style, 24x24, stroke 1.75, currentColor -> white / light grey via CSS).
_ICON_PATHS = {
    "particles": '<circle cx="7" cy="7" r="2"/><circle cx="17" cy="6" r="1.5"/><circle cx="12" cy="12" r="2.5"/>'
                 '<circle cx="6" cy="17" r="1.5"/><circle cx="17.5" cy="17" r="2"/>',
    "thermometer": '<path d="M14 4v10.54a4 4 0 1 1-4 0V4a2 2 0 0 1 4 0Z"/>',
    "droplets": '<path d="M7 16.3c2.2 0 4-1.83 4-4.05 0-1.16-.57-2.26-1.71-3.19S7.29 6.75 7 5.3c-.29 1.45-1.14 '
                '2.84-2.29 3.76S3 11.1 3 12.25c0 2.22 1.8 4.05 4 4.05z"/><path d="M12.56 6.6A10.97 10.97 0 0 0 14 '
                '3.02c.5 2.5 2 4.9 4 6.5s3 3.5 3 5.5a6.98 6.98 0 0 1-11.91 4.97"/>',
    "wind": '<path d="M17.7 7.7a2.5 2.5 0 1 1 1.8 4.3H2"/><path d="M9.6 4.6A2 2 0 1 1 11 8H2"/>'
            '<path d="M12.6 19.4A2 2 0 1 0 14 16H2"/>',
    "map_pin": '<path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0Z"/><circle cx="12" cy="10" r="3"/>',
    "calendar": '<rect width="18" height="18" x="3" y="4" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
    "github": '<path d="M15 22v-4a4.8 4.8 0 0 0-1-3.5c3 0 6-2 6-5.5.08-1.25-.27-2.48-1-3.5.28-1.15.28-2.35 '
              '0-3.5 0 0-1 0-3 1.5-2.64-.5-5.36-.5-8 0C6 2 5 2 5 2c-.3 1.15-.3 2.35 0 3.5A5.4 5.4 0 0 0 4 9c0 '
              '3.5 3 5.5 6 5.5-.39.49-.68 1.05-.85 1.65-.17.6-.22 1.23-.15 1.85v4"/><path d="M9 18c-4.51 2-5-2-7-2"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/>'
             '<path d="M12 9v4M12 17h.01"/>',
    "shield": '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 '
              '4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "lightbulb": '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 '
                 '1.3 1.5 1.5 2.5"/><path d="M9 18h6M10 22h4"/>',
}


def icon(name: str, size: int = 18) -> str:
    return (f'<svg class="as-icon" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round" '
            f'aria-hidden="true" focusable="false">{_ICON_PATHS[name]}</svg>')


@lru_cache(maxsize=None)
def _template(name: str) -> Template:
    return Template((TEMPLATES_DIR / f"{name}.html").read_text(encoding="utf-8"))


def render(name: str, *, raw: dict | None = None, **values) -> str:
    """Fill a template. `values` are escaped text; `raw` holds trusted markup (icons, SVG)."""
    data = {k: html.escape(str(v)) for k, v in values.items()}
    data.update(raw or {})
    return _template(name).substitute(data)


def stylesheet() -> str:  # read each run (tiny file) so CSS edits apply without a restart
    return (STATIC_DIR / "css" / "styles.css").read_text(encoding="utf-8")


@lru_cache(maxsize=None)
def logo() -> str:
    return (STATIC_DIR / "assets" / "logo.svg").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- components
def header(n_rows: int | str) -> str:
    return render("header", repo_url=REPO_URL, n_rows=n_rows,
                  raw={"logo": logo(), "icon_info": icon("info", 20), "icon_github": icon("github", 20)})


def eyebrow() -> str:
    return '<p class="as-eyebrow">Predict. Prepare. Protect.</p>'


def hero() -> str:
    return render("hero")


def guide() -> str:
    """Three-step 'how to use it' strip for first-time visitors."""
    return render("guide")


def field_label(icon_name: str, label: str, unit: str = "") -> str:
    return render("field_label", label=label, unit=unit, raw={"icon": icon(icon_name, 16)})


def card_title(title: str, subtitle: str) -> str:
    return render("card_title", title=title, subtitle=subtitle)


def result_empty() -> str:
    return render("result_empty", raw={"icon": icon("activity", 26)})


def _gauge_tick(threshold: float) -> dict:
    """End points of the threshold marker on the semicircular gauge (centre 120,120, radius 100)."""
    angle = math.pi * (1 - threshold)
    inner, outer = 86, 114
    return {"tx1": f"{120 + inner * math.cos(angle):.1f}", "ty1": f"{120 - inner * math.sin(angle):.1f}",
            "tx2": f"{120 + outer * math.cos(angle):.1f}", "ty2": f"{120 - outer * math.sin(angle):.1f}"}


def result(probability: float, threshold: float, is_high_risk: bool, region: str, month: str) -> str:
    pct = round(probability * 100)
    if is_high_risk:
        level, label, badge_icon = "high", "HIGH RISK", "alert"
        advice = ("Consider reviewing official air quality information before planning strenuous "
                  "outdoor activities, especially for sensitive groups.")
    else:
        level, label, badge_icon = "low", "LOW RISK", "shield"
        advice = ("A high-risk day is not expected. Official air quality advisories remain the "
                  "reference for health decisions.")
    explanation = (f"The model estimates a {pct}% chance that tomorrow will be a high-risk air-quality day "
                   f"in {region} district, Kigali. This is the likelihood of a high-risk event, not a measure of "
                   f"how polluted the air will be.")
    return render(
        "result", level=level, label=label, pct=pct, dash=f"{max(probability * 100, 0.5):.1f}",
        threshold=round(threshold * 100), region=region, month=month, explanation=explanation, advice=advice,
        raw={"icon": icon(badge_icon, 16), "icon_advice": icon("lightbulb", 18), **_gauge_tick(threshold)},
    )


def metric(label: str, value: str | None, note: str = "") -> str:
    """A metric tile; a missing value is shown as 'Not evaluated yet', never invented."""
    missing = value is None
    return render("metric", label=label, value="Not evaluated yet" if missing else value, note=note,
                  extra_class=" as-metric--missing" if missing else "")


# Leaderboard columns: (header, section, key, higher is better). section "cv" / "test" / None (top level).
LEADERBOARD_COLUMNS = [
    ("CV AUC", "cv", "auc", True),
    ("Accuracy", "test", "accuracy", True), ("AUC", "test", "auc", True), ("Recall", "test", "recall", True),
    ("Prec.", "test", "precision", True), ("F1", "test", "f1", True), ("Kappa", "test", "kappa", True),
    ("MCC", "test", "mcc", True), ("AP", "test", "average_precision", True),
    ("TT (s)", None, "train_seconds", False),
]


def _cell(model: dict, section: str | None, key: str) -> float:
    """The value as displayed (3 decimals), so equal-looking values are treated as ties."""
    return round(model[key] if section is None else model[section][key], 3)


def leaderboard_table(rows: list[dict], winner_id: str) -> str:
    """PyCaret-style comparison table. The winner row is highlighted; the best value of each
    metric column (ignoring training time) is emphasised."""
    best = {(sec, key): max(_cell(m, sec, key) for m in rows)
            for _, sec, key, higher in LEADERBOARD_COLUMNS if higher}
    head = "".join(f"<th>{html.escape(h)}</th>" for h, *_ in LEADERBOARD_COLUMNS)
    body = ""
    for m in rows:
        is_winner = m["id"] == winner_id
        name = html.escape(m["name"]) + ('<span class="as-tag">Winner</span>' if is_winner else "")
        cells = ""
        for _, sec, key, higher in LEADERBOARD_COLUMNS:
            v = _cell(m, sec, key)
            text = f"{v:.1f}" if key == "train_seconds" else f"{v:.3f}"
            cls = ' class="as-best"' if higher and v == best[(sec, key)] else ""
            cells += f"<td{cls}>{text}</td>"
        row_cls = ' class="as-winner"' if is_winner else ""
        body += f"<tr{row_cls}><td>{name}</td>{cells}</tr>"
    return ('<div class="as-table-wrap"><table class="as-table as-leaderboard">'
            '<thead><tr class="as-group"><th></th><th>Walk-forward CV</th><th colspan="8">Test years</th><th></th></tr>'
            f'<tr><th>Model</th>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def callout(text: str, icon_name: str = "lightbulb") -> str:
    """A highlighted one-line note; `text` may contain <strong> markup produced by the caller."""
    return f'<div class="as-callout">{icon(icon_name, 16)}<span>{text}</span></div>'


def footer() -> str:
    return render("footer", repo_url=REPO_URL, raw={"icon_github": icon("github", 16)})
