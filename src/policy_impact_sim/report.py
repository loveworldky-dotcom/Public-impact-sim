"""Terminal and HTML reporting.

:func:`render_terminal` prints a compact decision table for one scenario.
:func:`render_html` produces a single self-contained HTML file -- CSS, JavaScript
and SVG charts are inlined, so it opens correctly offline and from a USB stick,
with no CDN, fonts or tracking of any kind.
"""

from __future__ import annotations

import html
import json
import math
import os
import sys
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .simulator import AlternativeResult, ScenarioResult

__all__ = [
    "render_terminal",
    "render_terminal_all",
    "render_html",
    "write_html",
    "render_json",
    "write_json",
]

PALETTE = ("#8a93a6", "#2f6fed", "#0f9d76", "#c2410c", "#7c3aed", "#b45309")


# ---------------------------------------------------------------------------
# formatting helpers
# ---------------------------------------------------------------------------
def _fmt(value: float, digits: int = 1, signed: bool = False) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    if value == 0:
        return "0"
    text = f"{value:,.{digits}f}"
    if signed and value > 0:
        text = "+" + text
    return text


def _pct(value: float, digits: int = 0) -> str:
    return f"{value * 100:.{digits}f}%"


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _trim(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def _per_entity_label(unit_label: str) -> str:
    """Unit label for the per-entity administrative cost (base unit × 10^6)."""
    parts = unit_label.split()
    if len(parts) == 2 and parts[1] == "bn":
        return f"{parts[0]} thousand"
    return f"{unit_label} ×10⁶"


# ---------------------------------------------------------------------------
# terminal report
# ---------------------------------------------------------------------------
_USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _tint(text: str, code: str, enabled: bool) -> str:
    if not enabled:
        return text
    return f"\033[{code}m{text}\033[0m"


def render_terminal(result: ScenarioResult, *, color: bool | None = None) -> str:
    """Render one scenario as a plain-text decision table."""
    use_color = _USE_COLOR if color is None else color
    scenario = result.scenario
    horizon = result.config.horizon_for(scenario)
    unit = scenario.unit_label
    lines: list[str] = []

    title = f"{scenario.title}  ({scenario.key})"
    lines.append(title)
    lines.append("=" * min(len(title), 100))
    lines.append(_trim(scenario.jurisdiction, 100))
    lines.append(
        f"{scenario.regulated_entities:,} regulated entities · {horizon}-year horizon · "
        f"{_pct(result.config.discount_rate, 1)} discount rate · "
        f"{result.config.runs:,} runs · seed {result.config.seed} · "
        f"{_pct(result.config.confidence_level, 0)} intervals"
    )
    lines.append(f"Values in {unit}, present value unless stated otherwise.")
    lines.append("")

    interval_label = f"{_pct(result.config.confidence_level)} interval"
    header = (
        f"{'Alternative':<38}{'NPV':>12}{interval_label:>24}"
        f"{'P(NPV>0)':>10}{'Δ vs base':>12}{'P(Δ>0)':>8}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for key in result.order:
        alt = result.alternatives[key]
        marker = " (status quo)" if key == result.baseline_key else ""
        name = _trim(alt.name, 36 - len(marker)) + marker
        npv = _fmt(alt.npv.mean)
        interval = f"[{_fmt(alt.npv.low)}, {_fmt(alt.npv.high)}]"
        probability = _pct(alt.prob_positive)
        if alt.incremental:
            delta = _fmt(alt.incremental.delta.mean, signed=True)
            delta_probability = _pct(alt.incremental.prob_better)
        else:
            delta, delta_probability = "—", "—"
        npv_colored = _tint(
            f"{npv:>12}", "32" if alt.npv.mean >= 0 else "31", use_color
        )
        lines.append(
            f"{name:<38}{npv_colored}{interval:>24}{probability:>10}"
            f"{delta:>12}{delta_probability:>8}"
        )
    lines.append("")

    header2 = (
        f"{'Alternative':<38}{'Compliance':>11}{'Admin PV':>10}"
        f"{'Admin/ent.(k)':>14}{'Conflict PV':>12}{'P(conflict)':>12}{'BCR':>6}"
    )
    lines.append(header2)
    lines.append("-" * len(header2))
    for key in result.order:
        alt = result.alternatives[key]
        lines.append(
            f"{_trim(alt.name, 36):<38}{_pct(alt.overall_compliance.mean):>11}"
            f"{_fmt(alt.admin_burden_pv.mean):>10}"
            f"{alt.admin_burden_per_entity_year * 1_000_000:>14,.0f}"
            f"{_fmt(alt.expected_conflict_cost_pv.mean):>12}"
            f"{_pct(alt.conflict_probability_at_least_one):>12}"
            f"{alt.benefit_cost_ratio:>6.2f}"
        )
    lines.append("")

    best = result.best
    lines.append(
        f"Most likely best option: {best.name} "
        f"(P(best) {_pct(best.prob_best)}, mean NPV {_fmt(best.npv.mean)} {unit})"
    )
    if best.incremental:
        delta = best.incremental
        lines.append(
            f"  vs status quo: {_fmt(delta.delta.mean, signed=True)} {unit} "
            f"[{_fmt(delta.delta.low)}, {_fmt(delta.delta.high)}], "
            f"P(better) {_pct(delta.prob_better)}"
        )
    lines.append(f"  weakest group: {best.worst_off_label} "
                 f"({_fmt(best.stakeholder(best.worst_off_stakeholder).welfare_pv.mean)} {unit})")
    lines.append("")

    lines.append(f"{'Stakeholder':<14}" + "".join(
        f"{_trim(result.alternatives[key].name, 18):>20}" for key in result.order
    ))
    lines.append("-" * (14 + 20 * len(result.order)))
    for stakeholder in best.stakeholders:
        row = f"{best.stakeholders[stakeholder].label:<14}"
        for key in result.order:
            welfare = result.alternatives[key].stakeholder(stakeholder).welfare_pv
            row += f"{_fmt(welfare.mean, signed=True):>20}"
        lines.append(row)
    lines.append("")
    lines.append("Welfare = discounted benefits − costs − conflict losses − setup costs.")
    return "\n".join(lines)


def render_terminal_all(
    results: Sequence[ScenarioResult], *, color: bool | None = None
) -> str:
    """Render every scenario, separated by blank lines."""
    return "\n\n\n".join(render_terminal(result, color=color) for result in results)


# ---------------------------------------------------------------------------
# shared SVG pieces
# ---------------------------------------------------------------------------
def _nice_domain(values: Iterable[float]) -> tuple[float, float]:
    """Pad a value range to a readable axis domain that always includes zero."""
    values = list(values)
    low = min(min(values), 0.0)
    high = max(max(values), 0.0)
    if high == low:
        return low - 1.0, high + 1.0
    pad = (high - low) * 0.08
    return low - pad, high + pad


def _ticks(low: float, high: float, count: int = 5) -> list[float]:
    if high == low:
        return [low]
    step = (high - low) / (count - 1)
    return [low + step * index for index in range(count)]


def _axis_number(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) >= 10:
        return f"{value:,.0f}"
    return f"{value:,.1f}"


def _common_bins(
    results: Sequence[AlternativeResult], bins: int = 28
) -> tuple[float, float, int]:
    low = min(min(alt.npv_samples) for alt in results)
    high = max(max(alt.npv_samples) for alt in results)
    if high <= low:
        high = low + 1.0
    return low, high, bins


def _binned(samples: Sequence[float], low: float, high: float, bins: int) -> list[int]:
    width = (high - low) / bins
    counts = [0] * bins
    for value in samples:
        index = int((value - low) / width)
        index = min(bins - 1, max(0, index))
        counts[index] += 1
    return counts


def _forest_svg(
    entries: Sequence[tuple[str, float, float, float, str, str]],
    unit_label: str,
    *,
    width: int = 900,
    row_height: int = 46,
) -> str:
    """Horizontal interval plot.

    ``entries`` are ``(label, mean, low, high, color, value_text)``.
    """
    if not entries:
        return "<p class='note'>No data.</p>"
    left, right, top, bottom = 250, 110, 22, 40
    height = top + bottom + row_height * len(entries)
    plot_width = width - left - right
    domain_low, domain_high = _nice_domain(
        [value for entry in entries for value in (entry[2], entry[3], entry[1])]
    )

    def x(value: float) -> float:
        span = domain_high - domain_low or 1.0
        return left + (value - domain_low) / span * plot_width

    parts = [
        f"<svg viewBox='0 0 {width} {height}' role='img' "
        f"aria-label='Net present value by alternative with {unit_label} intervals' "
        "class='chart'>"
    ]
    for tick in _ticks(domain_low, domain_high, 5):
        parts.append(
            f"<line class='sv-grid' x1='{x(tick):.1f}' y1='{top - 6}' "
            f"x2='{x(tick):.1f}' y2='{height - bottom + 4}'/>"
        )
        parts.append(
            f"<text class='sv-axis' x='{x(tick):.1f}' y='{height - bottom + 20}' "
            f"text-anchor='middle'>{_axis_number(tick)}</text>"
        )
    zero = x(0.0)
    parts.append(
        f"<line class='sv-zero' x1='{zero:.1f}' y1='{top - 8}' x2='{zero:.1f}' "
        f"y2='{height - bottom + 6}'/>"
    )
    for index, (label, mean, low, high, color, value_text) in enumerate(entries):
        center = top + row_height * index + row_height / 2
        parts.append(
            f"<text class='sv-label' x='{left - 14}' y='{center + 4:.1f}' "
            f"text-anchor='end'>{_esc(_trim(label, 34))}</text>"
        )
        parts.append(
            f"<line x1='{x(low):.1f}' y1='{center:.1f}' x2='{x(high):.1f}' "
            f"y2='{center:.1f}' stroke='{color}' stroke-width='6' "
            f"stroke-linecap='round' opacity='0.35'/>"
        )
        parts.append(
            f"<line x1='{x(low):.1f}' y1='{center:.1f}' x2='{x(mean):.1f}' "
            f"y2='{center:.1f}' stroke='{color}' stroke-width='2' opacity='0.55'/>"
        )
        parts.append(
            f"<circle cx='{x(mean):.1f}' cy='{center:.1f}' r='5.5' fill='{color}'>"
            f"<title>{_esc(label)}: mean {_esc(value_text)} {_esc(unit_label)}, "
            f"interval {_fmt(low)} to {_fmt(high)}</title></circle>"
        )
        parts.append(
            f"<text class='sv-value' x='{width - right + 8}' y='{center + 4:.1f}'>"
            f"{_esc(value_text)}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def _histogram_svg(
    results: Sequence[AlternativeResult],
    unit_label: str,
    *,
    width: int = 900,
    row_height: int = 104,
) -> str:
    """Small-multiple histograms of NPV across alternatives."""
    low, high, bins = _common_bins(results)
    left, right, top = 250, 30, 14
    height = top * 2 + row_height * len(results)
    plot_width = width - left - right

    def x(value: float) -> float:
        return left + (value - low) / (high - low) * plot_width

    parts = [
        f"<svg viewBox='0 0 {width} {height}' role='img' "
        f"aria-label='Distribution of net present value in {unit_label}' class='chart'>"
    ]
    zero = x(0.0)
    parts.append(
        f"<line class='sv-zero' x1='{zero:.1f}' y1='0' x2='{zero:.1f}' "
        f"y2='{height}'/>"
    )
    for index, alt in enumerate(results):
        counts = _binned(alt.npv_samples, low, high, bins)
        peak = max(counts) or 1
        base = top + row_height * index + row_height - 22
        bar_width = plot_width / bins
        color = PALETTE[index % len(PALETTE)]
        parts.append(
            f"<text class='sv-label' x='{left - 14}' y='{base - row_height / 2 + 18:.1f}' "
            f"text-anchor='end'>{_esc(_trim(alt.name, 34))}</text>"
        )
        for bin_index, count in enumerate(counts):
            if not count:
                continue
            bar_height = count / peak * (row_height - 42)
            parts.append(
                f"<rect x='{left + bin_index * bar_width:.1f}' "
                f"y='{base - bar_height:.1f}' width='{max(bar_width - 1, 1):.1f}' "
                f"height='{bar_height:.1f}' fill='{color}' opacity='0.75' rx='1.5'/>"
            )
        for value, label in (
            (alt.npv.mean, "mean"),
            (alt.npv.low, "low"),
            (alt.npv.high, "high"),
        ):
            parts.append(
                f"<line x1='{x(value):.1f}' y1='{base - row_height + 30:.1f}' "
                f"x2='{x(value):.1f}' y2='{base:.1f}' "
                f"stroke='{color}' "
                f"stroke-width='2' opacity='{0.9 if label == 'mean' else 0.45}'/>"
            )
        parts.append(
            f"<text class='sv-axis' x='{left + plot_width}' y='{base + 16:.1f}' "
            f"text-anchor='end'>mean {_fmt(alt.npv.mean)}</text>"
        )
    for tick in _ticks(low, high, 5):
        parts.append(
            f"<text class='sv-axis' x='{x(tick):.1f}' y='{height - 6}' "
            f"text-anchor='middle'>{_axis_number(tick)}</text>"
        )
    parts.append(
        f"<text class='sv-axis' x='{left}' y='{height - 6}' text-anchor='end'>"
        f"{_esc(unit_label)}</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


def _grouped_bars_svg(
    result: ScenarioResult,
    *,
    width: int = 900,
    height: int = 360,
) -> str:
    """Welfare by stakeholder group, one bar per alternative."""
    stakeholders = list(result.best.stakeholders)
    labels = [result.best.stakeholders[key].label for key in stakeholders]
    series = [
        (result.alternatives[key].name, key, PALETTE[index % len(PALETTE)])
        for index, key in enumerate(result.order)
    ]
    values = [
        result.alternatives[key].stakeholder(name).welfare_pv.mean
        for key in result.order
        for name in stakeholders
    ]
    domain_low, domain_high = _nice_domain(values)
    left, right, top, bottom = 70, 20, 30, 96
    plot_width = width - left - right
    plot_height = height - top - bottom
    group_width = plot_width / len(stakeholders)
    bar_width = min(34.0, group_width / (len(series) + 1.2))

    def y(value: float) -> float:
        span = domain_high - domain_low or 1.0
        return top + plot_height - (value - domain_low) / span * plot_height

    parts = [
        f"<svg viewBox='0 0 {width} {height}' role='img' "
        "aria-label='Discounted welfare by stakeholder group and alternative' class='chart'>"
    ]
    for tick in _ticks(domain_low, domain_high, 5):
        parts.append(
            f"<line class='sv-grid' x1='{left}' y1='{y(tick):.1f}' x2='{width - right}' "
            f"y2='{y(tick):.1f}'/>"
        )
        parts.append(
            f"<text class='sv-axis' x='{left - 10}' y='{y(tick) + 4:.1f}' "
            f"text-anchor='end'>{_axis_number(tick)}</text>"
        )
    zero = y(0.0)
    parts.append(
        f"<line class='sv-zero' x1='{left}' y1='{zero:.1f}' x2='{width - right}' "
        f"y2='{zero:.1f}'/>"
    )
    for group_index, (name, label) in enumerate(zip(stakeholders, labels, strict=True)):
        group_center = left + group_width * group_index + group_width / 2
        parts.append(
            f"<text class='sv-label' x='{group_center:.1f}' y='{top + plot_height + 24}' "
            f"text-anchor='middle'>{_esc(label)}</text>"
        )
        start_x = group_center - (bar_width * len(series)) / 2
        for series_index, (alt_name, key, color) in enumerate(series):
            welfare = result.alternatives[key].stakeholder(name).welfare_pv
            value = welfare.mean
            bar_x = start_x + series_index * bar_width
            bar_top = min(y(value), zero)
            bar_height = abs(y(value) - zero)
            parts.append(
                f"<rect x='{bar_x:.1f}' y='{bar_top:.1f}' width='{bar_width - 4:.1f}' "
                f"height='{max(bar_height, 0.5):.1f}' fill='{color}' rx='2'>"
                f"<title>{_esc(alt_name)} · {_esc(label)}: {_fmt(value, signed=True)} "
                f"[{_fmt(welfare.low)} to {_fmt(welfare.high)}]</title></rect>"
            )
    legend_x = left
    legend_y = top + plot_height + 48
    for alt_name, _key, color in series:
        label = _trim(alt_name, 30)
        needed = 22 + 6.3 * len(label)
        if legend_x + needed > width - right:
            legend_x = left
            legend_y += 17
        parts.append(
            f"<rect x='{legend_x}' y='{legend_y - 9}' width='11' height='11' rx='2' "
            f"fill='{color}'/>"
        )
        parts.append(
            f"<text class='sv-axis' x='{legend_x + 17}' y='{legend_y}'>"
            f"{_esc(label)}</text>"
        )
        legend_x += needed + 10
    parts.append(
        f"<text class='sv-axis' x='{left - 10}' y='{top - 10}' text-anchor='end'>"
        f"{_esc(result.scenario.unit_label)}</text>"
    )
    parts.append("</svg>")
    return "".join(parts)


def _meter(value: float, color: str, width: int = 120) -> str:
    value = max(0.0, min(1.0, value))
    return (
        f"<span class='meter'><span class='meter-fill' style='width:{value * width:.1f}px;"
        f"background:{color}'></span></span>"
    )


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------
_CSS = """
:root{
  --bg:#f5f6f9; --panel:#ffffff; --ink:#14171c; --muted:#5a6472; --line:#e2e5ec;
  --accent:#2f6fed; --pos:#0f7a52; --neg:#b3261e; --chip:#eceff5;
  --shadow:0 1px 2px rgba(16,24,40,.05),0 1px 3px rgba(16,24,40,.06);
}
@media (prefers-color-scheme: dark){
  :root{
    --bg:#11141a; --panel:#181c24; --ink:#eef1f6; --muted:#a2acba; --line:#2a303c;
    --accent:#7aa2f7; --pos:#54c19a; --neg:#ef7b72; --chip:#232a35;
    --shadow:0 1px 2px rgba(0,0,0,.4);
  }
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:15px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",
  "Apple SD Gothic Neo","Malgun Gothic",sans-serif;}
.wrap{max-width:1080px;margin:0 auto;padding:0 22px}
header.top{background:var(--panel);border-bottom:1px solid var(--line);padding:38px 0 26px}
.eyebrow{margin:0 0 8px;color:var(--muted);font-size:12px;letter-spacing:.09em;
  text-transform:uppercase}
h1{margin:0 0 10px;font-size:30px;line-height:1.2;letter-spacing:-.01em}
.lede{margin:0;color:var(--muted);max-width:74ch}
.chips{list-style:none;display:flex;flex-wrap:wrap;gap:8px;padding:0;margin:18px 0 0}
.chips li{background:var(--chip);border-radius:999px;padding:4px 12px;font-size:12.5px;
  color:var(--muted)}
nav.tabs{position:sticky;top:0;z-index:5;background:var(--panel);
  border-bottom:1px solid var(--line);overflow-x:auto}
nav.tabs .wrap{display:flex;gap:4px;padding:0 22px}
nav.tabs button{appearance:none;background:none;border:0;border-bottom:2px solid transparent;
  color:var(--muted);padding:14px 14px;font:inherit;font-size:14px;cursor:pointer;
  white-space:nowrap}
nav.tabs button[aria-selected="true"]{color:var(--ink);border-bottom-color:var(--accent);
  font-weight:600}
nav.tabs button:hover{color:var(--ink)}
main{padding:30px 0 60px}
section.scenario[hidden]{display:none}
section.scenario h2{margin:6px 0 6px;font-size:24px;letter-spacing:-.01em}
section.scenario .context{color:var(--muted);max-width:78ch;margin:0 0 4px}
.meta{display:flex;flex-wrap:wrap;gap:18px;margin:14px 0 26px;color:var(--muted);
  font-size:13px}
.meta b{color:var(--ink);font-weight:600}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:14px;
  margin:0 0 26px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 18px;
  box-shadow:var(--shadow)}
.kpi .k{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);
  margin:0 0 6px}
.kpi .v{font-size:19px;line-height:1.3;font-weight:650;letter-spacing:-.01em;margin:0}
.kpi .s{font-size:13px;color:var(--muted);margin:4px 0 0}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;
  padding:22px 22px 18px;margin:0 0 18px;box-shadow:var(--shadow)}
.card h3{margin:0 0 4px;font-size:17px}
.note{color:var(--muted);font-size:13px;margin:0 0 14px}
.chart{width:100%;height:auto;display:block;overflow:visible}
.sv-grid{stroke:var(--line);stroke-width:1}
.sv-zero{stroke:var(--muted);stroke-width:1;stroke-dasharray:3 3;opacity:.7}
.sv-axis{fill:var(--muted);font-size:11.5px}
.sv-label{fill:var(--ink);font-size:12.5px}
.sv-value{fill:var(--ink);font-size:12.5px;font-weight:600}
table{width:100%;border-collapse:collapse;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}
thead th{color:var(--muted);font-weight:600;font-size:12px;letter-spacing:.03em;
  text-transform:uppercase;white-space:nowrap}
tbody tr:hover{background:var(--chip)}
td.pos{color:var(--pos)} td.neg{color:var(--neg)}
.meter{display:inline-block;width:120px;height:7px;border-radius:4px;background:var(--chip);
  vertical-align:middle;margin-right:8px;overflow:hidden}
.meter-fill{display:block;height:100%;border-radius:4px}
.toggle{display:inline-flex;gap:2px;background:var(--chip);border-radius:9px;padding:3px;
  margin:0 0 14px}
.toggle button{appearance:none;border:0;background:none;color:var(--muted);font:inherit;
  font-size:13px;padding:5px 12px;border-radius:7px;cursor:pointer}
.toggle button[aria-pressed="true"]{background:var(--panel);color:var(--ink);
  box-shadow:var(--shadow)}
.alt-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}
.alt{border:1px solid var(--line);border-radius:12px;padding:16px 18px}
.alt h4{margin:0 0 6px;font-size:15px}
.alt p{margin:0 0 8px;color:var(--muted);font-size:13.5px}
.tag{display:inline-block;background:var(--chip);color:var(--muted);border-radius:6px;
  padding:2px 8px;font-size:11.5px;margin:0 4px 4px 0}
details{border-top:1px solid var(--line);padding-top:12px;margin-top:8px}
summary{cursor:pointer;color:var(--muted);font-size:13.5px}
ul.plain{margin:8px 0 0;padding-left:18px;color:var(--muted);font-size:13.5px}
ul.plain li{margin:4px 0}
footer{border-top:1px solid var(--line);padding:26px 0 50px;color:var(--muted);
  font-size:13px}
.small{font-size:12.5px;color:var(--muted)}
@media (max-width:640px){
  h1{font-size:24px} .card{padding:16px 14px} th,td{padding:7px 6px;font-size:12.5px}
  .table-scroll{overflow-x:auto}
}
"""

_JS = """
(function(){
  var tabs = Array.prototype.slice.call(document.querySelectorAll('[data-scenario-tab]'));
  var panels = Array.prototype.slice.call(document.querySelectorAll('[data-scenario-panel]'));
  function select(key){
    tabs.forEach(function(tab){
      tab.setAttribute('aria-selected', String(tab.getAttribute('data-scenario-tab') === key));
    });
    panels.forEach(function(panel){
      if (panel.getAttribute('data-scenario-panel') === key) { panel.removeAttribute('hidden'); }
      else { panel.setAttribute('hidden','hidden'); }
    });
  }
  tabs.forEach(function(tab){
    tab.addEventListener('click', function(){ select(tab.getAttribute('data-scenario-tab')); });
  });
  document.querySelectorAll('[data-chart-toggle]').forEach(function(group){
    var buttons = group.querySelectorAll('button');
    buttons.forEach(function(button){
      button.addEventListener('click', function(){
        var target = button.getAttribute('data-target');
        buttons.forEach(function(other){
          other.setAttribute('aria-pressed', String(other === button));
        });
        group.parentNode.querySelectorAll('[data-chart-view]').forEach(function(view){
          if (view.getAttribute('data-chart-view') === target) { view.removeAttribute('hidden'); }
          else { view.setAttribute('hidden','hidden'); }
        });
      });
    });
  });
})();
"""


def _kpi(label: str, value: str, sub: str = "") -> str:
    sub_html = f"<p class='s'>{sub}</p>" if sub else ""
    return (
        f"<div class='kpi'><p class='k'>{_esc(label)}</p>"
        f"<p class='v'>{value}</p>{sub_html}</div>"
    )


def _decision_table(result: ScenarioResult) -> str:
    unit = result.scenario.unit_label
    rows: list[str] = []
    for key in result.order:
        alt = result.alternatives[key]
        marker = " · reference case" if key == result.baseline_key else ""
        if alt.incremental:
            delta = f"{_fmt(alt.incremental.delta.mean, signed=True)}"
            delta_cell = (
                f"<td class='{'pos' if alt.incremental.delta.mean >= 0 else 'neg'}'>"
                f"{delta}</td>"
            )
            prob_delta = _pct(alt.incremental.prob_better)
        else:
            delta_cell = "<td>—</td>"
            prob_delta = "—"
        rows.append(
            "<tr>"
            f"<td><b>{_esc(alt.name)}</b><span class='small'>{marker}</span></td>"
            f"<td class='{'pos' if alt.npv.mean >= 0 else 'neg'}'>{_fmt(alt.npv.mean)}</td>"
            f"<td class='small'>{_fmt(alt.npv.low)} – {_fmt(alt.npv.high)}</td>"
            f"<td>{_pct(alt.prob_positive)}</td>"
            f"{delta_cell}"
            f"<td>{prob_delta}</td>"
            f"<td>{_pct(alt.prob_best)}</td>"
            "</tr>"
        )
    header = (
        "<tr><th>Alternative</th>"
        f"<th>NPV ({_esc(unit)})</th><th>95% interval</th><th>P(NPV&gt;0)</th>"
        "<th>Δ vs status quo</th><th>P(Δ&gt;0)</th><th>P(best)</th></tr>"
    )
    return (
        "<div class='table-scroll'><table><thead>"
        + header
        + "</thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _risk_table(result: ScenarioResult) -> str:
    unit = result.scenario.unit_label
    rows: list[str] = []
    for key in result.order:
        alt = result.alternatives[key]
        rows.append(
            "<tr>"
            f"<td><b>{_esc(alt.name)}</b></td>"
            f"<td>{_meter(alt.overall_compliance.mean, '#2f6fed')}"
            f"{_pct(alt.overall_compliance.mean)}</td>"
            f"<td>{_meter(alt.conflict_probability_at_least_one, '#c2410c')}"
            f"{_pct(alt.conflict_probability_at_least_one)}</td>"
            f"<td>{_fmt(alt.expected_conflict_cost_pv.mean)}</td>"
            f"<td>{_fmt(alt.admin_burden_pv.mean)}</td>"
            f"<td>{alt.admin_burden_per_entity_year * 1_000_000:,.0f}</td>"
            f"<td>{alt.benefit_cost_ratio:.2f}×</td>"
            "</tr>"
        )
    header = (
        "<tr><th>Alternative</th><th>Compliance</th><th>Conflict risk</th>"
        f"<th>Conflict cost ({_esc(unit)})</th><th>Admin PV ({_esc(unit)})</th>"
        f"<th>Admin / entity / yr<br><span class='small'>"
        f"{_esc(_per_entity_label(unit))}</span></th><th>Benefit–cost</th></tr>"
    )
    return (
        "<div class='table-scroll'><table><thead>"
        + header
        + "</thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
    )


def _stakeholder_table(result: ScenarioResult) -> str:
    unit = result.scenario.unit_label
    stakeholders = list(result.best.stakeholders)
    head = (
        "<tr><th>Stakeholder</th>"
        + "".join(f"<th>{_esc(_trim(result.alternatives[key].name, 26))}</th>"
                  for key in result.order)
        + "</tr>"
    )
    rows = []
    for name in stakeholders:
        cells = []
        for key in result.order:
            welfare = result.alternatives[key].stakeholder(name).welfare_pv
            css = "pos" if welfare.mean >= 0 else "neg"
            cells.append(
                f"<td class='{css}'>{_fmt(welfare.mean, signed=True)}"
                f"<span class='small'> [{_fmt(welfare.low)}, {_fmt(welfare.high)}]</span></td>"
            )
        rows.append(
            f"<tr><td><b>{_esc(result.best.stakeholders[name].label)}</b>"
            f"<span class='small'> {_esc(result.best.stakeholders[name].stakeholder.description)}"
            "</span></td>" + "".join(cells) + "</tr>"
        )
    return (
        "<div class='table-scroll'><table><thead>"
        + head
        + "</thead><tbody>"
        + "".join(rows)
        + "</tbody></table></div>"
        + f"<p class='small'>Discounted welfare in {_esc(unit)}; brackets show the 95% interval.</p>"
    )


def _alternative_cards(result: ScenarioResult) -> str:
    cards = []
    for index, key in enumerate(result.order):
        alt = result.alternatives[key]
        color = PALETTE[index % len(PALETTE)]
        tags = "".join(f"<span class='tag'>{_esc(tag)}</span>" for tag in _alternative_tags(result, key))
        cards.append(
            "<div class='alt'>"
            f"<h4><span style='color:{color}'>■</span> {_esc(alt.name)}</h4>"
            f"<p>{_esc(alt.summary)}</p>"
            f"<p><b>Mechanism.</b> {_esc(alt.mechanism)}</p>"
            f"<div>{tags}</div>"
            "</div>"
        )
    return "<div class='alt-grid'>" + "".join(cards) + "</div>"


def _alternative_tags(result: ScenarioResult, key: str) -> tuple[str, ...]:
    scenario = result.scenario
    tags: list[str] = []
    for alternative in scenario.alternatives:
        if alternative.key == key:
            tags.extend(alternative.tags)
    alt = result.alternatives[key]
    if key == result.baseline_key:
        tags.append("reference case")
    tags.append(f"P(best) {_pct(alt.prob_best)}")
    return tuple(tags)


def _scenario_section(result: ScenarioResult, index: int) -> str:
    scenario = result.scenario
    unit = scenario.unit_label
    horizon = result.config.horizon_for(scenario)
    best = result.best
    best_stakeholder = best.stakeholder(best.worst_off_stakeholder)

    kpis = "".join(
        [
            _kpi(
                "Top-ranked option",
                _esc(best.name),
                f"mean NPV {_fmt(best.npv.mean)} {unit} · "
                f"P(best) {_pct(best.prob_best)}",
            ),
            _kpi(
                "Expected gain vs status quo",
                (
                    f"{_fmt(best.incremental.delta.mean, signed=True)} {unit}"
                    if best.incremental
                    else "reference"
                ),
                (
                    f"{_pct(best.incremental.prob_better)} of runs better than the status quo"
                    if best.incremental
                    else "status quo is the reference case"
                ),
            ),
            _kpi(
                "Weakest group",
                _esc(best_stakeholder.label),
                f"{_fmt(best_stakeholder.welfare_pv.mean, signed=True)} {unit} under the "
                "top-ranked option",
            ),
            _kpi(
                "Conflict exposure",
                _pct(best.conflict_probability_at_least_one),
                f"chance of at least one conflict event over {horizon} years",
            ),
        ]
    )

    absolute = [
        (
            alt.name,
            alt.npv.mean,
            alt.npv.low,
            alt.npv.high,
            PALETTE[position % len(PALETTE)],
            _fmt(alt.npv.mean),
        )
        for position, alt in enumerate(result.alternatives[key] for key in result.order)
    ]
    incremental_entries = [
        (
            alt.name,
            alt.incremental.delta.mean,
            alt.incremental.delta.low,
            alt.incremental.delta.high,
            PALETTE[position % len(PALETTE)],
            _fmt(alt.incremental.delta.mean, signed=True),
        )
        for position, alt in enumerate(result.alternatives[key] for key in result.order)
        if alt.incremental
    ]
    forest_absolute = _forest_svg(absolute, unit)
    forest_incremental = _forest_svg(incremental_entries, unit) if incremental_entries else ""

    caveats = "".join(f"<li>{_esc(item)}</li>" for item in scenario.caveats)
    references = "".join(f"<li>{_esc(item)}</li>" for item in scenario.references)

    return (
        f"<section class='scenario' id='scenario-{_esc(scenario.key)}' "
        f"data-scenario-panel='{_esc(scenario.key)}'"
        + ("" if index == 0 else " hidden")
        + "><div class='wrap'>"
        f"<h2>{_esc(scenario.title)}</h2>"
        f"<p class='context'>{_esc(scenario.summary)}</p>"
        f"<p class='context'>{_esc(scenario.context)}</p>"
        "<div class='meta'>"
        f"<span><b>{_esc(scenario.jurisdiction)}</b></span>"
        f"<span><b>{scenario.regulated_entities:,}</b> regulated entities</span>"
        f"<span><b>{horizon}</b> years</span>"
        f"<span><b>{_pct(result.config.discount_rate, 1)}</b> discount rate</span>"
        f"<span><b>{result.config.runs:,}</b> runs · seed {result.config.seed}</span>"
        "</div>"
        f"<div class='kpis'>{kpis}</div>"
        "<div class='card'>"
        "<h3>Net present value by alternative</h3>"
        f"<p class='note'>Dots are means and bars are {_pct(result.config.confidence_level)} "
        f"intervals in {_esc(unit)}. The dashed line marks zero.</p>"
        f"<div class='toggle' data-chart-toggle role='group' aria-label='Chart measure'>"
        "<button data-target='absolute' aria-pressed='true'>Absolute NPV</button>"
        "<button data-target='incremental' aria-pressed='false'>Δ vs status quo</button>"
        "</div>"
        f"<div data-chart-view='absolute'>{forest_absolute}</div>"
        + (
            f"<div data-chart-view='incremental' hidden>{forest_incremental}</div>"
            if forest_incremental
            else ""
        )
        + "</div>"
        "<div class='card'>"
        "<h3>Decision table</h3>"
        f"<p class='note'>Five-year net present value in {_esc(unit)}. "
        "P(Δ&gt;0) is the share of paired runs in which the alternative beats the "
        "status quo.</p>"
        f"{_decision_table(result)}"
        "</div>"
        "<div class='card'>"
        "<h3>Distribution of outcomes</h3>"
        "<p class='note'>Every alternative is simulated " + f"{result.config.runs:,}" + " times; wide spreads mean the "
        "decision is sensitive to assumptions, not that the estimate is wrong.</p>"
        f"{_histogram_svg([result.alternatives[key] for key in result.order], unit)}"
        "</div>"
        "<div class='card'>"
        "<h3>Who gains and who pays</h3>"
        "<p class='note'>Discounted welfare by stakeholder group. A reform with a "
        "strong total can still leave one group worse off; that trade-off is a "
        "political fact, not a rounding error.</p>"
        f"{_grouped_bars_svg(result)}"
        f"{_stakeholder_table(result)}"
        "</div>"
        "<div class='card'>"
        "<h3>Compliance, conflict and administrative burden</h3>"
        "<p class='note'>Compliance is the benefit-weighted adherence rate across "
        "business, SMEs and citizens. Conflict risk is the simulated probability of "
        "at least one litigation, protest or reversal event over the horizon.</p>"
        f"{_risk_table(result)}"
        "</div>"
        "<div class='card'>"
        "<h3>The alternatives</h3>"
        f"{_alternative_cards(result)}"
        "<details><summary>Model caveats and references</summary>"
        f"<ul class='plain'>{caveats}</ul>"
        f"<ul class='plain'>{references}</ul>"
        "<p class='small'>The model pairs every run across alternatives with one "
        "shared macro shock, discounts years 1–" + str(horizon) + " at "
        + _pct(result.config.discount_rate, 1) + ", and draws conflict events as "
        "Bernoulli trials per stakeholder per year. Benefits scale with the group's "
        "compliance rate; recurring costs do not. Fines and fees are treated as "
        "transfers and excluded.</p>"
        "</details>"
        "</div>"
        "</div></section>"
    )


def render_html(
    results: Sequence[ScenarioResult],
    *,
    title: str = "Policy impact report",
    subtitle: str | None = None,
    generated_at: datetime | None = None,
) -> str:
    """Build a standalone, offline-capable HTML report for one or more scenarios."""
    if not results:
        raise ValueError("render_html needs at least one ScenarioResult")
    generated_at = generated_at or datetime.now(timezone.utc)
    first = results[0]
    unit = first.scenario.unit_label

    tabs = "".join(
        f"<button data-scenario-tab='{_esc(result.scenario.key)}' "
        f"aria-selected='{'true' if index == 0 else 'false'}'>"
        f"{_esc(result.scenario.title)}</button>"
        for index, result in enumerate(results)
    )
    sections = "".join(
        _scenario_section(result, index) for index, result in enumerate(results)
    )
    subtitle = subtitle or (
        "Monte Carlo appraisal of regulatory options across business, SMEs, citizens "
        "and the regulator. Figures are illustrative model inputs, not official estimates."
    )
    stamp = generated_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    runs = first.config.runs

    return (
        "<!doctype html>\n<html lang='en'>\n<head>\n<meta charset='utf-8'>\n"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>\n"
        f"<title>{_esc(title)}</title>\n"
        f"<style>{_CSS}</style>\n</head>\n<body>\n"
        "<header class='top'><div class='wrap'>"
        "<p class='eyebrow'>policy-impact-sim · Monte Carlo policy appraisal</p>"
        f"<h1>{_esc(title)}</h1>"
        f"<p class='lede'>{_esc(subtitle)}</p>"
        "<ul class='chips'>"
        f"<li>{runs:,} runs per alternative</li>"
        f"<li>seed {first.config.seed}</li>"
        f"<li>{first.config.horizon_for(first.scenario)}-year horizon</li>"
        f"<li>{_pct(first.config.discount_rate, 1)} discount rate</li>"
        f"<li>{_pct(first.config.confidence_level)} intervals</li>"
        f"<li>{_esc(unit)}</li>"
        f"<li>{len(results)} scenarios</li>"
        f"<li>generated {stamp}</li>"
        "</ul></div></header>"
        f"<nav class='tabs' role='tablist'><div class='wrap'>{tabs}</div></nav>"
        f"<main>{sections}</main>"
        "<footer><div class='wrap'>"
        "<p><b>policy-impact-sim</b> is an open-source teaching and scoping tool. It "
        "structures uncertainty and makes trade-offs visible; it does not replace a "
        "formal regulatory impact assessment, legal review or stakeholder "
        "consultation.</p>"
        "<p class='small'>All figures are illustrative model inputs. No personal "
        "data, unpublished research material or third-party confidential information "
        "is included. MIT licensed.</p>"
        "</div></footer>"
        f"<script>{_JS}</script>"
        "</body></html>\n"
    )


def write_html(
    path: str | Path,
    results: Sequence[ScenarioResult],
    **kwargs: Any,
) -> Path:
    """Write :func:`render_html` output to ``path`` and return the path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_html(results, **kwargs), encoding="utf-8")
    return target


def render_json(results: Sequence[ScenarioResult], *, indent: int = 2) -> str:
    """Serialise results as JSON."""
    payload = {
        "tool": "policy-impact-sim",
        "format_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scenarios": [result.as_dict() for result in results],
    }
    return json.dumps(payload, ensure_ascii=False, indent=indent)


def write_json(path: str | Path, results: Sequence[ScenarioResult], **kwargs: Any) -> Path:
    """Write :func:`render_json` output to ``path`` and return the path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_json(results, **kwargs), encoding="utf-8")
    return target
