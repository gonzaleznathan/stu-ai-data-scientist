"""One downloadable HTML file with the answer, the checks, the warnings and the full record. It works offline."""

from __future__ import annotations

import html
from datetime import UTC, datetime
from importlib.metadata import version

import pandas as pd

from src import config
from src.data.quality import QualityReport
from src.pipeline import Analysis
from src.tools.registry import TOOLS
from src.ui.charts import figure

STYLE = """body{font:16px/1.55 -apple-system,Segoe UI,Roboto,sans-serif;color:#191919;max-width:860px;margin:40px auto;padding:0 20px}
h1{margin-bottom:0}h2{margin-top:36px;border-bottom:1px solid #e6e6e6;padding-bottom:6px}.muted{color:#666}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:14px}th,td{text-align:left;padding:6px 10px;border-bottom:1px solid #e6e6e6}
.answer{font-size:20px;font-weight:600}.flag{background:#fff4e0;border-left:4px solid #c77700;padding:8px 12px;margin:8px 0}
.ok{border-left:4px solid #2c8a4b;padding:8px 12px;margin:8px 0}"""


def _e(text: object) -> str:
    return html.escape(str(text))


def _table(frame: pd.DataFrame) -> str:
    return frame.to_html(index=False, border=0, escape=True)


def build_report(analysis: Analysis, quality: QualityReport, dataset: str, credit: str = "", synthetic: bool = False) -> str:
    result, proposal = analysis.result, analysis.proposal
    fig, note = figure(result)
    chart = fig.to_html(full_html=False, include_plotlyjs=True, config={"displayModeBar": False})
    sentences = "".join(
        f'<p class="ok">✓ {_e(c.text)}</p>' if c.ok else
        f'<p class="flag">⚠ {_e(c.text)}<br><small>Flagged: {_e(" ".join(c.problems))}</small></p>' for c in analysis.explanation)
    sentences += "".join(f'<p class="muted">Note: {_e(" ".join(c.notes))}</p>' for c in analysis.explanation if c.notes)
    cautions = "".join(f"<li>{_e(c.message)}</li>" for c in analysis.cautions) or "<li>No specific warnings were raised.</li>"
    findings = "".join(f"<li><b>{_e(f.level.title())}</b> {_e(f.column or 'Whole table')}: {_e(f.message)}</li>" for f in quality.findings)
    facts = pd.DataFrame({"Result": [f.label for f in result.facts], "Value": [f.display for f in result.facts]})
    steps = pd.DataFrame(proposal.record.as_dicts()).rename(columns={"at": "Time", "who": "Who", "title": "Step", "detail": "Detail"})
    tables = "".join(f"<h3>{_e(name)}</h3>{_table(t)}" for name, t in result.tables.items())
    label = " <b>This dataset is synthetic: the rows are invented.</b>" if synthetic else ""
    packages = ", ".join(f"{p} {version(p)}" for p in ("pandas", "scipy", "statsmodels", "scikit-learn"))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Stu report</title><style>{STYLE}</style></head><body>
<h1>Stu</h1><p class="muted">{_e(config.TAGLINE)}</p>
<p class="muted">{datetime.now(UTC):%d %B %Y, %H:%M} UTC · Data: {_e(dataset)}, {quality.rows:,} rows.{label}</p>
<h2>Question</h2><p>{_e(proposal.question)}</p>
<h2>Answer, computed by Python</h2><p class="answer">{_e(result.headline)}</p>{chart}<p class="muted">{_e(note)}</p>
<h2>Explanation, written by {_e(analysis.explained_by)}</h2>
<p class="muted">Every number was checked against the computed results. {analysis.flagged} of {len(analysis.explanation)} sentences were flagged.</p>{sentences}
<h2>Limits and warnings</h2><ul>{cautions}</ul>
<h2>Method</h2><p><b>{_e(result.method)}.</b> {_e(result.why)}</p>
<p>Tool: {_e(TOOLS[proposal.plan.tool].title)}. Outcome: {_e(proposal.plan.outcome)}. Other columns: {_e(', '.join(proposal.plan.others) or 'none')}.
Removed as giveaways: {_e(', '.join(proposal.removed) or 'none')}.</p>
<h2>All computed results</h2>{_table(facts)}{tables}
<h2>Data quality</h2><p>{quality.rows:,} rows, {quality.columns} columns, {quality.missing_cells:,} missing cells, {quality.duplicate_rows:,} duplicate rows.</p>
<ul>{findings or '<li>No problems found.</li>'}</ul>
<h2>What was done, step by step</h2>{_table(steps)}
<p class="muted">{_e(credit)}<br>Python packages: {packages}. Random seed: {config.SEED}.</p></body></html>"""
