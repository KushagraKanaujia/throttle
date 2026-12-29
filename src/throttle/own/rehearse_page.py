"""The HTML face of ``throttle rehearse --html``: a rule rehearsal you can keep and show.

One self-contained page in the visual system of ``throttle scan --html`` and
``throttle impact --html``: fonts and logo embedded, nothing loads from the
network, and it prints. Top to bottom:

1. the verdict: how many actions the rules would have stopped or sent to a
   person, and the money at stake;
2. every day of the log as a column, with the actions the rules catch in it;
3. one row per rule: as written, as Throttle read it, what it caught, examples;
4. "try a rule": the page carries the actions and a JavaScript port of the rule
   language (``assets/rehearse.js``), so a visitor can type a rule and see its
   matches at once, offline;
5. the record: when it was made, hashes of the log and the rules, the version,
   and what a rehearsal does and does not show.

Request text, argument values and customer IDs are left out of the page unless
``values`` is set (``--show-values``, or the made-up demo). Without them the
page still carries the tool, time, amount, agent and outcome of each action, and
customers as numbers so rate rules still work.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any, Mapping, Sequence

from . import scan_page
from .rehearse import money, short_day, span

_e = scan_page._e
MAX_EMBED = 50_000      # actions carried for "try a rule"; beyond this the box is off
EFFECT = {   # effect -> (css class, chip text, verb for counts)
    "block": ("blk", "Stops the action", "stopped"),
    "human": ("hum", "Sends it to a person", "to a person"),
    "allow": ("alw", "Lets it through", "let through"),
}
DEMO_TRIES = (
    "refunds over $100 need a human",
    "anything over $400 needs a human",
    "no more than 2 refunds per customer per day",
    "cancel_subscription where agent == email-agent -> human",
    "block refunds when the customer says guests",
)


def _code(rule: str) -> str:
    """A parsed rule as HTML, with the arrow kept on one line."""
    return _e(rule).replace(" -&gt; ", ' <span class="nb">-&gt;</span> ')


def _ticks(top: int) -> list[int]:
    """Clean y-axis steps that reach past the tallest column: 0, 50, 100, 150."""
    top = max(top, 1)
    step = 1
    while True:
        for m in (1, 2, 5):
            if top / (step * m) <= 4:
                s = step * m
                return [s * i for i in range(0, -(-top // s) + 1)]
        step *= 10


def _scale(top: int) -> tuple[list[int], float]:
    """Ticks up to the tallest column, and a scale a little above it, so no headroom is wasted."""
    room = max(top, 1) * 1.1
    ticks = [t for t in _ticks(top) if t <= room]
    return ticks, max(room, ticks[-1])


def _weekday(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d:%a}, {d:%b} {d.day}"


def _axis_labels(days: Sequence[str]) -> list[str]:
    """The first day and each Monday. The month is named on the first label of each month."""
    out, month = [], None
    for i, iso in enumerate(days):
        d = date.fromisoformat(iso)
        if i == 0 or d.weekday() == 0:
            out.append(f"{d:%b} {d.day}" if d.month != month else str(d.day))
            month = d.month
        else:
            out.append("")
    return out


def _timeline(doc: Mapping[str, Any], notes: Mapping[str, str]) -> str:
    """Two panels on one day axis: every action above the line, what the rules caught below it.

    The lower panel has its own scale, so a handful of caught actions stays
    visible next to days with a hundred or more. Both scales are labelled."""
    cur = doc["currency"]
    days = doc["days"]
    up_ticks, up = _scale(max(d["actions"] for d in days))
    dn_ticks, dn = _scale(max(d["blocked"] + d["human"] for d in days))
    peak = max(range(len(days)), key=lambda i: (days[i]["actions"], -i))
    first_note = next(iter(notes.values()), None)
    labels = _axis_labels([d["date"] for d in days])
    grid_up = "".join(f'<span class="tick" style="--y:{t / up:.4f}"><span>{t:,}</span></span>' for t in up_ticks)
    grid_dn = "".join(f'<span class="tick" style="--y:{t / dn:.4f}"><span>{t:,}</span></span>'
                      for t in dn_ticks[1:])
    cols, rows = [], []
    for i, d in enumerate(days):
        caught = d["blocked"] + d["human"]
        stake = d["amount_blocked"] + d["amount_human"]
        segs = "".join(f'<span class="seg {cls}" style="flex-grow:{n}"></span>'
                       for cls, n in (("blk", d["blocked"]), ("hum", d["human"])) if n)
        label = (f'{_weekday(d["date"])}: {d["actions"]:,} actions, {d["blocked"]} stopped, '
                 f'{d["human"]} to a person' + (f", {money(stake, cur)} at stake" if stake else ""))
        extra = f'<span class="cap">{d["actions"]:,}</span>' if i == peak else ""
        note = notes.get(d["date"])
        if note:
            extra += (f'<span class="note{"" if note == first_note else " minor"}'
                      f'{" over-cap" if i == peak else ""}">{_e(note)}</span>')
        cols.append(
            f'<li class="col{" noted" if note else ""}" tabindex="{0 if i == peak else -1}" aria-label="{_e(label)}" '
            f'data-day="{_e(_weekday(d["date"]))}" data-n="{d["actions"]}" data-b="{d["blocked"]}" '
            f'data-h="{d["human"]}" data-m="{_e(money(stake, cur) if stake else "")}" '
            f'style="--t:{d["actions"] / up:.4f};--c:{caught / dn:.4f}">'
            f'<span class="up"><span class="stack"></span>{extra}</span>'
            f'<span class="x">{_e(labels[i])}</span>'
            f'<span class="dn"><span class="drop">{segs}</span></span></li>')
        rows.append(f'<tr><th scope="row">{_e(_weekday(d["date"]))}</th><td class="num">{d["actions"]:,}</td>'
                    f'<td class="num">{d["blocked"]}</td><td class="num">{d["human"]}</td>'
                    f'<td class="num">{_e(money(stake, cur) if stake else "-")}</td></tr>')
    total = doc["totals"]
    return f"""
  <section class="block timeline" aria-labelledby="tl">
    <div class="head">
      <h2 id="tl">Every action, day by day</h2>
      <p>Above the line, everything the agent did each day. Below it, on its own scale, what the rules would
      have caught. Hover a day, or focus the chart and use the arrow keys.</p>
    </div>
    <ul class="legend" aria-label="Legend">
      <li><span class="key all"></span>All actions <strong>{total['actions']:,}</strong></li>
      <li><span class="key blk"></span>Stopped <strong>{total['blocked']:,}</strong></li>
      <li><span class="key hum"></span>Sent to a person <strong>{total['human']:,}</strong></li>
    </ul>
    <div class="chart main" data-chart>
      <div class="grid g-up" aria-hidden="true">{grid_up}</div>
      <div class="grid g-dn" aria-hidden="true">{grid_dn}</div>
      <p class="axis-t t-up" aria-hidden="true">Actions</p>
      <p class="axis-t t-dn" aria-hidden="true">Caught</p>
      <ol class="cols" style="--n:{len(days)}" role="list" aria-label="Actions per day, {_e(span(doc))}">{''.join(cols)}</ol>
      <div class="tip" role="status" aria-live="polite" hidden></div>
    </div>
    <details class="numbers">
      <summary><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M6 3.5 10.5 8 6 12.5"/></svg>Show the numbers</summary>
      <div class="scroll"><table>
        <thead><tr><th scope="col">Day</th><th scope="col" class="num">Actions</th><th scope="col" class="num">Stopped</th>
        <th scope="col" class="num">To a person</th><th scope="col" class="num">At stake</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table></div>
    </details>
  </section>"""


def _strip(per_day: Sequence[int], effect: str, days: Sequence[Mapping[str, Any]]) -> str:
    top = max(per_day) or 1
    cols = []
    for n, d in zip(per_day, days):
        tip = f'{_weekday(d["date"])}: {n}'
        cols.append(f'<span class="s" data-tip="{_e(tip)}" style="--t:{n / top:.4f}"{"" if n else " data-zero"}></span>')
    peak = max(range(len(per_day)), key=lambda i: (per_day[i], -i))
    words = f'Most on {short_day(days[peak]["date"])}: {per_day[peak]}' if per_day[peak] else "None in this window"
    return (f'<div class="strip {EFFECT[effect][0]}" style="--n:{len(per_day)}" role="img" aria-label="{_e(words)}">{"".join(cols)}</div>'
            f'<p class="strip-note">{_e(words)}</p>')


def _example(a: Mapping[str, Any], cur: str, values: bool) -> str:
    amount = money(a["amount"], cur, cents=True) if a["amount"] is not None else ""
    said = ""
    if values and a.get("request"):
        text = " ".join(str(a["request"]).split())
        said = f'<q>{_e(text if len(text) <= 140 else text[:137] + "...")}</q>'
    return (f'<li><span class="ex-id">{_e(a["id"])}</span>'
            f'<time datetime="{_e(a["time"])}">{_e(short_day(a["day"]))} {_e(a["time"][11:16])}</time>'
            f'<code>{_e(a["tool"])}</code><span class="ex-amt">{_e(amount)}</span>{said}</li>')


def _rules(doc: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]], values: bool) -> str:
    cur = doc["currency"]
    overlap: dict[str, list[tuple[str, int]]] = {}
    for o in doc["overlap"]:
        a, b = o["rules"]
        overlap.setdefault(a, []).append((b, o["actions"]))
        overlap.setdefault(b, []).append((a, o["actions"]))
    rows = []
    for r in doc["rules"]:
        cls, _, verb = EFFECT[r["effect"]]
        read_as = ""
        if r["english"] or r["parsed"] != r["text"]:
            read_as = (f'<p class="read"><span>Throttle read it as</span><code>{_code(r["parsed"])}</code></p>')
        else:
            read_as = '<p class="read"><span>Written in the rule language. Read exactly as written.</span></p>'
        shared = "".join(f"<li>{n:,} also match {_e(other)}</li>" for other, n in overlap.get(r["id"], []))
        shared_html = (f'<ul class="shared">{shared}</ul>' if shared else
                       '<p class="shared">No action here matches another rule.</p>' if len(doc["rules"]) > 1 else "")
        warn = ("" if r["tools_in_log"] else
                '<p class="warn">No action in this log uses that tool. Check the name.</p>')
        examples = "".join(_example(by_id[k], cur, values) for k in r["examples"] if k in by_id)
        ex_html = (f'<div class="examples"><p class="ex-h">{"Largest" if r["amount"] else "First"} matches</p>'
                   f'<ol>{examples}</ol></div>') if examples else ""
        amount = (f'<p class="fig"><strong>{_e(money(r["amount"], cur))}</strong> at stake</p>'
                  if r["amount"] else '<p class="fig muted">No money moved</p>')
        rows.append(f"""
      <article class="rule {cls}" aria-labelledby="{_e(r['id'])}-t">
        <div class="r-what">
          <h3 id="{_e(r['id'])}-t"{'' if r['english'] else ' class="as-code"'}><span class="rid">{_e(r['id'])}</span> {_e(r['text']) if r['english'] else _code(r['text'])}</h3>
          {read_as}{warn}{shared_html}
        </div>
        <div class="r-did">
          <div class="figs">
            <p class="fig"><strong>{r['matched']:,}</strong> {'action' if r['matched'] == 1 else 'actions'} {_e(verb)}</p>
            {amount}
          </div>
          {_strip(r['per_day'], r['effect'], doc['days'])}
          {ex_html}
        </div>
      </article>""")
    return f"""
  <section class="block" aria-labelledby="rules">
    <div class="head">
      <h2 id="rules">What each rule would have done</h2>
      <p>Each rule on its own, against every action in the log. One action can match more than one rule.
      When it does, allow wins, then block, then a person.</p>
    </div>
    <div class="rules">{''.join(rows)}
    </div>
  </section>"""


def _embed(doc: Mapping[str, Any], actions: Sequence[Mapping[str, Any]], values: bool,
           tries: Sequence[str]) -> str:
    days = [d["date"] for d in doc["days"]]
    index = {d: i for i, d in enumerate(days)}
    tools: list[str] = []
    agents: list[str] = []
    outcomes: list[str] = []
    customers: dict[str, int] = {}

    def slot(table: list[str], value: str | None) -> int | None:
        if value is None:
            return None
        if value not in table:
            table.append(value)
        return table.index(value)

    rows = []
    for a in actions:
        c = a.get("customer")
        if c is not None:
            customers.setdefault(c, len(customers))
        row: list[Any] = [a["id"], index[a["day"]], a["hour"], a["time"][11:16], slot(tools, a["tool"]),
                          a["amount"], customers.get(c) if c is not None else None,
                          slot(agents, a.get("agent")), slot(outcomes, a.get("outcome"))]
        if values:
            row += [a.get("request"), a.get("arguments") or {}]
        rows.append(row)
    data = {
        "values": values, "currency": doc["currency"], "days": days,
        "dayLabels": [_weekday(d) for d in days], "shortDays": [short_day(d) for d in days],
        "tools": tools, "agents": agents, "outcomes": outcomes,
        "customers": list(customers) if values else None, "rows": rows,
        "totals": [d["actions"] for d in doc["days"]],
        "command": "throttle rehearse --demo" if doc["demo"] else f'throttle rehearse {doc["source"]["name"] or "actions.jsonl"}',
        "tries": list(tries),
    }
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return text.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _try(doc: Mapping[str, Any], actions: Sequence[Mapping[str, Any]], values: bool) -> str:
    n = len(actions)
    if n > MAX_EMBED:
        return f"""
  <section class="try off" aria-labelledby="try">
    <h2 id="try">Try a rule</h2>
    <p>This log has {n:,} actions, more than the {MAX_EMBED:,} a page can carry. Use the command line:
    <code>throttle rehearse {_e(doc['source']['name'] or 'actions.jsonl')} --rule "..."</code></p>
  </section>"""
    tries = DEMO_TRIES if doc["demo"] else [r["text"] for r in doc["rules"]][:3]
    chips = "".join(f'<li><button type="button" class="try-chip" data-rule="{_e(t)}">{_e(t)}</button></li>'
                    for t in tries)
    held = ("It carries the made-up request text, so request conditions work." if doc["demo"] else
            "It carries request text and argument values, because it was made with --show-values." if values else
            "It carries tools, times, amounts, agents and outcomes. Request text, argument values and customer "
            "IDs were left out, so rules that test them need a page made with --show-values.")
    cols = "".join(f'<span class="tc" data-i="{i}"><span class="tu"><span class="ghost" style="--t:0"></span></span>'
                   f'<span class="td"><span class="hit" style="--t:0"></span></span></span>'
                   for i in range(len(doc["days"])))
    return f"""
  <section class="try" aria-labelledby="try">
    <div class="try-in">
      <div class="try-head">
        <h2 id="try">Try a rule</h2>
        <p>Write it in plain English or in the rule language. It runs on the {n:,} actions inside this page, in
        your browser. {_e(held)}</p>
      </div>
      <form class="try-form" autocomplete="off" onsubmit="return false">
        <label for="rule-in" class="sr">Rule</label>
        <input id="rule-in" type="text" spellcheck="false" autocapitalize="off" maxlength="500"
          value="{_e(tries[0] if tries else '')}" placeholder="refunds over $100 need a human" aria-describedby="rule-read">
      </form>
      <ul class="try-chips" aria-label="Rules to try">{chips}</ul>
      <p id="rule-read" class="rule-read" aria-live="polite">Type a rule, or pick one above, to see what it would have caught.</p>
      <div class="try-out" hidden>
        <div class="try-top">
        <p class="try-figs"><strong class="tf-n">0</strong> <span class="tf-w">actions</span><span class="tf-m"></span></p>
        <button type="button" class="copy-cmd" hidden><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg><span>Copy as a command</span></button>
        </div>
        <div class="tstrip" style="--n:{len(doc['days'])}" aria-hidden="true">{cols}</div>
        <p class="tmax" aria-hidden="true"></p>
        <p class="tstrip-x" aria-hidden="true"><span>{_e(short_day(doc['days'][0]['date']))}</span><span>{_e(short_day(doc['days'][-1]['date']))}</span></p>
        <ol class="try-list"></ol>
        <p class="try-more"></p>
      </div>
    </div>
    <script type="application/json" id="rehearse-data">{_embed(doc, actions, values, tries)}</script>
  </section>"""


def _record(doc: Mapping[str, Any], values: bool) -> str:
    made = datetime.fromisoformat(doc["made"])
    t = doc["totals"]
    rules = "".join(f"<li><span>{_e(r['id'])}</span><code>{_code(r['parsed'])}</code></li>" for r in doc["rules"])
    notes = [
        "Throttle checked every rule against every action in the log, in time order. A rate rule such as "
        "“per customer per day > 3” lets the first three through and catches the ones after. When an action "
        "matches several rules, an allow rule wins, then block, then a person.",
        "Money at stake is the sum of the amounts on the actions the rules caught, in the log's own currency. "
        "Actions without an amount count as zero.",
        "This shows what these rules would have matched in this log. It does not show what the agent or the "
        "customer would have done next, and it does not show that the rules are right. Read the examples "
        "before you switch a rule on.",
    ]
    if doc["demo"]:
        notes.insert(0, "Every action, customer, message and amount on this page is made up, to show how a "
                        "rehearsal works. No real agent was involved and nothing was stopped.")
    elif values:
        notes.append("This page holds request text and argument values, because it was made with "
                     "--show-values. Check it before you share it.")
    else:
        notes.append("Request text, argument values and customer IDs are not in this page.")
    notes.append("Run the same log and rules again to check this record: the hashes and counts will match.")
    return f"""
  <section class="record" aria-labelledby="rec">
    <div class="head">
      <h2 id="rec">What this record shows</h2>
      <p>Keep this file with the change it tested. It says what was replayed, when, and with which rules.</p>
    </div>
    <dl class="facts">
      <div><dt>Made</dt><dd><time datetime="{_e(doc['made'])}">{_e(f"{made:%B} {made.day}, {made.year}, {made:%H:%M} UTC")}</time></dd></div>
      <div><dt>Throttle</dt><dd>{_e(doc['throttle'] or 'unknown')}</dd></div>
      <div><dt>Window</dt><dd>{_e(span(doc))} · {doc['window']['days']} days · {t['actions']:,} actions</dd></div>
      <div class="wide"><dt>Action log</dt><dd>{_e(doc['source']['name'] or 'stdin')}<code class="hash">sha256 {_e(doc['source']['sha256'] or '-')}</code></dd></div>
      <div class="wide"><dt>Rules</dt><dd><ol class="parsed">{rules}</ol><code class="hash">sha256 {_e(doc['rules_sha256'])}</code></dd></div>
    </dl>
    <div class="notes">{''.join(f'<p>{_e(p)}</p>' for p in notes)}</div>
    <p class="print-row"><button type="button" class="print">Print or save as PDF</button></p>
  </section>"""


def _headline(doc: Mapping[str, Any]) -> tuple[str, str]:
    t = doc["totals"]
    cur = doc["currency"]
    n = len(doc["rules"])
    these = "This rule" if n == 1 else f"These {n} rules"
    if t["blocked"]:
        title = (f'{these} would have <span class="hl">stopped {t["blocked"]:,}</span> of '
                 f'{t["actions"]:,} actions')
        if t["human"]:
            title += f' and sent <span class="hh">{t["human"]:,}</span> more to a person'
    elif t["human"]:
        title = f'{these} would have sent <span class="hh">{t["human"]:,}</span> of {t["actions"]:,} actions to a person'
    elif t["allowed"]:
        title = f"{these} would have let {t['allowed']:,} of {t['actions']:,} actions through and stopped none"
    else:
        title = f"{these} would not have touched any of the {t['actions']:,} actions"
    lead = ""
    if t["at_stake"]:
        lead = f"{_e(money(t['at_stake'], cur))} was at stake from {_e(span(doc))}. "
    else:
        lead = f"The log runs {_e(span(doc))}. "
    lead += "Throttle replayed what the agent already did. Nothing was run, sent or changed."
    return title + ".", lead


def render(doc: Mapping[str, Any], actions: Sequence[Mapping[str, Any]], *, values: bool = False,
           notes: Mapping[str, str] | None = None) -> str:
    """Return the full HTML page for a ``throttle.rehearse/1`` report and the actions it replayed."""
    by_id = {a["id"]: a for a in actions}
    title, lead = _headline(doc)
    demo = bool(doc["demo"])
    made = datetime.fromisoformat(doc["made"])
    version = f"Throttle {doc['throttle']}" if doc["throttle"] else "Throttle"
    flag = '<span class="flag">Made-up demo data</span>' if demo else ""
    facts = (f'<span>{_e(doc["source"]["name"] or "actions")}</span><span>{doc["totals"]["actions"]:,} actions</span>'
             f'<span>{len(doc["rules"])} {"rule" if len(doc["rules"]) == 1 else "rules"}</span>'
             f'<span>{_e(span(doc))}</span>')
    body = "".join([_timeline(doc, notes or {}), _rules(doc, by_id, values), _try(doc, actions, values),
                    _record(doc, values)])
    script = scan_page._asset("rehearse.js").decode("utf-8")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>Rule rehearsal · {_e(span(doc))} · Throttle</title>
<style>
@font-face {{ font-family: "Archivo Wide"; src: url("{scan_page._font('archivo-wide-latin.woff2')}") format("woff2"); font-weight: 400 800; font-display: block; }}
@font-face {{ font-family: "Hanken Grotesk"; src: url("{scan_page._font('hanken-grotesk-latin.woff2')}") format("woff2"); font-weight: 400 700; font-display: block; }}
@font-face {{ font-family: "JetBrains Mono"; src: url("{scan_page._font('jetbrains-mono-latin.woff2')}") format("woff2"); font-weight: 100 800; font-display: block; }}
{scan_page._CSS}
{_CSS}{_DEMO_PRINT if demo else ""}
</style>
</head>
<body>
<header class="bar">
  <div class="wrap">
    <a href="https://www.throttle-pro.com" rel="noreferrer">{scan_page._logo()}</a>
    <p>Rule rehearsal · <time datetime="{_e(doc['made'])}">{_e(f"{made:%B} {made.day}, {made.year}")}</time></p>
  </div>
</header>
<main class="wrap">
  <section class="intro">
    <p class="meta">{flag}{facts}</p>
    <h1>{title}</h1>
    <p class="lead">{lead}</p>
  </section>
{body}
</main>
<footer class="wrap foot">
  <p>Made by {_e(version)} on your machine. Nothing was sent anywhere.</p>
  <p><a href="https://www.throttle-pro.com" rel="noreferrer">throttle-pro.com</a></p>
</footer>
<p class="sr" aria-live="polite" id="said"></p>
<script>{script}</script>
<script>{_JS}</script>
</body>
</html>
"""


_DEMO_PRINT = """
@page { @top-left { content: "Made-up demo data \\00B7  Throttle rule rehearsal"; font: 9pt sans-serif; color: #A82510; } }
"""


_JS = r"""
(function () {
  'use strict';
  var still = matchMedia('(prefers-reduced-motion: reduce)').matches;

  // Day columns: one tooltip per chart, on hover and on keyboard focus.
  document.querySelectorAll('.chart[data-chart]').forEach(function (chart) {
    var cols = [].slice.call(chart.querySelectorAll('.col')), tip = chart.querySelector('.tip');
    function line(value, label) {
      var p = document.createElement('p'), b = document.createElement('strong');
      b.textContent = value; p.appendChild(b); p.appendChild(document.createTextNode(' ' + label)); return p;
    }
    function show(col) {
      cols.forEach(function (c) { c.classList.toggle('on', c === col); });
      tip.textContent = '';
      var h = document.createElement('p'); h.className = 'tip-d'; h.textContent = col.dataset.day; tip.appendChild(h);
      tip.appendChild(line(Number(col.dataset.n).toLocaleString('en-US'), 'actions'));
      if (+col.dataset.b) tip.appendChild(line(col.dataset.b, 'stopped')).classList.add('t-b');
      if (+col.dataset.h) tip.appendChild(line(col.dataset.h, 'to a person')).classList.add('t-h');
      if (col.dataset.m) tip.appendChild(line(col.dataset.m, 'at stake'));
      tip.hidden = false;
      var box = chart.getBoundingClientRect(), r = col.getBoundingClientRect();
      var x = r.left - box.left + r.width / 2, w = tip.offsetWidth;
      tip.style.left = Math.max(0, Math.min(box.width - w, x - w / 2)) + 'px';
    }
    function hide() { tip.hidden = true; cols.forEach(function (c) { c.classList.remove('on'); }); }
    cols.forEach(function (col, i) {
      col.addEventListener('pointerenter', function () { show(col); });
      col.addEventListener('focus', function () { show(col); });
      col.addEventListener('keydown', function (ev) {
        var j = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: cols.length - 1 }[ev.key];
        if (j === undefined) return;
        ev.preventDefault();
        j = Math.max(0, Math.min(cols.length - 1, j));
        cols.forEach(function (c, k) { c.tabIndex = k === j ? 0 : -1; });
        cols[j].focus();
      });
    });
    chart.addEventListener('pointerleave', hide);
    chart.addEventListener('focusout', function (ev) { if (!chart.contains(ev.relatedTarget)) hide(); });
  });

  // Rule strips: the day and count under the pointer.
  document.querySelectorAll('.strip').forEach(function (strip) {
    var note = strip.nextElementSibling, base = note.textContent;
    strip.querySelectorAll('.s').forEach(function (s) {
      s.addEventListener('pointerenter', function () { note.textContent = s.dataset.tip; });
    });
    strip.addEventListener('pointerleave', function () { note.textContent = base; });
  });

  var table = document.querySelector('.numbers');
  if (table) window.addEventListener('beforeprint', function () { table.open = true; });
  var printBtn = document.querySelector('.print');
  if (printBtn) printBtn.addEventListener('click', function () { window.print(); });

  // Try a rule.
  var holder = document.getElementById('rehearse-data');
  if (!holder || !window.ThrottleRules) return;
  var D = JSON.parse(holder.textContent), R = window.ThrottleRules;
  var actions = R.decode(D);
  var input = document.getElementById('rule-in'), read = document.getElementById('rule-read');
  var out = document.querySelector('.try-out'), list = document.querySelector('.try-list');
  var more = document.querySelector('.try-more'), copy = document.querySelector('.copy-cmd');
  var nEl = document.querySelector('.tf-n'), wEl = document.querySelector('.tf-w'), mEl = document.querySelector('.tf-m');
  var tcs = [].slice.call(document.querySelectorAll('.tc'));
  var top = Math.max.apply(null, D.totals.concat([1]));
  tcs.forEach(function (c, i) { c.querySelector('.ghost').style.setProperty('--t', (D.totals[i] / top).toFixed(4)); });
  var tmax = document.querySelector('.tmax');
  var SYMBOLS = { USD: '$', EUR: '\u20ac', GBP: '\u00a3', CAD: 'CA$', AUD: 'A$', JPY: '\u00a5', INR: '\u20b9' };
  function money(v, cents) {
    var whole = !cents && !(Math.abs(v) > 0 && Math.abs(v) < 100 && v !== Math.round(v));
    var s = v.toLocaleString('en-US', { minimumFractionDigits: whole ? 0 : 2, maximumFractionDigits: whole ? 0 : 2 });
    return SYMBOLS[D.currency] ? SYMBOLS[D.currency] + s : s + ' ' + D.currency;
  }
  var VERB = { block: 'stopped', human: 'to a person', allow: 'let through' };
  function needsValues(rule) {
    return rule.where.some(function (c) {
      return c.field === 'request' || c.field === 'customer' || c.field.indexOf('arguments.') === 0;
    });
  }
  function say(text, cls) { read.textContent = ''; read.className = 'rule-read' + (cls ? ' ' + cls : '');
    if (typeof text === 'string') read.textContent = text; else read.appendChild(text); }
  // A half-typed rule keeps the last result on screen, dimmed, so nothing jumps while you type.
  function stale() { copy.hidden = true; if (!out.hidden) { out.classList.add('stale'); out.setAttribute('aria-hidden', 'true'); } }
  function sayError(message) {
    var at = message.lastIndexOf('rule language: ');
    if (at === -1) { say(message, 'bad'); return; }
    var frag = document.createDocumentFragment(), code = document.createElement('code');
    frag.appendChild(document.createTextNode(message.slice(0, at + 15)));
    code.textContent = message.slice(at + 15); frag.appendChild(code);
    say(frag, 'bad');
  }
  var timer = null, current = null;
  function run() {
    var text = input.value.trim();
    current = null;
    if (!text) { out.hidden = true; copy.hidden = true;
      say('Type a rule, or pick one above, to see what it would have caught.'); return; }
    var rule;
    try { rule = R.read(text, D.tools); }
    catch (e) {
      if (!(e instanceof R.RuleError)) throw e;
      stale(); sayError(e.message); return;
    }
    if (!D.values && needsValues(rule)) {
      stale();
      say('This page was saved without request text, argument values and customer IDs, so it cannot test ' +
          'that condition. Run throttle rehearse with --show-values to include them.', 'bad');
      return;
    }
    var frag = document.createDocumentFragment(), lab = document.createElement('span'), code = document.createElement('code');
    lab.textContent = rule.english ? 'Read as ' : 'Rule ';
    rule.parsed.split(' -> ').forEach(function (part, i) {
      if (i) { var nb = document.createElement('span'); nb.className = 'nb'; nb.textContent = '->';
        code.appendChild(document.createTextNode(' ')); code.appendChild(nb); code.appendChild(document.createTextNode(' ')); }
      code.appendChild(document.createTextNode(part));
    });
    frag.appendChild(lab); frag.appendChild(code);
    say(frag, 'ok');
    var hit = R.matches(rule, actions), rows = [], per = D.days.map(function () { return 0; }), sum = 0;
    actions.forEach(function (a, i) { if (hit[i]) { rows.push(a); per[a.day]++; sum += a.amount || 0; } });
    current = text;
    out.hidden = false; copy.hidden = false; out.removeAttribute('aria-hidden');
    out.className = 'try-out e-' + rule.effect;
    nEl.textContent = rows.length.toLocaleString('en-US');
    wEl.textContent = (rows.length === 1 ? 'action ' : 'actions ') + VERB[rule.effect];
    mEl.textContent = sum ? money(Math.round(sum * 100) / 100) + ' at stake' : '';
    var peak = Math.max.apply(null, per.concat([1]));
    tcs.forEach(function (c, i) { c.querySelector('.hit').style.setProperty('--t', (per[i] / peak).toFixed(4)); });
    tmax.textContent = 'Caught, up to ' + peak + ' a day';
    rows.sort(function (x, y) { return (y.amount || 0) - (x.amount || 0); });
    list.textContent = '';
    rows.slice(0, 6).forEach(function (a) {
      var li = document.createElement('li');
      [['ex-id', a.id], ['when', D.shortDays[a.day] + ' ' + a.clock], ['tool', a.tool],
       ['ex-amt', a.amount === null ? '' : money(a.amount, true)]].forEach(function (p) {
        var s = document.createElement(p[0] === 'tool' ? 'code' : 'span'); s.className = p[0]; s.textContent = p[1]; li.appendChild(s);
      });
      if (a.request) { var q = document.createElement('q'); var t = a.request.replace(/\s+/g, ' ');
        q.textContent = t.length > 140 ? t.slice(0, 137) + '...' : t; li.appendChild(q); }
      list.appendChild(li);
    });
    more.textContent = rows.length > 6 ? 'Largest 6 of ' + rows.length.toLocaleString('en-US') + ' shown.' :
      rows.length ? '' : 'Nothing in this log matches. That can be right: check the tool name and the numbers.';
    document.getElementById('said').textContent = rows.length + ' ' + wEl.textContent;
  }
  if (input.value) run();
  input.addEventListener('input', function () { clearTimeout(timer); timer = setTimeout(run, still ? 0 : 90); });
  document.querySelectorAll('.try-chip').forEach(function (b) {
    b.addEventListener('click', function () { input.value = b.dataset.rule; run(); input.focus(); });
  });
  copy.addEventListener('click', function () {
    if (!current) return;
    var cmd = D.command + " --rule '" + current.replace(/'/g, "'\\''") + "'", label = copy.querySelector('span');
    function done(word) { label.textContent = word; document.getElementById('said').textContent = word;
      setTimeout(function () { label.textContent = 'Copy as a command'; }, 1600); }
    if (navigator.clipboard && window.isSecureContext !== false) {
      navigator.clipboard.writeText(cmd).then(function () { done('Copied'); }, function () { input.value = cmd; input.select(); done('Selected'); });
    } else { done('Copy failed'); }
  });
})();
"""


_CSS = r"""
:root { --pass: #918280; --plot: 240px; }
.nb { white-space: nowrap; }
.intro { padding: clamp(40px, 6vw, 80px) 0 clamp(32px, 4vw, 48px); }
.meta { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 24px; font: 500 .8125rem/1.4 var(--mono); color: var(--soft); }
.flag { display: inline-flex; align-items: center; gap: 8px; padding: 4px 12px 4px 10px; border-radius: 99px;
  background: var(--tint); color: var(--red-ink); font: 700 .8125rem/1.3 var(--body); }
.flag::before { content: ""; width: 7px; height: 7px; border-radius: 99px; background: var(--red); }
.intro h1 { margin-top: 22px; max-width: 24ch; font-size: clamp(1.875rem, 3.9vw, 3.5rem); line-height: 1.06; letter-spacing: -.03em; }
.hl { color: var(--red-ink); }
.lead { max-width: 44em; }

.timeline { padding-top: clamp(36px, 4vw, 56px); }
.legend { display: flex; flex-wrap: wrap; gap: 8px 28px; margin: -8px 0 22px; font-size: .9375rem; color: var(--soft); }
.legend li { display: flex; align-items: center; gap: 8px; }
.legend strong { color: var(--ink); font-weight: 600; }
.key { width: 12px; height: 12px; border-radius: 3px; }
.key.blk, .seg.blk, .strip.blk .s { background: var(--red); }
.key.hum, .seg.hum, .strip.hum .s { background: var(--ink); }
.key.pass, .seg.pass { background: var(--pass); }
.strip.alw .s { background: #2F6B45; }

.key.all { background: var(--pass); }
.chart { --plot2: 112px; --lane: 30px; position: relative; padding: 48px 0 28px 44px; }
.grid { position: absolute; left: 44px; right: 0; pointer-events: none; }
.g-up { top: 48px; height: var(--plot); }
.g-dn { top: calc(48px + var(--plot) + var(--lane)); height: var(--plot2); }
.tick { position: absolute; left: 0; right: 0; border-top: 1px solid var(--line-2); }
.g-up .tick { bottom: calc(var(--y) * 100%); }
.g-dn .tick { top: calc(var(--y) * 100%); }
.g-up .tick:first-child { border-top-color: var(--ink); }
.tick span { position: absolute; right: calc(100% + 10px); top: -.7em; font: 500 .75rem/1.4 var(--mono); color: var(--soft); }
.axis-t { position: absolute; left: 0; font: 600 .6875rem/1 var(--body); color: var(--soft); }
.t-up { top: 14px; }
.t-dn { top: calc(48px + var(--plot) + var(--lane) + var(--plot2) + 10px); }
.g-dn::before { content: ""; position: absolute; left: 0; right: 0; top: 0; border-top: 1px solid var(--ink); }
.cols { position: relative; display: grid; grid-template-columns: repeat(var(--n, 30), minmax(0, 1fr)); }
.col { position: relative; display: grid; grid-template-columns: minmax(0, 1fr); grid-template-rows: var(--plot) var(--lane) var(--plot2); border-radius: 6px;
  outline: none; cursor: default; transition: background-color 120ms var(--out); }
.col::before { content: ""; position: absolute; inset: -48px 0 0; }
.col.on, .col:focus-visible { background: rgb(28 20 18 / .05); }
.col:focus-visible { box-shadow: 0 0 0 2px var(--focus); }
.up, .dn { position: relative; display: flex; justify-content: center; }
.up { align-items: flex-end; }
.dn { align-items: flex-start; }
.stack { display: block; width: min(64%, 22px); height: calc(var(--t) * 100%); border-radius: 4px 4px 0 0; background: var(--pass); }
.col.on .stack { background: #7E6F6B; }
.drop { display: flex; flex-direction: column; gap: 2px; width: min(64%, 22px); height: calc(var(--c) * 100%); padding-top: 2px; }
.seg { display: block; min-height: 3px; flex-basis: 0; }
.drop > .seg:last-child { border-radius: 0 0 4px 4px; }
.cap { position: absolute; bottom: calc(var(--t) * 100% + 6px); left: 50%; transform: translateX(-50%);
  font: 600 .8125rem/1 var(--body); white-space: nowrap; }
.note { position: absolute; top: -40px; left: calc(50% - .5px); padding: 0 0 0 8px; font: 600 .8125rem/1 var(--body);
  white-space: nowrap; }
.note::before { content: ""; position: absolute; left: 0; top: 0; width: 1px; height: calc((1 - var(--t)) * var(--plot) + 40px - 8px);
  background: var(--ink); }
.note.over-cap::before { height: calc((1 - var(--t)) * var(--plot) + 40px - 26px); }
.note.minor { color: var(--soft); font-weight: 500; }
.note.minor::before { background: var(--line); }
.x { align-self: center; justify-self: center; font: 500 .75rem/1 var(--mono); color: var(--soft); white-space: nowrap; }
.tip { position: absolute; top: -8px; z-index: 2; min-width: 168px; padding: 12px 14px; border-radius: 10px; background: var(--white);
  border: 1px solid var(--line); box-shadow: 0 8px 24px -8px rgb(28 20 18 / .22); pointer-events: none; font-size: .875rem; }
.tip p { display: flex; align-items: baseline; gap: 6px; color: var(--soft); }
.tip p + p { margin-top: 2px; }
.tip strong { color: var(--ink); font-weight: 650; font-size: 1rem; }
.tip .tip-d { color: var(--ink); font-weight: 600; margin-bottom: 6px; }
.tip .t-b::before, .tip .t-h::before { content: ""; width: 10px; height: 2px; align-self: center; background: var(--red); }
.tip .t-h::before { background: var(--ink); }
.numbers { margin-top: 28px; }
.numbers summary { display: inline-flex; align-items: center; gap: 10px; min-height: 40px; padding-right: 4px; cursor: pointer;
  font-weight: 600; font-size: .9375rem; list-style: none; }
.numbers summary::-webkit-details-marker { display: none; }
.numbers summary svg { width: 14px; height: 14px; fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round;
  stroke-linejoin: round; transition: transform 160ms var(--out); }
.numbers[open] summary svg { transform: rotate(90deg); }
@media (hover: hover) { .numbers summary:hover { text-decoration: underline; text-underline-offset: .22em; } }
.numbers table { min-width: 520px; margin-top: 8px; }
.numbers td, .numbers th { padding: 10px 20px 10px 0; font-size: .9375rem; }

.rules { border-top: 1px solid var(--line); }
.rule { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 7fr); gap: 24px 56px; padding: 36px 0; border-bottom: 1px solid var(--line); }

.rid { font: 600 .8125rem/1 var(--mono); color: var(--soft); }
.rule h3.as-code { font: 500 clamp(1rem, 1.5vw, 1.1875rem)/1.45 var(--mono); letter-spacing: 0; overflow-wrap: anywhere; }
.rule h3 .rid { margin-right: .35em; font: 600 .8125rem/1 var(--mono); color: var(--soft); vertical-align: .2em; letter-spacing: 0; }
.rule h3 { font: 600 clamp(1.25rem, 1.9vw, 1.625rem)/1.25 var(--body); letter-spacing: -.01em; }
.read { margin-top: 14px; display: flex; flex-direction: column; gap: 6px; }
.read span { font-size: .8125rem; color: var(--soft); }
.read code { align-self: flex-start; max-width: 100%; padding: 8px 12px; border-radius: 8px; background: var(--white);
  border: 1px solid var(--line); font-size: .8125rem; line-height: 1.5; overflow-wrap: anywhere; }
.warn { margin-top: 12px; color: var(--red-ink); font-weight: 600; font-size: .9375rem; }
.shared { margin-top: 14px; font-size: .875rem; color: var(--soft); }
.figs { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 28px; }
.fig { color: var(--soft); }
.fig strong { font: 500 clamp(1.75rem, 2.6vw, 2.25rem)/1 var(--head); letter-spacing: -.03em; color: var(--ink); margin-right: 4px;
  font-variant-numeric: proportional-nums; }
.rule.blk .figs .fig:first-child strong { color: var(--red-ink); }
.fig.muted { font-size: .9375rem; }
.strip { display: grid; grid-template-columns: repeat(var(--n, 30), minmax(0, 1fr)); align-items: end; height: 44px; margin-top: 20px;
  border-bottom: 1px solid var(--ink); }
.strip .s { display: block; width: min(64%, 14px); justify-self: center; height: calc(var(--t) * 100%); min-height: 2px; border-radius: 2px 2px 0 0; }
.strip .s[data-zero] { background: var(--line-2); min-height: 2px; }
.strip-note { margin-top: 8px; font-size: .8125rem; color: var(--soft); min-height: 1.3em; }
.examples { margin-top: 22px; }
.ex-h { font-size: .8125rem; font-weight: 600; color: var(--soft); margin-bottom: 4px; }
.examples li, .try-list li { display: grid; grid-template-columns: 84px 108px minmax(0, 1fr) auto; gap: 2px 16px; align-items: baseline;
  padding: 10px 0; border-top: 1px solid var(--line-2); font-size: .875rem; }
.ex-id, .examples time, .try-list .when { font: 500 .75rem/1.4 var(--mono); color: var(--soft); }
.examples code, .try-list code { font-size: .8125rem; overflow-wrap: anywhere; }
.ex-amt { text-align: right; font-weight: 600; font-variant-numeric: tabular-nums; }
.examples q, .try-list q { grid-column: 3 / -1; color: var(--soft); quotes: "\201C" "\201D"; }

.try { margin: 8px calc(-1 * min(var(--gut), 40px)) 0; padding: clamp(32px, 4vw, 56px) min(var(--gut), 40px);
  border-radius: 20px; background: var(--night); color: #F3ECE9; }
.try-in { max-width: 1040px; }
.try-head { display: grid; grid-template-columns: minmax(0, 4fr) minmax(0, 7fr); gap: 12px 48px; align-items: start; }
.try h2 { font-size: clamp(1.625rem, 2.6vw, 2.375rem); line-height: 1.05; letter-spacing: -.03em; color: var(--white); }
.try-head p { color: #C9BBB6; padding-top: 4px; }
.try-form { position: relative; margin-top: 32px; }
#rule-in { width: 100%; min-height: 64px; padding: 0 20px; border: 1px solid #4A3A35; border-radius: 14px; background: #221A18;
  color: var(--white); font: 500 clamp(1rem, 1.6vw, 1.25rem)/1.3 var(--body); caret-color: var(--red);
  transition: border-color 160ms var(--out), background-color 160ms var(--out); }
#rule-in::placeholder { color: #9C8C87; }
#rule-in:hover { border-color: #6A5650; }
#rule-in:focus { outline: none; border-color: #FFC09C; background: #261D1B; box-shadow: 0 0 0 3px rgb(255 192 156 / .25); }
#rule-in::selection { background: var(--red); color: var(--ink); }
.copy-cmd { display: inline-flex; align-items: center; gap: 8px; min-height: 36px; padding: 0 14px;
  border: 1px solid #4A3A35; border-radius: 99px; background: transparent; color: #F3ECE9; font: 600 .8125rem/1 var(--body);
  cursor: pointer; transition: background-color 160ms var(--out), transform 120ms var(--out); }
.copy-cmd svg { width: 15px; height: 15px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; }
.copy-cmd:active { transform: scale(.97); }
.copy-cmd[hidden] { display: none; }
.try-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.try-chip { min-height: 36px; padding: 6px 14px; border: 1px solid #43332E; border-radius: 99px; background: transparent; color: #E4D9D5;
  font: 500 .875rem/1.3 var(--body); text-align: left; cursor: pointer; transition: background-color 160ms var(--out), border-color 160ms var(--out), transform 120ms var(--out); }
.try-chip:active { transform: scale(.98); }
@media (hover: hover) { .try-chip:hover, .copy-cmd:hover { background: #2C211E; border-color: #6A5650; } }
.try :focus-visible { outline-color: #FFC09C; }
.rule-read { margin-top: 24px; min-height: 1.5em; color: #C9BBB6; font-size: .9375rem; }
.rule-read.ok { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; }
.rule-read.ok span { color: #C9BBB6; }
.rule-read.ok code { color: var(--white); font-size: .875rem; overflow-wrap: anywhere; }
.rule-read.bad { color: #FFB59E; }
.try-out { margin-top: 20px; padding-top: 24px; border-top: 1px solid #3A2E2B; }
.try-out[hidden] { display: none; }
.try-out.stale { opacity: .35; transition: opacity 160ms var(--out); }
.rule-read.bad code { color: var(--white); font-size: .875rem; }
.try-figs { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 12px; color: #C9BBB6; }
.try-figs strong { font: 500 clamp(2.25rem, 4vw, 3.25rem)/1 var(--head); letter-spacing: -.035em; color: var(--white); font-variant-numeric: proportional-nums; }
.e-block .try-figs strong { color: var(--red); }
.tf-m { font-weight: 600; color: var(--white); }
.tf-w { margin-right: 12px; }
.tf-m:empty { display: none; }
.try-top { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px 24px; }
.tstrip { display: grid; grid-template-columns: repeat(var(--n, 30), minmax(0, 1fr)); margin-top: 28px; }
.tc { display: grid; grid-template-rows: 40px 96px; }
.tu, .td { position: relative; display: flex; justify-content: center; }
.tu { align-items: flex-end; border-bottom: 1px solid #6A5650; }
.td { align-items: flex-start; padding-top: 2px; }
.tc .ghost, .tc .hit { display: block; width: min(64%, 18px); height: calc(var(--t) * 100%); }
.tc .ghost { background: #7A6660; border-radius: 3px 3px 0 0; }
.tc .hit { background: #F3ECE9; border-radius: 0 0 3px 3px; transition: height 220ms var(--out); }
.e-block .tc .hit { background: var(--red); }
.e-allow .tc .hit { background: #8FC7A0; }
.tmax { margin-top: 8px; font: 500 .75rem/1 var(--mono); color: #9C8C87; }
.tstrip-x { display: flex; justify-content: space-between; margin-top: 8px; font: 500 .75rem/1 var(--mono); color: #9C8C87; }
.try-list { margin-top: 20px; }
.try-list li { border-top-color: #3A2E2B; }
.try-list .ex-id, .try-list .when, .try-list q { color: #B5A6A1; }
.try-list code { color: var(--white); }
.try-more { margin-top: 10px; font-size: .875rem; color: #B5A6A1; }
.try.off { padding: 32px; }
.try.off code { color: var(--white); }

.record { padding: clamp(48px, 6vw, 80px) 0 8px; }
.facts { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0 32px; border-top: 1px solid var(--line); margin: 0; }
.facts > div { padding: 16px 0; border-bottom: 1px solid var(--line); min-width: 0; }
.facts .wide { grid-column: 1 / -1; }
.facts dt { font-size: .8125rem; font-weight: 600; color: var(--soft); margin-bottom: 4px; }
.facts dd { margin: 0; }
.hash { display: block; margin-top: 6px; font-size: .75rem; color: var(--soft); overflow-wrap: anywhere; }
.parsed li { display: flex; gap: 12px; padding: 2px 0; }
.parsed span { font: 600 .8125rem/1.6 var(--mono); color: var(--soft); min-width: 2.2em; }
.parsed code { font-size: .8125rem; line-height: 1.6; overflow-wrap: anywhere; }
.notes { margin-top: 28px; max-width: 72ch; color: var(--soft); font-size: .9375rem; }
.notes p + p { margin-top: 10px; }
.print-row { margin-top: 24px; }
.print { min-height: 40px; padding: 0 16px; border: 1px solid var(--ink); border-radius: 99px; background: transparent; color: var(--ink);
  font: 600 .875rem/1 var(--body); cursor: pointer; transition: background-color 160ms var(--out), color 160ms var(--out); }
@media (hover: hover) { .print:hover { background: var(--ink); color: var(--white); } }

@media (max-width: 860px) {
  .rule { grid-template-columns: 1fr; gap: 20px; }
  .try-head { grid-template-columns: 1fr; }
  .facts { grid-template-columns: 1fr 1fr; }
}
@media (max-width: 600px) {
  :root { --plot: 180px; }
  .chart { padding-left: 34px; --plot2: 84px; }
  .grid { left: 34px; }
  .note.minor { display: none; }
  .cap { display: none; }
  .note.over-cap::before { height: calc((1 - var(--t)) * var(--plot) + 40px - 8px); }
  .x { font-size: .6875rem; }
  .examples li, .try-list li { grid-template-columns: auto minmax(0, 1fr) auto; gap: 4px 12px; }
  .examples .ex-id, .try-list .ex-id { grid-area: 1 / 1; }
  .examples time, .try-list .when { grid-area: 1 / 2; }
  .examples .ex-amt, .try-list .ex-amt { grid-area: 1 / 3; }
  .examples code, .try-list code { grid-area: 2 / 1 / 3 / -1; }
  .examples q, .try-list q { grid-column: 1 / -1; }
  .facts { grid-template-columns: 1fr; }
  .try { margin-inline: calc(-1 * var(--gut)); border-radius: 0; padding-inline: var(--gut); }
  .meta { gap: 6px 14px; }
}
@media (prefers-reduced-motion: reduce) { .tc .hit, #rule-in, .try-chip, .copy-cmd, .print { transition: none; } }
@media print {
  .try, .print-row, .numbers summary { display: none; }
  .numbers { display: block; }
  .chart, .strip, .key, .flag { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  .rule, .record, .chart { break-inside: avoid; }
}
"""
