"""The HTML face of ``throttle impact --html``: an agent check you can show someone.

One self-contained page, in the same visual system as ``throttle scan --html``
(fonts and logo embedded, nothing loads from the network). It reads the
``throttle.impact/1`` report and, when given, a context file with the request
text, the tool descriptions, the model names and which tools are high risk.

Like the terminal report, it never shows argument values: only the tool each
model called and the names of arguments whose values changed. Values appear
only when the report was made with ``--show-values``. Request text appears only
when the context file supplies it.

Top to bottom:

1. the verdict: block or pass, and how many requests now take the wrong action;
2. the worst case, side by side, with what each tool does;
3. right answers before and after;
4. every request, with a filter and a replay for live demos;
5. the agent's tools, high-risk ones marked;
6. how the check works, and what it does not do.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any, Mapping, Sequence

from . import scan_page
from .impact import NO_TOOL, SEVERAL_TOOLS, _blocks

_e = scan_page._e

STATUS = {   # status -> (css class, short label, plain sentence)
    "regression": ("bad", "Now wrong", "Right before, wrong with the new model."),
    "unresolved": ("odd", "Still wrong", "Wrong before and after. A wrong baseline cannot pass."),
    "unstable": ("odd", "Unstable", "A model's own runs disagree, so one run would mislead."),
    "changed": ("chg", "New arguments", "Same tool before and after, but some argument values changed."),
    "fix": ("good", "Now right", "Wrong before, right with the new model."),
    "kept": ("same", "Same", "Right before and after."),
}
ORDER = {"regression": 0, "unresolved": 1, "unstable": 2, "changed": 3, "fix": 4, "kept": 5}


def _tool_index(context: Mapping[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for tool in context.get("tools") or []:
        fn = tool.get("function", tool) if isinstance(tool, dict) else {}
        name = fn.get("name")
        if isinstance(name, str):
            out[name] = str(fn.get("description") or "")
    return out


def _base(decision: str) -> str:
    """The tool name without the argument note, e.g. skip_delivery(wrong delivery_id) -> skip_delivery."""
    return decision.split("(", 1)[0]


def _call(decision: str, risky: set[str]) -> str:
    if decision == NO_TOOL:
        return '<span class="none">no tool</span>'
    if decision == SEVERAL_TOOLS:
        return '<span class="none">several tools</span>'
    name = _base(decision)
    note = decision[len(name):]
    flag = ' <span class="risk" title="High-risk tool">high risk</span>' if name in risky else ""
    extra = f'<span class="argnote">{_e(note.strip("()"))}</span>' if note else ""
    return f"<code>{_e(name)}</code>{extra}{flag}"


def _changes(row: Mapping[str, Any], values: bool) -> str:
    """The changed argument names, and with ``--show-values`` their old and new values."""
    items = []
    for c in row.get("changed_arguments") or []:
        text = f'{c["name"]} {c["change"]}'
        if values:
            old = json.dumps(c["current"]) if "current" in c else "missing"
            new = json.dumps(c["candidate"]) if "candidate" in c else "missing"
            text = f'{c["name"]}: {old} → {new}'
        items.append(f"<li>{_e(text)}</li>")
    return f'<ul class="argchg">{"".join(items)}</ul>' if items else ""


def _runs(row: Mapping[str, Any], side: str) -> str:
    """For repeated runs: how often this model gave each answer, e.g. "2 of 3 runs"."""
    info = (row.get("runs") or {}).get(side)
    if not info or info["runs"] < 2:
        return ""
    parts = [f"{name} {n} of {info['runs']} runs" for name, n in info["decisions"].items()]
    parts += [f"{name} varies" for name in info["varies"]]
    return f'<span class="runs">{_e("; ".join(parts))}</span>'


def _blocking_change(row: Mapping[str, Any]) -> bool:
    return row["status"] == "changed" and bool(row.get("high_risk"))


def _describe(decision: str, tools: Mapping[str, str]) -> str:
    if decision == NO_TOOL:
        return "Called no tool, so the request was not handled."
    if decision == SEVERAL_TOOLS:
        return "Called several tools for one request."
    text = tools.get(_base(decision), "")
    if "(" in decision:
        text = (text + " " if text else "") + "Called with the wrong arguments."
    return text


def _spotlight(doc: Mapping[str, Any], context: Mapping[str, Any], risky: set[str],
               tools: Mapping[str, str], requests: Mapping[str, str]) -> str:
    bad = [r for r in doc["cases"] if r["status"] == "regression"]
    moved = [r for r in doc["cases"] if _blocking_change(r)]
    if not bad and not moved:
        return ""
    worst = next((r for r in bad if _base(r["combined"]) in risky), bad[0]) if bad else moved[0]
    ask = requests.get(worst["id"])
    bubble = (f'<figure class="ask"><figcaption>{_e(worst["id"])} · the customer asked</figcaption>'
              f'<blockquote>“{_e(ask)}”</blockquote></figure>') if ask else ""
    cur = context.get("current_model") or "Current model"
    new = context.get("candidate_model") or "New model"
    caught = ("Both calls name a real tool. A schema check passes this one. Throttle catches it because "
              "it checks which action the agent took, not whether the call is well formed.")
    values = bool(doc.get("values_shown"))
    if worst["status"] == "changed":
        names = ", ".join(c["name"] for c in worst["changed_arguments"])
        caught = (f"Same tool both times, but {names} changed. A check on the tool name alone calls this "
                  "unchanged. Make sure your app accepts the new values before you switch.")
    extra = _changes(worst, values) if worst["status"] == "changed" else ""
    return f"""
  <section class="spot" aria-labelledby="spot">
    <h2 id="spot" class="sr">The worst change</h2>
    {bubble}
    <div class="pair">
      <div class="side ok">
        <p class="who"><span class="dot"></span>{_e(cur)}</p>
        <p class="tool">{_call(worst["current"], risky)}</p>
        <p class="does">{_e(_describe(worst["current"], tools))}</p>
      </div>
      <div class="arrow" aria-hidden="true"><svg viewBox="0 0 48 24"><path d="M2 12h40m-8-8 8 8-8 8"/></svg></div>
      <div class="side bad">
        <p class="who"><span class="dot"></span>{_e(new)}</p>
        <p class="tool">{_call(worst["combined"], risky)}</p>
        <p class="does">{_e(_describe(worst["combined"], tools))}</p>{extra}
      </div>
    </div>
    <p class="caught">{_e(caught)}</p>
  </section>"""


def _score(doc: Mapping[str, Any], context: Mapping[str, Any]) -> str:
    n = len(doc["cases"]) or 1
    cur = context.get("current_model") or "Current model"
    new = context.get("candidate_model") or "New model"
    rows = []
    for label, value, cls in ((cur, doc["current_correct"], "cur"), (new, doc["proposed_correct"], "new")):
        rows.append(f"""
      <div class="meter {cls}">
        <p><span>{_e(label)}</span><span class="num"><strong>{value}</strong> of {n} right</span></p>
        <div class="track"><span class="fill" style="--share:{value / n:.4f}"></span></div>
      </div>""")
    c = doc["counts"]
    parts = [(c.get("regression", 0), "now wrong", "bad"), (c.get("unresolved", 0), "still wrong", "odd"),
             (c.get("unstable", 0), "unstable", "odd"),
             (c.get("changed", 0), "new arguments", "chg"), (c.get("fix", 0), "now right", "good"),
             (c.get("kept", 0), "unchanged", "same")]
    tally = "".join(f'<li class="{cls}"><strong>{v}</strong> {_e(t)}</li>' for v, t, cls in parts if v)
    return f"""
  <section class="block" aria-labelledby="score">
    <div class="head">
      <h2 id="score">Right answers, before and after</h2>
      <p>Each request has the action a person marked as right. A change passes only if no request gets worse,
      none stays wrong and no high-risk tool gets new argument values.</p>
    </div>
    <div class="meters">{''.join(rows)}
    </div>
    <ul class="tally">{tally}</ul>
  </section>"""


def _cases(doc: Mapping[str, Any], risky: set[str], requests: Mapping[str, str]) -> str:
    rows = []
    values = bool(doc.get("values_shown"))
    for r in sorted(doc["cases"], key=lambda r: (ORDER.get(r["status"], 9), not _blocking_change(r), r["id"])):
        cls, label, why = STATUS.get(r["status"], ("same", r["status"], ""))
        ask = requests.get(r["id"])
        ask_html = f'<span class="q">{_e(ask)}</span>' if ask else ""
        rows.append(f"""
        <li class="case {cls}" data-status="{_e(r['status'])}">
          <div class="c-id"><code>{_e(r['id'])}</code></div>
          <div class="c-ask">{ask_html}<span class="exp">Right action: {_call(r['expected'], set())}</span></div>
          <div class="c-cur"><span class="lab">Before</span>{_call(r['current'], set())}{_runs(r, 'current')}</div>
          <div class="c-new"><span class="lab">After</span>{_call(r['combined'], risky if r['status'] in ('regression', 'changed') else set())}{_changes(r, values)}{_runs(r, 'candidate')}</div>
          <div class="c-st"><span class="chip" title="{_e(why)}">{_e(label)}</span></div>
        </li>""")
    c = doc["counts"]
    changed = sum(c.get(k, 0) for k in ("regression", "unresolved", "unstable", "changed", "fix"))
    tabs = [("all", f"All {len(doc['cases'])}"), ("changed", f"Needs a look {changed}")]
    tab_html = "".join(
        f'<button type="button" class="tab" data-filter="{k}" aria-pressed="{"true" if k == "all" else "false"}">{_e(t)}</button>'
        for k, t in tabs)
    return f"""
  <section class="block" aria-labelledby="cases">
    <div class="head">
      <h2 id="cases">Every request</h2>
      <p>The same requests, given to both models. Wrong actions first.</p>
    </div>
    <div class="tools-row">
      <div class="tabs" role="group" aria-label="Filter requests">{tab_html}</div>
      <button type="button" class="replay" aria-label="Replay the check">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12a8 8 0 1 0 2.4-5.7M4 4v5h5"/></svg><span>Replay the check</span>
      </button>
    </div>
    <ol class="cases" id="caselist">{''.join(rows)}
    </ol>
  </section>"""


def _tools(tools: Mapping[str, str], risky: set[str]) -> str:
    if not tools:
        return ""
    items = "".join(
        f'<li><p>{_call(name, risky)}</p><p class="d">{_e(desc)}</p></li>' for name, desc in tools.items())
    return f"""
  <section class="block" aria-labelledby="toolset">
    <div class="head">
      <h2 id="toolset">The agent's tools</h2>
      <p>What the agent can do. High-risk tools change something a customer cannot easily undo, or move money.</p>
    </div>
    <ul class="toollist">{items}
    </ul>
  </section>"""


def _method(doc: Mapping[str, Any], context: Mapping[str, Any]) -> str:
    parts = ["Throttle compares the tool each model called with the action a person marked as right for that "
             "request. When both models call the same tool, it also compares their argument values. It reads a "
             "saved review and calls no model and runs no tool."]
    if doc.get("values_shown"):
        parts.append("This page shows argument values because it was made with --show-values. They can hold "
                     "customer data, so check the page before you share it.")
    else:
        parts.append("Argument values never appear on this page, only the names of arguments that changed.")
    if any(r.get("runs") for r in doc["cases"]):
        parts.append("Some requests were answered more than once by each model. A request counts as right only "
                     "if it was right in every run, and runs that disagree are marked unstable.")
    if context.get("note"):
        parts.append(str(context["note"]))
    if context.get("recorded"):
        parts.append(f"Recorded {scan_page._day(str(context['recorded']))}.")
    parts.append("This shows one kind of failure on these requests. It does not rank models or predict your "
                 "error rate.")
    return f"""
  <section class="method" aria-labelledby="how">
    <h2 id="how">How this check works</h2>
    <p>{_e(' '.join(parts))}</p>
  </section>"""


def _try(demo: bool) -> str:
    if not demo:
        return ""
    block = "pip install throttle-pro\nthrottle impact your-review.json --html"
    return f"""
  <section class="block try" aria-labelledby="try">
    <div class="head">
      <h2 id="try">Run it on your agent</h2>
      <p>Give Throttle your real requests, the action that is right for each, and both models' answers.
      It runs on your machine. Or send us your tools and a few requests, and we will run the first check with you.</p>
    </div>
    <div class="cmd">
      <pre><code>{_e(block)}</code></pre>
      <button type="button" class="copy" data-copy="{_e(block)}" aria-label="Copy the commands">
        <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg>
        <span>Copy</span>
      </button>
    </div>
    <p class="talk"><a href="mailto:kush@throttle-pro.com?subject=Agent%20check">kush@throttle-pro.com</a></p>
  </section>"""


def _name_list(rows: Sequence[Mapping[str, Any]]) -> str:
    names = sorted({c["name"] for r in rows for c in r.get("changed_arguments") or []})
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _headline(doc: Mapping[str, Any], risky: set[str]) -> tuple[str, str]:
    n = len(doc["cases"])
    c = doc["counts"]
    wrong = c.get("regression", 0)
    still = c.get("unresolved", 0)
    moved = c.get("changed", 0)
    if doc["gate"] == "PASS":
        fixed = c.get("fix", 0)
        more = f" It also gets {fixed} more right." if fixed else ""
        if moved:
            more += (f" On {moved} {'request' if moved == 1 else 'requests'} it sends different argument values"
                     " to the same tool. Check that your app accepts them.")
        return ("Safe to switch: the new model takes the right action on every request.",
                f"All {n} requests were checked against the action a person marked as right.{more}")
    risky_moves = [r for r in doc["cases"] if _blocking_change(r)]
    shaky = [r for r in doc["cases"] if r["status"] == "unstable" and _blocks(r)]
    if wrong:
        title = f"The new model takes the wrong action on {wrong} of {n} requests the current one got right."
    elif still:
        title = f"{still} of {n} requests are wrong before and after the change."
    elif risky_moves:
        title = (f"The new model sends different values to a high-risk tool on {len(risky_moves)} of {n} "
                 "requests.")
    else:
        title = f"The new model is not steady on {len(shaky)} of {n} requests: its own runs disagree."
    bad = [r for r in doc["cases"] if r["status"] == "regression"]
    worst = next((r for r in bad if _base(r["combined"]) in risky), None)
    lead = "Block this change until these are fixed."
    if worst:
        lead = f"One of them is a high-risk action, {_base(worst['combined'])}. {lead}"
    if still:
        lead += f" {still} more {'is' if still == 1 else 'are'} wrong with both models."
    if risky_moves and (wrong or still):
        lead += (f" {len(risky_moves)} more {'sends' if len(risky_moves) == 1 else 'send'} new argument values"
                 " to a high-risk tool.")
    elif risky_moves:
        lead = (f"Same tool, but {_name_list(risky_moves)} changed. Block this change until you know your app "
                "accepts the new values.")
    if shaky and (wrong or still or risky_moves):
        lead += f" On {len(shaky)} more, the new model's own runs disagree."
    elif shaky:
        lead = ("It takes the right action in some runs and not in others, so a single run would mislead. "
                "Block this change until it is right every time.")
    return title, lead


def render(doc: Mapping[str, Any], context: Mapping[str, Any] | None = None, *,
           version: str = "", today: date | None = None) -> str:
    """Return the full HTML page for a ``throttle.impact/1`` report."""
    context = context or {}
    today = today or date.today()
    tools = _tool_index(context)
    risky = {t for t in [*(context.get("high_risk") or []), *(doc.get("high_risk") or [])] if isinstance(t, str)}
    requests = {str(k): str(v) for k, v in (context.get("requests") or {}).items()}
    title, lead = _headline(doc, risky)
    gate = doc["gate"]
    verdict = "Block this change" if gate == "BLOCK" else "Safe to switch"
    demo = bool(doc.get("demo"))
    made = f"Throttle {version}" if version else "Throttle"
    body = "".join([
        _spotlight(doc, context, risky, tools, requests), _score(doc, context), _cases(doc, risky, requests),
        _tools(tools, risky), _try(demo),
    ])
    demo_note = '<span class="demo">Demo · recorded answers</span>' if demo else ""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>{_e(doc.get('job'))} · Throttle agent check</title>
<style>
@font-face {{ font-family: "Archivo Wide"; src: url("{scan_page._font('archivo-wide-latin.woff2')}") format("woff2"); font-weight: 400 800; font-display: block; }}
@font-face {{ font-family: "Hanken Grotesk"; src: url("{scan_page._font('hanken-grotesk-latin.woff2')}") format("woff2"); font-weight: 400 700; font-display: block; }}
@font-face {{ font-family: "JetBrains Mono"; src: url("{scan_page._font('jetbrains-mono-latin.woff2')}") format("woff2"); font-weight: 100 800; font-display: block; }}
{scan_page._CSS}
{_CSS}
</style>
</head>
<body>
<header class="bar">
  <div class="wrap">
    <a href="https://www.throttle-pro.com" rel="noreferrer">{scan_page._logo()}</a>
    <p>Agent check · <time datetime="{today.isoformat()}">{_e(scan_page._day(today.isoformat()))}</time></p>
  </div>
</header>
<main class="wrap">
  <section class="intro">
    <p class="meta"><code class="job">{_e(doc.get('job'))}</code><span class="gate {gate.lower()}">{_e(verdict)}</span>{demo_note}</p>
    <h1>{_e(title)}</h1>
    <p class="lead">{_e(lead)}</p>
  </section>
{body}
{_method(doc, context)}
</main>
<footer class="wrap foot">
  <p>Made by {_e(made)} on your machine. Nothing was sent anywhere.</p>
  <p><a href="https://www.throttle-pro.com" rel="noreferrer">throttle-pro.com</a></p>
</footer>
<p class="sr" aria-live="polite" id="said"></p>
<script>{scan_page._JS}{_JS}</script>
</body>
</html>
"""


_JS = """
(function () {
  var list = document.getElementById('caselist');
  if (!list) return;
  var tabs = document.querySelectorAll('.tab'), said = document.getElementById('said');
  tabs.forEach(function (t) {
    t.addEventListener('click', function () {
      var f = t.getAttribute('data-filter');
      tabs.forEach(function (o) { o.setAttribute('aria-pressed', o === t ? 'true' : 'false'); });
      list.querySelectorAll('.case').forEach(function (c) {
        c.hidden = f === 'changed' && c.getAttribute('data-status') === 'kept';
      });
    });
  });
  var still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  var btn = document.querySelector('.replay');
  function replay() {
    var rows = [].slice.call(list.querySelectorAll('.case:not([hidden])'));
    if (still) { said.textContent = 'Check finished.'; return; }
    btn.disabled = true; list.classList.add('running');
    rows.forEach(function (r) { r.classList.remove('done'); r.classList.add('wait'); });
    rows.forEach(function (r, i) {
      setTimeout(function () {
        r.classList.remove('wait'); r.classList.add('done');
        if (i === rows.length - 1) { list.classList.remove('running'); btn.disabled = false; said.textContent = 'Check finished.'; }
      }, 140 + i * 110);
    });
  }
  btn.addEventListener('click', replay);
})();
"""


_CSS = """
.intro .meta { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; }
.job { font-size: .875rem; color: var(--soft); padding: 4px 10px; border: 1px solid var(--line); border-radius: 99px; }
.gate { display: inline-flex; align-items: center; gap: 8px; padding: 5px 12px; border-radius: 99px; font-weight: 700; font-size: .875rem; }
.gate::before { content: ""; width: 8px; height: 8px; border-radius: 99px; background: currentColor; }
.gate.block { background: var(--red); color: var(--ink); }
.gate.pass { background: var(--ink); color: var(--white); }
.demo { font-size: .8125rem; color: var(--soft); }
.intro h1 { max-width: 20ch; }

.spot { padding: 0 0 clamp(56px, 7vw, 96px); }
.ask { margin: 0 0 20px; max-width: 46rem; }
.ask figcaption { font-size: .8125rem; color: var(--soft); margin-bottom: 8px; }
.ask blockquote { margin: 0; padding: 18px 22px; background: var(--white); border: 1px solid var(--line);
  border-radius: 18px 18px 18px 4px; font-size: clamp(1.125rem, 1.8vw, 1.5rem); line-height: 1.35; }
.pair { display: grid; grid-template-columns: minmax(0, 1fr) 56px minmax(0, 1fr); align-items: stretch; gap: 0; }
.side { padding: 26px; border-radius: 16px; border: 1px solid var(--line); background: var(--sheet); }
.side.bad { background: var(--tint); border-color: #F2B7A6; }
.who { display: flex; align-items: center; gap: 8px; font-size: .875rem; color: var(--soft); font-weight: 600; }
.dot { width: 8px; height: 8px; border-radius: 99px; background: var(--ink); }
.side.bad .dot { background: var(--red); }
.side .tool { margin-top: 14px; font-size: clamp(1.25rem, 2.2vw, 1.75rem); }
.side .tool code { font-size: 1em; letter-spacing: -.01em; }
.side.bad .tool code { color: var(--red-ink); }
.side .does { margin-top: 10px; color: var(--soft); max-width: 34ch; }
.side.bad .does { color: #6A2A1B; }
.arrow { display: grid; place-items: center; color: var(--soft); }
.arrow svg { width: 32px; height: 16px; fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.caught { margin-top: 18px; max-width: 60ch; color: var(--soft); }

.risk { display: inline-block; margin-left: 8px; padding: 1px 7px; border-radius: 99px; background: var(--ink);
  color: var(--white); font: 600 .6875rem/1.6 var(--body); vertical-align: 2px; letter-spacing: .01em; white-space: nowrap; }
.side .risk { font-size: .75rem; vertical-align: 4px; }
.none { color: var(--soft); font-style: italic; }
.argnote { display: block; font-size: .75rem; color: var(--red-ink); }
.argchg { margin-top: 4px; font-size: .75rem; color: var(--soft); overflow-wrap: anywhere; }
.side .argchg { margin-top: 10px; font: .875rem/1.4 var(--mono); color: #6A2A1B; }
.case.chg .chip { background: #F4E3B5; color: #5C4300; }
.runs { display: block; margin-top: 4px; font-size: .75rem; color: var(--soft); }
.tally .chg strong { color: #5C4300; }

.meters { display: grid; gap: 18px; max-width: 760px; }
.meter p { display: flex; justify-content: space-between; gap: 16px; margin-bottom: 8px; }
.meter p span:first-child { font-family: var(--mono); font-size: .9375rem; }
.meter .track { margin-top: 0; height: 12px; }
.meter.cur .fill { background: var(--ink); }
.tally { display: flex; flex-wrap: wrap; gap: 8px 24px; margin-top: 24px; }
.tally li { display: flex; align-items: baseline; gap: 6px; color: var(--soft); }
.tally strong { font-family: var(--head); font-weight: 500; font-size: 1.375rem; color: var(--ink); }
.tally .bad strong { color: var(--red-ink); }

.tools-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 14px; }
.tabs { display: inline-flex; padding: 4px; border-radius: 99px; background: var(--line-2); }
.tab { min-height: 36px; padding: 0 16px; border: 0; border-radius: 99px; background: transparent; color: var(--soft);
  font: 600 .875rem/1 var(--body); cursor: pointer; transition: background-color 160ms var(--out), color 160ms var(--out); }
.tab[aria-pressed="true"] { background: var(--white); color: var(--ink); box-shadow: 0 1px 2px rgb(28 20 18 / .12); }
.replay { display: inline-flex; align-items: center; gap: 8px; min-height: 40px; padding: 0 16px; border-radius: 99px;
  border: 1px solid var(--ink); background: var(--ink); color: var(--white); font: 600 .875rem/1 var(--body); cursor: pointer;
  transition: transform 120ms var(--out), background-color 160ms var(--out); }
.replay svg { width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.replay:active { transform: scale(.97); }
.replay:disabled { opacity: .6; cursor: progress; }
@media (hover: hover) { .replay:hover { background: var(--red-ink); border-color: var(--red-ink); } .tab:hover { color: var(--ink); } }

.cases { border-top: 1px solid var(--line); }
.case { display: grid; grid-template-columns: 56px minmax(0, 2.4fr) minmax(0, 1.2fr) minmax(0, 1.2fr) 112px;
  gap: 8px 20px; align-items: start; padding: 16px 0; border-bottom: 1px solid var(--line);
  transition: opacity 220ms var(--out), transform 220ms var(--out), background-color 400ms var(--out); }
.case code { font-size: .8125rem; }
.c-id code { color: var(--soft); }
.q { display: block; }
.exp { display: block; margin-top: 4px; font-size: .8125rem; color: var(--soft); }
.exp code { color: var(--soft); }
.lab { display: none; font-size: .75rem; color: var(--soft); font-weight: 600; margin-right: 6px; }
.chip { display: inline-block; padding: 3px 10px; border-radius: 99px; font-size: .8125rem; font-weight: 600; white-space: nowrap;
  background: var(--line-2); color: var(--soft); }
.case.bad { background: linear-gradient(90deg, rgb(252 73 38 / .07), transparent 70%); }
.case.bad .chip { background: var(--red); color: var(--ink); }
.case.bad .c-new code { color: var(--red-ink); font-weight: 600; }
.case.odd .chip { background: var(--ink); color: var(--white); }
.case.good .chip { background: #D8EBDD; color: #1E5631; }
.case[hidden] { display: none; }
.running .case.wait { opacity: .25; transform: translateY(4px); }
.running .case.wait .chip { visibility: hidden; }
.case.done.bad { animation: flash 900ms var(--out); }
@keyframes flash { from { background-color: rgb(252 73 38 / .28); } }

.toollist { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 300px), 1fr)); gap: 0 32px; border-top: 1px solid var(--line); }
.toollist li { padding: 16px 0; border-bottom: 1px solid var(--line); }
.toollist .d { margin-top: 4px; color: var(--soft); font-size: .9375rem; }

.try .cmd { max-width: 560px; }
.talk { margin-top: 16px; font-weight: 600; }

@media (max-width: 860px) {
  .pair { grid-template-columns: 1fr; gap: 10px; }
  .arrow { transform: rotate(90deg); height: 28px; }
  .case { grid-template-columns: 48px minmax(0, 1fr) auto; }
  .c-ask { grid-column: 2 / 3; }
  .c-st { grid-column: 3; grid-row: 1; }
  .c-cur, .c-new { grid-column: 2 / -1; }
  .lab { display: inline; }
}
@media (prefers-reduced-motion: reduce) { .case, .replay, .tab { transition: none; } .case.done.bad { animation: none; } }
@media print { .replay, .tabs { display: none; } .case[hidden] { display: grid; } }
"""
