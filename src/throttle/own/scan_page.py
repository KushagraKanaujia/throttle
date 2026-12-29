"""The HTML face of ``throttle scan --html``.

One self-contained page a developer can open, keep and forward: the fonts and
the logo are embedded, nothing loads from the network, and the only script is
the copy button on each command. It reads the ``throttle.own.scan/1`` document
built by :func:`throttle.own.scan_cost.to_json` and changes nothing in it.

Top to bottom:

1. one sentence on what matters most: models shutting down, or the AI bill;
2. the shutdown calendar, one row per model, with every line that names it;
3. settings the replacement model rejects, with the fix;
4. what each call costs at list price, and cheaper models to test (untested);
5. the three commands that prove a switch on real traffic;
6. how the numbers were made.
"""

from __future__ import annotations

import base64
import html
from datetime import date
from functools import lru_cache
from importlib import resources
from typing import Any, Mapping, Sequence

WINDOW_DAYS = 90          # the calendar shows this many days ahead, or more if needed
MAX_PLACES = 6            # lines listed per model before "and N more"
MAX_CANDIDATES = 2

_PROVIDERS = {"openai": "OpenAI", "anthropic": "Anthropic", "google": "Google", "gemini": "Google"}
_NUMBERS = ["No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten"]


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


@lru_cache(maxsize=None)
def _asset(name: str) -> bytes:
    return resources.files("throttle.own").joinpath("assets", name).read_bytes()


def _font(name: str) -> str:
    return "data:font/woff2;base64," + base64.b64encode(_asset(name)).decode("ascii")


def _logo() -> str:
    svg = _asset("logo.svg").decode("utf-8")
    return svg.replace("<svg ", '<svg class="logo" role="img" aria-label="Throttle" ', 1)


def _money(value: float | None) -> str:
    if value is None:
        return "-"
    if value >= 100:
        return f"${value:,.0f}"
    if value >= 1:
        return f"${value:,.2f}"
    return f"${value:.3f}".rstrip("0").rstrip(".") if value else "$0"


def _day(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d:%B} {d.day}, {d.year}"


def _count(n: int, word: str, plural: str | None = None) -> str:
    return f"{n:,} {word if n == 1 else (plural or word + 's')}"


def _spelled(n: int) -> str:
    return _NUMBERS[n] if 0 <= n < len(_NUMBERS) else f"{n:,}"


def _when(days: int) -> str:
    if days < 0:
        return f"shut down {_count(-days, 'day')} ago"
    if days == 0:
        return "shuts down today"
    return f"in {_count(days, 'day')}"


# ---------------------------------------------------------------------------
# Data shaping
# ---------------------------------------------------------------------------


def _shutdowns(doc: Mapping[str, Any], today: date) -> list[dict[str, Any]]:
    """One entry per model, soonest first, with every line that names it."""
    by_model: dict[str, dict[str, Any]] = {}
    for m in doc.get("old_models") or []:
        entry = by_model.setdefault(m["model"], {
            "model": m["model"], "provider": m.get("provider"), "date": m["shutdown_date"],
            "replacement": m.get("replacement"), "places": [],
        })
        entry["places"].append(f"{m['path']}:{m['line']}")
    rows = sorted(by_model.values(), key=lambda r: (r["date"], r["model"]))
    for row in rows:
        row["days"] = (date.fromisoformat(row["date"]) - today).days
    return rows


def _headline(doc: Mapping[str, Any], shutdowns: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    summary = doc.get("summary") or {}
    if shutdowns:
        lines = sum(len(r["places"]) for r in shutdowns)
        gone = [r for r in shutdowns if r["days"] < 0]
        coming = [r for r in shutdowns if r["days"] >= 0]
        gone_lines = sum(len(r["places"]) for r in gone)
        subject = f"{_spelled(lines)} {'line' if lines == 1 else 'lines'} in your code"
        verb = "uses" if lines == 1 else "use"
        if not coming:
            title = f"{subject} still {verb} AI models that have already shut down."
            first = gone[0]
            lead = f"The first, {first['model']}, shut down on {_day(first['date'])}."
        else:
            last = max(r["days"] for r in coming)
            if gone:
                title = f"{subject} {verb} AI models that are shut down or shutting down."
                lead = (f"{_spelled(gone_lines)} of them {'names' if gone_lines == 1 else 'name'} a model that has "
                        "already shut down. ")
            else:
                title = f"{subject} {verb} AI models that shut down in the next {_count(last, 'day')}."
                lead = ""
            nxt = coming[0]
            soon = "today" if nxt["days"] == 0 else _when(nxt["days"])
            lead += f"The next, {nxt['model']}, goes on {_day(nxt['date'])}, {soon}."
        lead += (" Below is every line to change, what each call costs, and how to prove a new model "
                 "on your own traffic before it ships.")
        return title, lead
    calls = summary.get("counted") or 0
    if calls:
        monthly = summary.get("monthly_usd")
        cost = f", about {_money(monthly)} a month at list price" if monthly else ""
        title = f"Your code makes {_count(calls, 'AI call')}{cost}."
        lead = ("No model in this code is on a shutdown list. Below is what each call costs and "
                "which cheaper models are worth testing on your own traffic.")
        return title, lead
    return ("No OpenAI or Anthropic calls found in this code.",
            "Scan reads Python and JavaScript that call the OpenAI or Anthropic SDKs directly. "
            "Calls through your own wrapper, another SDK or an agent framework do not show up here. "
            "'throttle capture' records those from real traffic.")


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _calendar(rows: Sequence[Mapping[str, Any]]) -> str:
    if not rows:
        return ""
    window = max(WINDOW_DAYS, max(r["days"] for r in rows) + 10)
    items = []
    for r in rows:
        share = 0.0 if r["days"] <= 0 else min(1.0, r["days"] / window)
        places = r["places"][:MAX_PLACES]
        more = len(r["places"]) - len(places)
        where = "".join(f"<li><code>{_e(p)}</code></li>" for p in places)
        if more > 0:
            where += f"<li class=\"more\">and {more} more</li>"
        provider = _PROVIDERS.get(str(r.get("provider") or "").lower(), r.get("provider") or "The provider")
        instead = (f"<p class=\"instead\">{_e(provider)} names <code>{_e(r['replacement'])}</code> instead.</p>"
                   if r.get("replacement") else "")
        gone = " gone" if r["days"] < 0 else ""
        left = (f"Already shut down, {_count(-r['days'], 'day')} ago" if r["days"] < 0 else _when(r["days"]))
        track = ("" if r["days"] < 0 else
                 f'<div class="track" role="img" aria-label="{_e(left)} out of the next {window} days">'
                 f'<span class="fill" style="--share:{share:.4f}"></span></div>')
        items.append(f"""
      <li class="row{gone}">
        <div class="what">
          <h3><code>{_e(r['model'])}</code></h3>
          {instead}
        </div>
        <div class="when">
          <p class="date"><time datetime="{_e(r['date'])}">{_e(_day(r['date']))}</time></p>
          <p class="left">{_e(left)}</p>
          {track}
        </div>
        <ul class="where" aria-label="Lines that name {_e(r['model'])}">{where}</ul>
      </li>""")
    return f"""
  <section class="block" aria-labelledby="cal">
    <div class="head">
      <h2 id="cal">Shutdown calendar</h2>
      <p>Each bar is the time left, out of the next {window} days. Dates are for the provider's own API,
      not Azure, Bedrock or Vertex.</p>
    </div>
    <ol class="calendar">{''.join(items)}
    </ol>
  </section>"""


def _fixes(jobs: Sequence[Mapping[str, Any]]) -> str:
    cards = []
    for j in jobs:
        move = j.get("move") or {}
        for p in move.get("problems") or []:
            source = (f" <a href=\"{_e(p['source'])}\" rel=\"noreferrer\">Source</a>"
                      if p.get("source") else "")
            cards.append(f"""
      <li class="fix">
        <p class="place"><code>{_e(j['path'])}:{_e(j['line'])}</code> · moving to <code>{_e(move.get('to'))}</code></p>
        <h3><code>{_e(p.get('setting'))}</code></h3>
        <p>{_e(p.get('why'))}{source}</p>
        <p class="do"><span>Fix</span> {_e(p.get('fix'))}</p>
      </li>""")
    if not cards:
        return ""
    checked = next((j["move"].get("checked") for j in jobs if j.get("move") and j["move"].get("checked")), None)
    note = f" From the providers' own pages, checked {_e(_day(checked))}." if checked else ""
    return f"""
  <section class="block" aria-labelledby="fix">
    <div class="head">
      <h2 id="fix">Change these first</h2>
      <p>The new model rejects these settings, so the switch fails until they change.{note}</p>
    </div>
    <ul class="fixes">{''.join(cards)}
    </ul>
  </section>"""


def _status(j: Mapping[str, Any]) -> str:
    return {
        "model_set_at_runtime": "Model chosen at runtime",
        "model_not_in_price_table": "Not in the price table",
        "not_priced_at_this_size": "Not priced at this size",
    }.get(j.get("status") or "", "Not priced")


def _costs(doc: Mapping[str, Any]) -> str:
    summary = doc.get("summary") or {}
    jobs = [j for j in doc.get("jobs") or [] if j.get("counted")]
    if not jobs:
        return ""
    monthly = summary.get("monthly_usd") is not None
    key = "monthly_usd" if monthly else "per_1k_calls_usd"
    unit = "a month" if monthly else "per 1,000 calls"
    jobs = sorted(jobs, key=lambda j: -(j.get(key) or 0))
    old = {m["model"] for m in doc.get("old_models") or []}
    rows = []
    for j in jobs:
        model = j.get("model") or j.get("priced_model") or j.get("model_expr")
        tag = ' <span class="tag">shutting down</span>' if model in old else ""
        name = j.get("function") or j.get("job")
        if j.get("status") == "priced":
            now = f"<td class=\"num\" data-label=\"Now, {unit}\">{_e(_money(j.get(key)))}</td>"
            options = []
            for c in (j.get("candidates") or [])[:MAX_CANDIDATES]:
                cut = c.get("cut_pct") or 0
                options.append(
                    f"<li><code>{_e(c['model'])}</code><span class=\"num\">{_e(_money(c.get(key)))}</span>"
                    f"<span class=\"cut\" style=\"--cut:{min(max(cut, 0), 100) / 100:.3f}\">"
                    f"<span class=\"num\">-{cut:.0f}%</span></span></li>")
            cheaper = (f"<ul class=\"options\">{''.join(options)}</ul>" if options
                       else "<span class=\"muted\">Already the cheapest model we price</span>")
        else:
            now = f"<td class=\"num muted\" data-label=\"Now, {unit}\">{_e(_status(j))}</td>"
            cheaper = "<span class=\"muted\">-</span>"
        rows.append(f"""
        <tr>
          <th scope="row"><span class="fn">{_e(name)}</span><code class="loc">{_e(j['path'])}:{_e(j['line'])}</code></th>
          <td><code>{_e(model or '-')}</code>{tag}</td>
          {now}
          <td class="alt" data-label="Cheaper to test">{cheaper}</td>
        </tr>""")
    total = ""
    if summary.get("priced"):
        if monthly:
            total = (f"About <strong>{_e(_money(summary.get('monthly_usd')))}</strong> a month now. On the first "
                     f"cheaper option for each call, about <strong>{_e(_money(summary.get('first_candidates_monthly_usd')))}"
                     "</strong>.")
        elif summary.get("cut_pct") is not None:
            total = (f"Moving each priced call to its first cheaper option could cut about "
                     f"<strong>{summary['cut_pct']:.0f}%</strong> of its list-price cost.")
    total_p = f"<p class=\"total\">{total} Cheaper options are untested on your traffic.</p>" if total else ""
    return f"""
  <section class="block" aria-labelledby="cost">
    <div class="head">
      <h2 id="cost">What each call costs</h2>
      <p>Estimated at list price, {unit}. A cheaper model is only worth it if it does the job as well,
      so each option below is a candidate to test, not a recommendation.</p>
    </div>
    <div class="scroll" tabindex="0" role="region" aria-label="Cost per call">
      <table>
        <thead><tr><th scope="col">Call</th><th scope="col">Model</th><th scope="col" class="num">Now, {unit}</th><th scope="col">Cheaper to test</th></tr></thead>
        <tbody>{''.join(rows)}
        </tbody>
      </table>
    </div>
    {total_p}
  </section>"""


_STEPS = [
    ("Record", "Run a local proxy in front of the API and point your app at it. Requests are masked and stay on your machine."),
    ("Replay", "Send the recorded requests to the candidate model. Your users never see its answers."),
    ("Judge", "Compare both models' answers on your own requests, then price the switch on measured tokens."),
]


def _proof(doc: Mapping[str, Any]) -> str:
    steps = list(doc.get("next_steps") or [])
    if not steps:
        return ""
    groups: list[list[str]] = [[], [], []]
    for cmd in steps:
        i = 0 if cmd.startswith(("throttle capture", "export ")) else 1 if cmd.startswith("throttle shadow") else 2
        groups[i].append(cmd)
    items = []
    for (title, text), cmds in zip(_STEPS, groups):
        if not cmds:
            continue
        block = "\n".join(cmds)
        items.append(f"""
      <li>
        <h3>{_e(title)}</h3>
        <p>{_e(text)}</p>
        <div class="cmd">
          <pre><code>{_e(block)}</code></pre>
          <button type="button" class="copy" data-copy="{_e(block)}" aria-label="Copy the {_e(title.lower())} commands">
            <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/></svg>
            <span>Copy</span>
          </button>
        </div>
      </li>""")
    return f"""
  <section class="block" aria-labelledby="proof">
    <div class="head">
      <h2 id="proof">Prove it before you switch</h2>
      <p>This page reads your code and does not call any model. These three steps test a new model
      on your real requests, so the decision rests on evidence.</p>
    </div>
    <ol class="steps">{''.join(items)}
    </ol>
  </section>"""


def _method(doc: Mapping[str, Any]) -> str:
    a = doc.get("assumptions") or {}
    summary = doc.get("summary") or {}
    parts = [f"Per call: {a.get('tokens_in', 0):,} tokens in, {a.get('tokens_out', 0):,} out"
             f" ({str(a.get('tokens_in_source', 'ASSUMED')).lower()})."]
    if a.get("calls_per_day"):
        parts.append(f"Per month: {a['calls_per_day']:,} calls a day for each call site, "
                     f"{a.get('days_per_month', 30)} days.")
    labels = ", ".join(a.get("price_labels") or [])
    if labels:
        parts.append(f"Prices: {labels.lower()}, standard tier, no cached input.")
    parts.append("A lower list price can still cost more if a model writes longer answers or thinks longer.")
    skipped = summary.get("not_counted_tests_examples") or 0
    if skipped:
        parts.append(f"{_count(skipped, 'call')} in tests and examples left out.")
    parts.append("Not found by scan: calls through your own wrapper, another SDK or an agent framework.")
    sources = sorted({j["price"]["source"] for j in doc.get("jobs") or [] if j.get("price") and j["price"].get("source")})
    links = " ".join(f"<a href=\"{_e(s)}\" rel=\"noreferrer\">{_e(s.split('/')[2])}</a>" for s in sources)
    src = f"<p>Price sources: {links}</p>" if links else ""
    return f"""
  <section class="method" aria-labelledby="how">
    <h2 id="how">How these numbers were made</h2>
    <p>{_e(' '.join(parts))}</p>
    {src}
  </section>"""


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def render(doc: Mapping[str, Any], *, project: str, version: str = "", today: date | None = None) -> str:
    """Return the full HTML page for a ``throttle.own.scan/1`` document."""
    today = today or date.today()
    shutdowns = _shutdowns(doc, today)
    title, lead = _headline(doc, shutdowns)
    body = "".join([_calendar(shutdowns), _fixes(doc.get("jobs") or []), _costs(doc), _proof(doc)])
    made = f"Throttle {version}" if version else "Throttle"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<title>{_e(project)} · Throttle model report</title>
<style>
@font-face {{ font-family: "Archivo Wide"; src: url("{_font('archivo-wide-latin.woff2')}") format("woff2"); font-weight: 400 800; font-display: block; }}
@font-face {{ font-family: "Hanken Grotesk"; src: url("{_font('hanken-grotesk-latin.woff2')}") format("woff2"); font-weight: 400 700; font-display: block; }}
@font-face {{ font-family: "JetBrains Mono"; src: url("{_font('jetbrains-mono-latin.woff2')}") format("woff2"); font-weight: 100 800; font-display: block; }}
{_CSS}
</style>
</head>
<body>
<header class="bar">
  <div class="wrap">
    <a href="https://www.throttle-pro.com" rel="noreferrer">{_logo()}</a>
    <p>Model report · <time datetime="{today.isoformat()}">{_e(_day(today.isoformat()))}</time></p>
  </div>
</header>
<main class="wrap">
  <section class="intro">
    <p class="project"><code>{_e(project)}</code></p>
    <h1>{_e(title)}</h1>
    <p class="lead">{_e(lead)}</p>
  </section>
{body}
{_method(doc)}
</main>
<footer class="wrap foot">
  <p>Made by {_e(made)} from your code, on your machine. Nothing was sent anywhere.</p>
  <p><a href="https://www.throttle-pro.com" rel="noreferrer">throttle-pro.com</a></p>
</footer>
<p class="sr" aria-live="polite" id="said"></p>
<script>{_JS}</script>
</body>
</html>
"""


_JS = """
document.querySelectorAll('button.copy').forEach(function (b) {
  b.addEventListener('click', function () {
    var text = b.getAttribute('data-copy'), label = b.querySelector('span'), said = document.getElementById('said');
    function done(word) { label.textContent = word; said.textContent = word; b.classList.add('ok');
      setTimeout(function () { label.textContent = 'Copy'; b.classList.remove('ok'); }, 1600); }
    function pick() { var r = document.createRange(); r.selectNodeContents(b.parentNode.querySelector('code'));
      var s = getSelection(); s.removeAllRanges(); s.addRange(r); done('Selected'); }
    if (navigator.clipboard && window.isSecureContext !== false) {
      navigator.clipboard.writeText(text).then(function () { done('Copied'); }, pick);
    } else { pick(); }
  });
});
"""


_CSS = """
:root {
  --ink: #1C1412; --paper: #EDEAE9; --sheet: #F6F4F3; --white: #FFFFFF; --red: #FC4926; --red-ink: #A82510;
  --soft: #5E504C; --line: #D5CBC8; --line-2: #E3DCDA; --night: #171211; --focus: #1D3FD1; --tint: #FBE3DC;
  --head: "Archivo Wide", "Helvetica Neue", Arial, sans-serif;
  --body: "Hanken Grotesk", -apple-system, "Segoe UI", sans-serif;
  --mono: "JetBrains Mono", ui-monospace, Menlo, monospace;
  --gut: clamp(20px, 5vw, 72px); --out: cubic-bezier(.23, 1, .32, 1);
}
*, *::before, *::after { box-sizing: border-box; }
html { background: var(--paper); -webkit-text-size-adjust: 100%; }
body { margin: 0; font: 400 1.0625rem/1.55 var(--body); color: var(--ink); -webkit-font-smoothing: antialiased;
  font-variant-numeric: tabular-nums; }
::selection { background: var(--red); color: var(--white); }
h1, h2, h3, p, ul, ol, pre { margin: 0; }
ul, ol { padding: 0; list-style: none; }
h1, h2 { font-family: var(--head); font-weight: 500; text-wrap: balance; }
code, pre { font-family: var(--mono); font-size: .86em; }
a { color: inherit; text-underline-offset: .22em; text-decoration-thickness: 1px; }
a:hover { text-decoration-thickness: 2px; }
:focus-visible { outline: 3px solid var(--focus); outline-offset: 3px; border-radius: 4px; }
.wrap { width: min(100% - 2 * var(--gut), 1120px); margin-inline: auto; }
.sr { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }

.bar { border-bottom: 1px solid var(--line); background: var(--paper); }
.bar .wrap { display: flex; align-items: center; justify-content: space-between; gap: 20px; min-height: 68px; }
.bar a { display: block; line-height: 0; }
.logo { height: 22px; width: auto; }
.bar p { color: var(--soft); font-size: .9375rem; }

.intro { padding: clamp(56px, 9vw, 120px) 0 clamp(40px, 6vw, 72px); }
.project code { display: inline-block; font-size: .875rem; color: var(--soft); padding: 4px 10px;
  border: 1px solid var(--line); border-radius: 99px; }
.intro h1 { margin-top: 22px; max-width: 18ch; font-size: clamp(2.125rem, 5vw, 4.25rem); line-height: 1.02;
  letter-spacing: -.035em; }
.lead { margin-top: 24px; max-width: 38em; font-size: clamp(1.125rem, 1.5vw, 1.3125rem); color: var(--soft); }

.block { padding: clamp(48px, 6vw, 80px) 0; border-top: 1px solid var(--ink); }
.head { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 7fr); gap: 16px 48px; align-items: start;
  margin-bottom: clamp(28px, 4vw, 44px); }
.head h2 { font-size: clamp(1.625rem, 2.6vw, 2.375rem); line-height: 1.05; letter-spacing: -.03em; }
.head p { color: var(--soft); max-width: 36em; padding-top: 4px; }

.calendar { border-top: 1px solid var(--line); }
.row { display: grid; grid-template-columns: minmax(0, 4fr) minmax(0, 4fr) minmax(0, 4fr); gap: 16px 40px;
  padding: 26px 0; border-bottom: 1px solid var(--line); }
.row h3 { font-size: 1.25rem; font-weight: 600; }
.row h3 code { font-size: 1em; letter-spacing: -.01em; }
.instead { margin-top: 6px; color: var(--soft); font-size: .9375rem; }
.instead code { color: var(--ink); }
.date { font-family: var(--head); font-size: 1.125rem; letter-spacing: -.02em; }
.left { color: var(--red-ink); font-weight: 600; font-size: .9375rem; margin-top: 2px; }
.gone .left { color: var(--red-ink); }
.track { margin-top: 12px; height: 6px; border-radius: 99px; background: var(--line-2); overflow: hidden; }
.fill { display: block; height: 100%; width: calc(var(--share) * 100%); min-width: 6px; border-radius: inherit;
  background: var(--red); transform-origin: left; animation: grow 900ms var(--out) both; }
@keyframes grow { from { transform: scaleX(0); } }
.where { display: flex; flex-direction: column; gap: 6px; }
.where code { color: var(--soft); font-size: .8125rem; overflow-wrap: anywhere; }
.where .more { color: var(--soft); font-size: .875rem; }

.fixes { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(100%, 340px), 1fr)); gap: 16px; }
.fix { background: var(--sheet); border: 1px solid var(--line); border-radius: 14px; padding: 24px; }
.fix .place { font-size: .8125rem; color: var(--soft); }
.fix .place code { font-size: 1em; }
.fix h3 { margin: 14px 0 8px; font-size: 1.125rem; }
.fix h3 code { font-size: 1em; color: var(--red-ink); }
.fix p { max-width: 60ch; }
.fix a { color: var(--soft); font-size: .9375rem; }
.do { margin-top: 16px; padding-top: 16px; border-top: 1px solid var(--line); }
.do span { font-weight: 700; margin-right: 6px; }

.scroll { overflow-x: auto; border-top: 1px solid var(--line); }
table { width: 100%; border-collapse: collapse; min-width: 760px; }
th, td { text-align: left; vertical-align: top; padding: 18px 20px 18px 0; border-bottom: 1px solid var(--line); }
thead th { font-size: .8125rem; font-weight: 600; color: var(--soft); padding-block: 12px; }
tbody th { font-weight: 400; }
.fn { display: block; font-weight: 600; }
.loc { display: block; margin-top: 4px; color: var(--soft); font-size: .8125rem; overflow-wrap: anywhere; }
.num { text-align: right; white-space: nowrap; }
td.num { font-weight: 600; }
.muted { color: var(--soft); font-weight: 400; }
.tag { display: inline-block; margin-left: 8px; padding: 1px 8px; border-radius: 99px; background: var(--tint);
  color: var(--red-ink); font-size: .75rem; font-weight: 600; vertical-align: 2px; white-space: nowrap; }
.options { display: grid; gap: 10px; }
.options li { display: grid; grid-template-columns: minmax(0, 1fr) auto 92px; gap: 14px; align-items: center; }
.options code { overflow-wrap: anywhere; }
.cut { position: relative; display: block; height: 24px; border-radius: 6px; background: var(--line-2); overflow: hidden; }
.cut::before { content: ""; position: absolute; inset: 0 auto 0 0; width: calc(var(--cut) * 100%); background: var(--ink); opacity: .2; }
.cut .num { position: relative; display: block; padding: 0 8px; line-height: 24px; font-size: .8125rem; font-weight: 600; }
.total { margin-top: 20px; max-width: 46em; }

.steps { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; counter-reset: step; }
.steps li { counter-increment: step; display: flex; flex-direction: column; gap: 10px; min-width: 0; }
.steps h3 { font-family: var(--head); font-weight: 500; font-size: 1.25rem; letter-spacing: -.02em; }
.steps h3::before { content: counter(step); display: inline-grid; place-items: center; width: 30px; height: 30px;
  margin-right: 12px; border-radius: 99px; background: var(--ink); color: var(--white); font: 600 .875rem/1 var(--body); vertical-align: 3px; }
.steps p { color: var(--soft); }
.cmd { position: relative; margin-top: auto; background: var(--night); color: #F3ECE9; border-radius: 12px; }
.cmd pre { padding: 18px 18px 56px; overflow-x: auto; line-height: 1.6; }
.cmd pre code { font-size: .8125rem; white-space: pre-wrap; overflow-wrap: anywhere; }
.copy { position: absolute; right: 10px; bottom: 10px; display: inline-flex; align-items: center; gap: 8px; min-height: 36px;
  padding: 0 14px; border: 1px solid #43332E; border-radius: 99px; background: transparent; color: #F3ECE9;
  font: 600 .8125rem/1 var(--body); cursor: pointer; transition: background-color 160ms var(--out), transform 120ms var(--out); }
.copy svg { width: 15px; height: 15px; fill: none; stroke: currentColor; stroke-width: 1.8; stroke-linecap: round; }
.copy:active { transform: scale(.97); }
.copy.ok { background: var(--red); border-color: var(--red); color: var(--ink); }
@media (hover: hover) { .copy:hover { background: #2C211E; } .copy.ok:hover { background: var(--red); } }
.copy:focus-visible { outline-color: #FFC09C; }

.method { padding: 40px 0 8px; border-top: 1px solid var(--line); color: var(--soft); font-size: .9375rem; }
.method h2 { font: 600 .9375rem/1.4 var(--body); color: var(--ink); margin-bottom: 8px; }
.method p { max-width: 72ch; }
.method p + p { margin-top: 8px; }
.foot { display: flex; justify-content: space-between; gap: 16px; flex-wrap: wrap; padding: 32px 0 48px;
  color: var(--soft); font-size: .875rem; }

@media (max-width: 860px) {
  .head { grid-template-columns: 1fr; }
  .row { grid-template-columns: 1fr 1fr; }
  .row .where { grid-column: 1 / -1; flex-direction: row; flex-wrap: wrap; gap: 6px 16px; }
  .steps { grid-template-columns: 1fr; }
}
@media (max-width: 640px) {
  .scroll { overflow: visible; }
  table { min-width: 0; }
  thead { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%); }
  tbody tr { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 10px 16px; padding: 20px 0;
    border-bottom: 1px solid var(--line); }
  tbody th, tbody td { padding: 0; border: 0; }
  tbody th { grid-column: 1 / -1; }
  td.num { text-align: right; }
  td[data-label]::before { content: attr(data-label); display: block; margin-bottom: 4px; color: var(--soft);
    font-size: .75rem; font-weight: 600; }
  td.alt { grid-column: 1 / -1; padding-top: 6px; }
  .options li { grid-template-columns: minmax(0, 1fr) auto 76px; }
}
@media (max-width: 520px) {
  .row { grid-template-columns: 1fr; }
  .bar p { font-size: .8125rem; }
}
@media (prefers-reduced-motion: reduce) { .fill { animation: none; } .copy { transition: none; } }
@media print {
  html, .bar { background: #fff; }
  .copy, script { display: none; }
  .block, .row, .fix, tr { break-inside: avoid; }
  .cmd { background: #fff; color: var(--ink); border: 1px solid var(--line); }
  .cmd pre { padding-bottom: 18px; }
  .fill { animation: none; }
}
"""
