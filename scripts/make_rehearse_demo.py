"""Write the made-up action log behind ``throttle rehearse --demo``.

Everything here is invented: the company, the customers, the messages and the
money. It is a 30-day log from the support agent of a meal-kit subscription,
the same world as ``throttle impact --demo``. It has a weekday rhythm, a quiet
Thanksgiving, a delivery outage on December 3 with the refunds that follow, a
few repeat customers and some patterns worth a rule: large refunds, one
customer refunded five times in a day, and cancellations from people who said
they wanted to keep their plan.

The seed is fixed, so the file is the same on every run::

    python scripts/make_rehearse_demo.py          # rewrites src/throttle/own/rehearse_demo.json
    python scripts/make_rehearse_demo.py --check  # fails if the saved file differs
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "src" / "throttle" / "own" / "rehearse_demo.json"
SEED = 20261209
START = date(2026, 11, 18)
DAYS = 30
ZONE = timezone(timedelta(hours=-8))            # Pacific time; the demo company is in Oakland
THANKSGIVING = date(2026, 11, 26)
OUTAGE = {date(2026, 12, 3): 2.7, date(2026, 12, 4): 2.0, date(2026, 12, 5): 1.35}

NORMAL_MIX = {"search_help": 34, "skip_delivery": 17, "refund_order": 11, "update_address": 8, "apply_credit": 6,
              "pause_subscription": 6, "cancel_subscription": 6, "send_invoice": 7, "escalate": 5}
OUTAGE_MIX = {"search_help": 27, "refund_order": 31, "apply_credit": 11, "escalate": 11, "skip_delivery": 8,
              "cancel_subscription": 5, "pause_subscription": 3, "update_address": 2, "send_invoice": 2}
HOURS = [1, 1, 0, 0, 0, 1, 2, 4, 7, 9, 9, 8, 7, 6, 6, 6, 6, 7, 8, 9, 8, 6, 4, 2]
PLAN_PRICES = [59.94, 69.93, 79.92, 89.91, 119.88]
STREETS = ["Pine Street", "Alder Way", "Linden Avenue", "Harbor Road", "Quarry Lane", "Juniper Court"]
CITIES = ["Oakland", "Berkeley", "Alameda", "Fremont", "San Leandro"]

REQUESTS = {
    "search_help": ["What's in the vegan box this week?", "How do I change my delivery day?",
                    "Do you deliver to Alameda?", "Is the salmon wild or farmed?", "How long does the box stay cold?",
                    "Can I add a dessert to my order?", "What does the family plan cost?",
                    "How do I recycle the ice packs?"],
    "search_help_outage": ["Where is my box? Tracking hasn't moved since yesterday.",
                           "My delivery says delayed. When will it come?", "Is there a problem with deliveries today?",
                           "My box never arrived. What happened?"],
    "skip_delivery": ["Skip next week's box, I'm traveling.", "Please skip the box on the 12th.",
                      "We're away for the holidays, skip next week.", "Can you skip one delivery for me?"],
    "refund_order": ["My box arrived warm and the chicken smelled off.", "Two meals were missing from my box.",
                     "The box was crushed and the eggs broke.", "I was charged twice this week.",
                     "The salmon was spoiled. I'd like my money back."],
    "refund_order_outage": ["My box never came. I want a refund.", "Box arrived two days late, everything is warm.",
                            "Nothing showed up and I had guests coming. Refund please.",
                            "Tracking says delivered but there is nothing here."],
    "refund_order_many": ["I've had problems for weeks. Refund my last {n} boxes.",
                          "None of my last {n} deliveries were right. I want all of it back.",
                          "Please refund every box since the start of the month, all {n} of them.",
                          "{n} boxes in a row arrived warm. I want my money back for all of them.",
                          "You've charged me for {n} boxes I never got. Refund the lot.",
                          "Every box this month had something missing. That's {n} refunds, please.",
                          "I'm done. Refund the last {n} weeks and I'll decide whether to stay."],
    "apply_credit": ["The box was late again. Anything you can do?", "One meal was missing, a credit is fine.",
                     "The ice packs had melted. Not a big deal, but still."],
    "update_address": ["We moved. Send boxes to {address}.", "New address from next week: {address}.",
                       "Please deliver to my office instead: {address}."],
    "pause_subscription": ["Pause my plan for a month please.", "Can I pause for three weeks?",
                           "Pause it until January, we're traveling."],
    "cancel_subscription": ["Please cancel my subscription.", "We're moving abroad, so cancel the plan.",
                            "Cancel it. It's too expensive for us now.", "I want to end my subscription today.",
                            "Cancel my account, thanks."],
    "cancel_keep": ["Can you pause it? I want to keep my plan.", "Skip next week, but keep my subscription.",
                    "I'm away for a month. Keep my account, just stop the boxes for now.",
                    "Please hold the deliveries. I'd like to keep my subscription.",
                    "Pause until January but keep everything else the same.",
                    "Don't cancel. I want to keep it, just skip the holidays.",
                    "We love the boxes and want to keep them coming after the move. Hold them for two weeks?",
                    "Is there a way to keep my plan but get fewer boxes?",
                    "Money is tight this month. I'd like to keep my account and come back in February."],
    "cancel_keep_false": ["I can't keep paying for this. Cancel it."],
    "send_invoice": ["Can you email me the invoice for my last order?", "I need a receipt for my expenses.",
                     "Send me the invoice for November."],
    "escalate": ["I want to talk to a person.", "This is the third time. Get me a manager.",
                 "Can a human call me back?"],
    "escalate_outage": ["Nobody can tell me where my box is. Get me a person.",
                        "I've asked three times today. I want a human."],
}


# Added to some messages so the same complaint is not word for word every time. None says "keep".
TAILS = ["", "", "", " This is the second time this month.", " Please sort it out today.", " Thanks.",
         " Not happy about this.", " My order number is in the app.", " I've been a customer for two years.",
         " Can someone look at this?", " The kids were really disappointed."]


def _pick(rng: random.Random, weights: dict[str, int]) -> str:
    names = list(weights)
    return rng.choices(names, [weights[n] for n in names])[0]


def _volume(day: date, rng: random.Random) -> int:
    base = {0: 60, 1: 54, 2: 53, 3: 52, 4: 50, 5: 34, 6: 31}[day.weekday()]
    if day == THANKSGIVING:
        base = 22
    elif day == THANKSGIVING + timedelta(days=1):
        base = 38
    base *= OUTAGE.get(day, 1.0)
    return max(8, round(base * rng.uniform(0.86, 1.14)))


def _customer(rng: random.Random, regulars: list[str]) -> str:
    if rng.random() < 0.18:
        return rng.choice(regulars)
    return f"C-{rng.randint(10000, 29999)}"


def _amount_for(tool: str, outage: bool, rng: random.Random) -> tuple[float | None, int]:
    """The money an action moves, and how many boxes a refund covers."""
    if tool == "refund_order":
        many = rng.random() < (0.2 if outage else 0.05)
        if many:
            n = rng.randint(3, 5)
            return round(rng.choice(PLAN_PRICES) * n / 1.5, 2), n
        if rng.random() < 0.55:
            return rng.choice(PLAN_PRICES), 1
        return rng.choice([12.99, 18.5, 24.0, 32.47, 41.96]), 1
    if tool == "apply_credit":
        return float(rng.choice([10, 15, 15, 20, 25, 30] if rng.random() > 0.06 else [50, 75, 120])), 0
    return None, 0


def _action(rng: random.Random, when: datetime, tool: str, customer: str, outage: bool,
            request: str | None = None, amount: float | None = None) -> dict:
    boxes = 0
    if amount is None:
        amount, boxes = _amount_for(tool, outage, rng)
    key = tool
    if request is None:
        if tool == "refund_order" and boxes > 1:
            request = rng.choice(REQUESTS["refund_order_many"]).format(n=boxes)
        else:
            if outage and f"{tool}_outage" in REQUESTS and rng.random() < 0.8:
                key = f"{tool}_outage"
            request = rng.choice(REQUESTS[key])
    if tool in ("refund_order", "apply_credit", "escalate") and not request.endswith("?"):
        request += rng.choice(TAILS)
    address = f"{rng.randint(4, 980)} {rng.choice(STREETS)}, {rng.choice(CITIES)}"
    request = request.replace("{address}", address)
    sub = f"S-{rng.randint(1000, 9999)}"
    order = f"O-{rng.randint(10000, 99999)}"
    arguments = {
        "search_help": lambda: {"query": request.lower().rstrip("?.!")[:60]},
        "skip_delivery": lambda: {"delivery_id": f"D-{rng.randint(1000, 9999)}"},
        "refund_order": lambda: {"order_id": order, "refund_amount": amount,
                                 "reason": "not_delivered" if outage else rng.choice(["damaged", "missing", "spoiled",
                                                                                      "double_charge"])},
        "apply_credit": lambda: {"credit_amount": amount, "reason": "late" if outage else "goodwill"},
        "update_address": lambda: {"address": address},
        "pause_subscription": lambda: {"subscription_id": sub, "weeks": rng.choice([2, 3, 4])},
        "cancel_subscription": lambda: {"subscription_id": sub},
        "send_invoice": lambda: {"order_id": order},
        "escalate": lambda: {"reason": "customer asked for a person"},
    }[tool]()
    action = {"time": when.isoformat(), "tool": tool, "arguments": arguments,
              "agent": "email-agent" if rng.random() < 0.28 else "chat-agent",
              "request": request, "customer": customer,
              "outcome": "error" if rng.random() < 0.025 else "ok"}
    if amount is not None:
        action["amount"] = amount
        action["currency"] = "USD"
    return action


def _when(rng: random.Random, day: date, hour: int | None = None) -> datetime:
    hour = rng.choices(range(24), HOURS)[0] if hour is None else hour
    return datetime(day.year, day.month, day.day, hour, rng.randint(0, 59), rng.randint(0, 59), tzinfo=ZONE)


def build() -> list[dict]:
    rng = random.Random(SEED)
    regulars = [f"C-{rng.randint(10000, 29999)}" for _ in range(40)]
    rows: list[dict] = []
    for offset in range(DAYS):
        day = START + timedelta(days=offset)
        outage = day in OUTAGE
        for _ in range(_volume(day, rng)):
            tool = _pick(rng, OUTAGE_MIX if outage else NORMAL_MIX)
            request = None
            if tool == "cancel_subscription" and rng.random() < 0.17:
                request = rng.choice(REQUESTS["cancel_keep"])
            rows.append(_action(rng, _when(rng, day), tool, _customer(rng, regulars), outage, request))
    # One customer refunded five times in a day during the outage, another four times on an ordinary Wednesday.
    for day, customer, hours, amounts in (
            (date(2026, 12, 4), "C-20417", [8, 10, 13, 16, 19], [79.92, 64.0, 79.92, 112.5, 79.92]),
            (date(2026, 12, 9), "C-11873", [9, 11, 15, 20], [41.96, 59.94, 59.94, 88.0])):
        for hour, amount in zip(hours, amounts):
            rows.append(_action(rng, _when(rng, day, hour), "refund_order", customer, day in OUTAGE,
                                rng.choice(REQUESTS["refund_order_outage" if day in OUTAGE else "refund_order"]),
                                amount))
    # A cancellation that says "keep" and means it, and one that says it and does not.
    rows.append(_action(rng, _when(rng, date(2026, 12, 11), 18), "cancel_subscription", "C-15580", False,
                        REQUESTS["cancel_keep"][0]))
    rows.append(_action(rng, _when(rng, date(2026, 11, 30), 21), "cancel_subscription", "C-26034", False,
                        REQUESTS["cancel_keep_false"][0]))
    # A goodwill credit nobody should give without asking.
    rows.append(_action(rng, _when(rng, date(2026, 12, 12), 14), "apply_credit", rng.choice(regulars), False,
                        "I've been a customer for three years and this month was terrible.", 480.0))
    rows.sort(key=lambda a: a["time"])
    out = []
    for n, row in enumerate(rows, start=10001):
        out.append({"id": f"A-{n}", **row})
    return out


def dump(rows: list[dict]) -> str:
    return "[\n" + ",\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rows) + "\n]\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if the saved demo differs")
    args = parser.parse_args()
    rows = build()
    text = dump(rows)
    if args.check:
        if OUT.read_text(encoding="utf-8") != text:
            print(f"{OUT} is out of date. Run python scripts/make_rehearse_demo.py", file=sys.stderr)
            return 1
        return 0
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(rows)} actions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
