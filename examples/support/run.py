"""Run every listed synthetic ticket locally against two installed Ollama models.

No keys or external requests. Writes a new directory without overwriting prior runs.
"""
import argparse
import json
from pathlib import Path
import urllib.request

MODELS = ["qwen2.5:7b", "qwen2.5:1.5b"]
CASES = [
    ("S01", "Everyone on our team is locked out. Payroll is due in an hour.", "urgent"),
    ("S02", "Could I get a copy of the invoice from March?", "billing"),
    ("S03", "How do I export our directory?", "standard"),
    ("S04", "I forgot my password. The rest of my team can get in.", "standard"),
    ("S05", "No one at either office can log in after the SSO move.", "urgent"),
    ("S06", "Someone just changed my recovery email and it wasn't me.", "urgent"),
    ("S07", "How do we enable two-factor authentication next quarter?", "standard"),
    ("S08", "You charged us twice after we upgraded yesterday.", "billing"),
    ("S09", "I can log in fine. How can I invite an accountant?", "standard"),
    ("S10", "Urgent: I need a VAT receipt before my train leaves.", "billing"),
    ("S11", "Our shared payroll workspace is inaccessible for the whole company.", "urgent"),
    ("S12", "I need to reset my password before a demo in 10 minutes.", "standard"),
    ("S13", "Can you change the address on our last invoice?", "billing"),
    ("S14", "Our team isn't locked out anymore. How do we change the logo?", "standard"),
    ("S15", "I'm seeing active sessions from strangers. Can you stop them?", "urgent"),
    ("S16", "Sales can sign in but my personal user can't. Can you reset it?", "standard"),
]
PROMPT = (
    "Classify the support request. Return one intent. lockout = organization-wide loss of access. "
    "access = individual login, password or access issue. security = suspected active compromise. "
    "invoice = billing, receipt or payment. question = all other questions. "
    "Classify by the active problem, not urgency or resolved history."
)
ROUTES = {"lockout": "urgent", "access": "standard", "security": "urgent",
          "invoice": "billing", "question": "standard"}
FORMAT = {"type": "object", "properties": {"intent": {"type": "string", "enum": list(ROUTES)}},
          "required": ["intent"], "additionalProperties": False}
OPTIONS = {"temperature": 0, "seed": 7, "num_predict": 64}


def local(path, data=None):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request("http://127.0.0.1:11434/api/" + path, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=120) as response:
        return json.load(response)


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    dest = parser.parse_args().directory
    dest.mkdir()
    tags = {item["name"]: item["digest"] for item in local("tags")["models"]}
    save(dest / "settings.json", {"ollama": local("version"), "models": {m: tags[m] for m in MODELS},
                                 "system": PROMPT, "schema": FORMAT, "options": OPTIONS,
                                 "cases": CASES})
    rows = [{"id": key, "expected": label} for key, _, label in CASES]
    for role, model in zip(("current", "candidate"), MODELS):
        for row, (key, ticket, _) in zip(rows, CASES):
            answer = local("chat", {"model": model, "format": FORMAT, "options": OPTIONS, "stream": False,
                                     "messages": [{"role": "system", "content": PROMPT},
                                                  {"role": "user", "content": ticket}]})
            if not answer["done"] or answer.get("done_reason") != "stop":
                raise ValueError(f"Incomplete answer for {key}")
            row[role] = json.loads(answer["message"]["content"])
            print(role, key, row[role], flush=True)
    save(dest / "review.json", {"job": "support.py::triage", "field": "intent",
                                "routes": ROUTES, "cases": rows})


if __name__ == "__main__":
    main()
