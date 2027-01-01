"""Supply vocabulary during decoding and suggest human checks afterwards."""
import json
import re
from pathlib import Path

from spelling import workshop_units


def load_dictionary():
    path = Path(__file__).resolve().parents[2] / "config" / "automotive_terms.json"
    return json.loads(path.read_text(encoding="utf-8"))


def hints(dictionary):
    if not dictionary:
        return {}
    terms = [term for group in dictionary["terms"].values() for term in group]
    return {"hotwords": ", ".join(terms)}


def review(text, dictionary):
    flags = [
        f"{phrase} (check for {candidate})"
        for phrase, candidate in (dictionary or {}).get("review", {}).items()
        if re.search(r"\b" + re.escape(phrase) + r"\b", text, re.I)
    ]
    formatted = workshop_units(text)
    if re.search(r"(?<![\d.])(\d+(?:\.\d+)?)(?:\s+(?:mm|Nm|kg|V|kPa))?\s*[,.]?\s+not\s+\1\b(?!\.\d)",
                 formatted, re.I):
        flags.append("Repeated value in spoken correction. Verify audio and units.")
    return " | ".join(flags)
