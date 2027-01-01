"""Speech evidence for alignment with video from the same recording."""
import re

from spelling import measurements, workshop_units
from terminology import review


def timeline_segment(segment, dictionary=None):
    raw = segment.text.strip()
    text = workshop_units(raw)
    values = measurements(text)
    words = [
        dict(text=w.word.strip(), start_seconds=float(w.start), end_seconds=float(w.end),
             confidence=float(w.probability))
        for w in segment.words or []
    ]
    flags = []
    if values:
        flags.append("Verify measurements against source evidence.")
    if re.search(r"\b(?:not|instead|correction|actually)\b", raw, re.I):
        flags.append("Check possible correction or negation.")
    if not words:
        flags.append("Word timing and confidence unavailable.")
    elif any(w["confidence"] < 0.5 for w in words):
        flags.append("Word confidence below 0.5.")
    extra = review(raw, dictionary)
    if extra:
        flags.extend(extra.split(" | "))
    return dict(start_seconds=float(segment.start), end_seconds=float(segment.end),
                raw_transcript=raw, transcript=text, measurements=values, words=words,
                confidence=sum(w["confidence"] for w in words) / len(words) if words else None,
                review_required=bool(flags), review_flags=flags)
