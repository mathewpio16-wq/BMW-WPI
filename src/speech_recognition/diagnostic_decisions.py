"""Extract reviewable diagnostic statements from a version 1 speech timeline."""
import argparse
import json
import re
from pathlib import Path


# Keep each claim in the speaker's words. A plan does not establish completion.
RULES = (
    ("uncertain", r"\b(?:maybe|might|possibly|probably|not sure|i think|could be)\b"),
    ("reason", r"^because\b"),
    ("negated_action", r"\b(?:didn't|haven't|won't|will not|did not|not going to|don't|not to)\b"),
    ("negated_statement", r"\b(?:not|never|isn't|wasn't|hasn't|no longer)\b"),
    ("decision", r"\b(?:i'm going to|i am going to|i'll|i will|we'll|we need to|i decided to|let's)\b"),
    ("inspection", r"\b(?:checked|inspected|tested|measured)\b"),
    ("reported_action", r"\b(?:replaced|tightened|removed|reconnected|adjusted)\b"),
    ("outcome", r"\b(?:now works|working again|resolved|still (?:there|present|overheating)|gone)\b"),
    ("observation", r"\b(?:no (?:fault|leak|damage|play)|fine|normal|intact|not loose)\b"),
    ("problem", r"\b(?:overheating|loose|broken|damaged|leaking|rattle|faulty|worn)\b"),
)


def extract_decisions(timeline):
    """Return candidate clauses with their enclosing segment times, not action times."""
    if timeline.get("schema_version") != 1 or not isinstance(timeline.get("segments"), list):
        raise ValueError("Expected a version 1 speech timeline with segments")
    events = []
    for index, segment in enumerate(timeline["segments"]):
        text = segment["raw_transcript"]
        clauses = re.split(r"(?<=[.!?;])\s+|,?\s+(?:but|so)\s+|,?\s+(?=because\b)", text,
                           flags=re.I)
        for clause in clauses:
            clause = clause.strip()
            if not clause or clause.endswith("?"):
                continue
            normal = clause.lower().replace("’", "'")
            for category, pattern in RULES:
                if re.search(pattern, normal):
                    events.append(dict(category=category, evidence=clause,
                                       segment_index=index, start_seconds=segment["start_seconds"],
                                       end_seconds=segment["end_seconds"], review_required=True))
                    break
    return dict(schema_version=1, recording=timeline["recording"], events=events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    args = parser.parse_args()
    try:
        result = extract_decisions(json.loads(args.timeline.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(f"Cannot read speech timeline: {exc}")
    stem = args.timeline.stem.removesuffix("_timeline")
    output = args.timeline.with_name(f"{stem}_diagnostics.json")
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {len(result['events'])} candidates to {output}")


if __name__ == "__main__":
    main()
