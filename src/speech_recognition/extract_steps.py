import argparse
import csv
import re
from pathlib import Path


LABEL = re.compile(r"\b(step|observation|fix|outcome)\b\s*[:.,–—-]?\s*", re.I)
COLUMNS = [
    "step_number", "start_seconds", "end_seconds",
    "step", "observation", "fix", "outcome",
]


def extract_steps(rows):
    parts = []
    spans = []
    offset = 0

    for row in rows:
        text = row["text"].strip()
        if not text:
            continue
        parts.append(text)
        spans.append((offset, offset + len(text), row))
        offset += len(text) + 1  # Account for the space between segments.

    transcript = " ".join(parts)
    labels = list(LABEL.finditer(transcript))
    steps = []

    for index, match in enumerate(labels):
        end = labels[index + 1].start() if index + 1 < len(labels) else len(transcript)
        text = transcript[match.end():end].strip(" ,.;")
        label = match.group(1).lower()

        if label == "step":
            start_segment = next(
                row for start, stop, row in spans if start <= match.start() < stop
            )
            steps.append({
                "step_number": len(steps) + 1,
                "start_seconds": start_segment["start_seconds"],
                "end_seconds": start_segment["end_seconds"],
                "step": text,
                "observation": "",
                "fix": "",
                "outcome": "",
            })
        elif steps and text:
            previous = steps[-1][label]
            steps[-1][label] = f"{previous}; {text}" if previous else text

        if steps and (label == "step" or text):
            last_character = len(transcript[:end].rstrip()) - 1
            end_segment = next(
                row for start, stop, row in spans if start <= last_character < stop
            )
            steps[-1]["end_seconds"] = end_segment["end_seconds"]

    return steps


def main():
    parser = argparse.ArgumentParser(description="Extract spoken steps from a transcript.")
    parser.add_argument("transcript", type=Path, help="Transcript CSV from transcribe.py")
    args = parser.parse_args()

    if not args.transcript.is_file():
        parser.error(f"Transcript not found: {args.transcript}")

    with args.transcript.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required_columns = {"text", "start_seconds", "end_seconds"}
        if not required_columns.issubset(reader.fieldnames or []):
            parser.error("The transcript CSV needs text, start_seconds and end_seconds.")
        rows = list(reader)

    steps = extract_steps(rows)
    if not steps:
        parser.error("No 'Step' label was found. Check the transcript for the spoken labels.")

    name = args.transcript.stem.removesuffix("_transcript")
    output = args.transcript.with_name(f"{name}_steps.csv")

    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(steps)

    print(f"Saved {len(steps)} steps to {output}")


if __name__ == "__main__":
    main()
