import argparse
import csv
import re
from pathlib import Path


LABEL = re.compile(r"\b(step|observation|fix|outcome)\b\s*[:.,–—-]?\s*", re.I)
COLUMNS = ["step_number", "step", "observation", "fix", "outcome"]


def extract_steps(transcript):
    labels = list(LABEL.finditer(transcript))
    steps = []

    for index, match in enumerate(labels):
        end = labels[index + 1].start() if index + 1 < len(labels) else len(transcript)
        text = transcript[match.end():end].strip(" ,.;")
        label = match.group(1).lower()

        if label == "step":
            steps.append({
                "step_number": len(steps) + 1,
                "step": text,
                "observation": "",
                "fix": "",
                "outcome": "",
            })
        elif steps and text:
            previous = steps[-1][label]
            steps[-1][label] = f"{previous}; {text}" if previous else text

    return steps


def main():
    parser = argparse.ArgumentParser(description="Extract spoken steps from a transcript.")
    parser.add_argument("transcript", type=Path, help="Transcript CSV from transcribe.py")
    args = parser.parse_args()

    if not args.transcript.is_file():
        parser.error(f"Transcript not found: {args.transcript}")

    with args.transcript.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if "text" not in (reader.fieldnames or []):
            parser.error("The transcript CSV needs a 'text' column.")
        transcript = " ".join(row["text"] for row in reader)

    steps = extract_steps(transcript)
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