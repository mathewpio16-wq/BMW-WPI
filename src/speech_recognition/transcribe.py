import argparse
import csv
from pathlib import Path

from faster_whisper import WhisperModel


def main():
    parser = argparse.ArgumentParser(description="Transcribe a workshop recording.")
    parser.add_argument("recording", type=Path, help="Path to the audio or video file")
    args = parser.parse_args()

    recording = args.recording
    if not recording.is_file():
        parser.error(f"Recording not found: {recording}")

    model = WhisperModel("base.en", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(recording), language="en")

    output = recording.with_name(f"{recording.stem}_transcript.csv")
    with output.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["start_seconds", "end_seconds", "text"])

        for segment in segments:
            text = segment.text.strip()
            writer.writerow([f"{segment.start:.2f}", f"{segment.end:.2f}", text])
            print(f"[{segment.start:.2f}s–{segment.end:.2f}s] {text}")

    print(f"\nTranscript saved to {output.resolve()}")


if __name__ == "__main__":
    main()