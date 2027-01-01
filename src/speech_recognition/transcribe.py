import argparse
import csv
from pathlib import Path

from faster_whisper import WhisperModel
from spelling import british_units, workshop_units


def main():
    parser = argparse.ArgumentParser(description="Transcribe a workshop recording.")
    parser.add_argument("recording", type=Path, help="Path to the audio or video file")
    parser.add_argument("--vad", action="store_true", help="Enable bundled Silero VAD")
    args = parser.parse_args()

    recording = args.recording
    if not recording.is_file():
        parser.error(f"Recording not found: {recording}")

    model = WhisperModel("small.en", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(
        str(recording), language="en", word_timestamps=True, vad_filter=args.vad
    )

    folder = recording.parent / "outputs" / ("small.en_silero" if args.vad else "small.en")
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{recording.stem}_transcript.csv"
    words_output = folder / f"{recording.stem}_words.csv"
    columns = ["start_seconds", "end_seconds", "text"]

    with (
        output.open("w", newline="", encoding="utf-8-sig") as transcript_file,
        words_output.open("w", newline="", encoding="utf-8-sig") as words_file,
    ):
        transcript_writer = csv.writer(transcript_file)
        words_writer = csv.writer(words_file)
        transcript_writer.writerow(columns)
        words_writer.writerow(columns)

        for segment in segments:
            text = workshop_units(segment.text.strip())
            transcript_writer.writerow([
                f"{segment.start:.2f}", f"{segment.end:.2f}", text
            ])
            print(f"[{segment.start:.2f}s–{segment.end:.2f}s] {text}")

            words = segment.words or []
            # Preserve word boundaries while giving "meters" its preceding context.
            formatted = british_units("\n".join(w.word.strip() for w in words))
            for word, token in zip(words, formatted.split("\n")):
                words_writer.writerow([
                    f"{word.start:.2f}", f"{word.end:.2f}", token
                ])

    print(f"\nTranscript saved to {output.resolve()}")
    print(f"Word timestamps saved to {words_output.resolve()}")

if __name__ == "__main__":
    main()
