import argparse
import csv
import json
from pathlib import Path

from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from noise_reduction import suppress_noise
from terminology import hints, load_dictionary, review
from spelling import british_units
from timeline import timeline_segment


def main():
    parser = argparse.ArgumentParser(description="Transcribe a workshop recording.")
    parser.add_argument("recording", type=Path, help="Path to the audio or video file")
    parser.add_argument("--vad", action="store_true", help="Enable bundled Silero VAD")
    parser.add_argument("--model", default="small.en")
    parser.add_argument("--denoise", action="store_true", help="Apply offline spectral gating before VAD")
    parser.add_argument("--dictionary", action="store_true", help="Use automotive vocabulary hints")
    args = parser.parse_args()

    recording = args.recording
    if not recording.is_file():
        parser.error(f"Recording not found: {recording}")

    dictionary = load_dictionary() if args.dictionary else None
    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    source = str(recording)
    if args.denoise:
        source = suppress_noise(decode_audio(source, sampling_rate=16000))
    segments, _ = model.transcribe(
        source, language="en", word_timestamps=True, vad_filter=args.vad,
        **hints(dictionary)
    )

    name = Path(args.model).name + ("_silero" if args.vad else "")
    if args.denoise:
        name += "_denoised"
    folder = recording.parent / "outputs" / (name + ("_dictionary" if dictionary else ""))
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{recording.stem}_transcript.csv"
    words_output = folder / f"{recording.stem}_words.csv"
    timeline_output = folder / f"{recording.stem}_timeline.json"
    timeline = dict(schema_version=1, recording=recording.name, model=args.model,
                    vad=args.vad, denoise=args.denoise, dictionary=args.dictionary,
                    segments=[])
    columns = ["start_seconds", "end_seconds", "text"]

    with (
        output.open("w", newline="", encoding="utf-8-sig") as transcript_file,
        words_output.open("w", newline="", encoding="utf-8-sig") as words_file,
    ):
        transcript_writer = csv.writer(transcript_file)
        words_writer = csv.writer(words_file)
        transcript_writer.writerow(columns + (["raw_text", "review_flags"] if dictionary else []))
        words_writer.writerow(columns)

        for segment in segments:
            entry = timeline_segment(segment, dictionary)
            timeline["segments"].append(entry)
            text = entry["transcript"]
            row = [f"{segment.start:.2f}", f"{segment.end:.2f}", text]
            if dictionary:
                row.extend([segment.text.strip(), review(segment.text, dictionary)])
            transcript_writer.writerow(row)
            print(f"[{segment.start:.2f}s–{segment.end:.2f}s] {text}")

            words = segment.words or []
            # Preserve word boundaries while giving "meters" its preceding context.
            formatted = british_units("\n".join(w.word.strip() for w in words))
            for word, token in zip(words, formatted.split("\n")):
                words_writer.writerow([
                    f"{word.start:.2f}", f"{word.end:.2f}", token
                ])

    timeline_output.write_text(json.dumps(timeline, ensure_ascii=False, indent=2,
                                          allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nTranscript saved to {output.resolve()}")
    print(f"Timeline saved to {timeline_output.resolve()}")
    print(f"Word timestamps saved to {words_output.resolve()}")

if __name__ == "__main__":
    main()
