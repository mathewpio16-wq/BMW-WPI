"""Benchmark workshop recordings with optional controlled noise and silence."""
import argparse
import csv
import json
import re
from pathlib import Path
from time import perf_counter

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio

from extract_steps import extract_steps
from spelling import british_units, workshop_units


def tokens(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text.lower().replace("’", "'"))


def unit_tokens(text):
    formatted = workshop_units(text).replace("’", "'")
    # Keep torque distinct from nanometres and retain decimal points.
    return [w if w in {"Nm", "nm"} else w.lower() for w in
            re.findall(r"\d+\.\d+|[a-z0-9]+(?:'[a-z0-9]+)*", formatted, re.I)]


def wer(reference, actual):
    if not reference:
        return None
    previous = list(range(len(actual) + 1))
    for i, expected in enumerate(reference, 1):
        current = [i]
        for j, word in enumerate(actual, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (expected != word)))
        previous = current
    return round(100 * previous[-1] / len(reference), 2)


def variants(audio, stress):
    yield "original", audio
    if stress:
        noise = np.random.default_rng(42).standard_normal(audio.shape, dtype=np.float32)
        rms = np.sqrt(np.mean(audio ** 2))
        if rms:
            noise *= rms / np.sqrt(np.mean(noise ** 2))
            for db in (20, 10, 0):
                mixed = audio + noise * 10 ** (-db / 20)
                yield f"white_noise_{db}dB", mixed / max(1.0, np.max(np.abs(mixed)))
        yield "silence", np.zeros_like(audio)


def measure(model, audio, ref, vad=False):
    start = perf_counter()
    segments, info = model.transcribe(audio, language="en", word_timestamps=True, vad_filter=vad)
    segments = list(segments)
    elapsed = perf_counter() - start
    text = " ".join(s.text.strip() for s in segments)
    formatted = workshop_units(text)
    words = tokens(formatted)
    rows = [dict(text=w.word, start_seconds=w.start, end_seconds=w.end)
            for s in segments for w in s.words or []]
    steps = extract_steps(rows)
    starts = [round(s["start_seconds"], 2) for s in steps]
    expected = ref.get("step_starts")
    errors = None
    if expected and len(expected) == len(starts):
        errors = round(sum(abs(a - b) for a, b in zip(expected, starts)) / len(starts), 3)
    keywords = ref.get("keywords", [])
    normalized = " " + " ".join(words) + " "
    hits = sum((" " + " ".join(tokens(workshop_units(k))) + " ") in normalized for k in keywords)
    duration = len(audio) / 16000
    return dict(vad="silero_v6" if vad else "off",
                retained_s=round(info.duration_after_vad, 3) if vad else round(duration, 3),
                duration_s=round(duration, 3), processing_s=round(elapsed, 3),
                real_time_factor=round(elapsed / duration, 3), word_count=len(words),
                wer_pct=wer(tokens(ref.get("text", "")), tokens(text)),
                british_wer_pct=wer(tokens(british_units(ref.get("text", ""))), tokens(british_units(text))),
                unit_wer_pct=wer(unit_tokens(ref.get("text", "")), unit_tokens(text)),
                keyword_recall_pct=round(100 * hits / len(keywords), 2) if keywords else None,
                false_words=len(words) if ref.get("no_speech") else None,
                label_count=len(steps), label_starts_s=json.dumps(starts),
                count_matches=len(starts) == len(expected) if expected is not None else None,
                start_mae_s=errors, transcript=formatted, raw_transcript=text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path,
                        default=Path(__file__).with_name("recordings"))
    parser.add_argument("--model", default="base.en")
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--vad", action="store_true", help="Enable bundled Silero VAD")
    args = parser.parse_args()
    formats = {".mp4", ".wav", ".mp3", ".m4a", ".mov", ".flac", ".webm", ".ogg"}
    files = sorted(p for p in args.folder.glob("*") if p.is_file() and p.suffix.lower() in formats)
    if not files:
        parser.error("No supported recordings found")
    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    results = []
    failed = False
    for path in files:
        try:
            sidecar = path.with_suffix(".reference.json")
            ref = json.loads(sidecar.read_text(encoding="utf-8-sig")) if sidecar.exists() else {}
            audio = decode_audio(str(path), sampling_rate=16000)
            if not audio.size:
                raise ValueError("Empty audio")
            baseline = None
            for condition, samples in variants(audio, args.stress):
                reference = {"no_speech": True, "step_starts": []} if condition == "silence" else ref
                row = measure(model, samples, reference, vad=args.vad)
                actual = tokens(row["raw_transcript"])
                if condition == "original":
                    baseline = actual
                drift = wer(baseline, actual) if condition.startswith("white_noise") else None
                results.append(dict(file=path.name, model=args.model, condition=condition,
                                    change_vs_original_pct=drift, **row))
                print(path.name, condition, row["processing_s"], row["label_starts_s"], drift)
        except Exception as exc:
            failed = True
            print(f"Failed {path.name}: {exc}")
    if results:
        suffix = "_silero" if args.vad else ""
        folder = args.folder / "benchmarks"
        folder.mkdir(exist_ok=True)
        output = folder / f"benchmark_{Path(args.model).name}{suffix}.csv"
        with output.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(output)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
