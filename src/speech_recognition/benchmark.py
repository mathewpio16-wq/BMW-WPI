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
from noise_reduction import suppress_noise
from terminology import hints, load_dictionary, review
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


def variants(audio, stress, levels=(20, 10, 0), background=None):
    yield "original", audio
    if stress:
        if background is None:
            noise = np.random.default_rng(42).standard_normal(audio.shape, dtype=np.float32)
            label = "white_noise"
        else:
            if len(background) < len(audio):
                raise ValueError("Background recording must cover the full clip")
            noise = background[:len(audio)].copy()
            label = "recorded_noise"
            if not noise.any():
                raise ValueError("Background recording contains only silence")
        rms = np.sqrt(np.mean(audio ** 2))
        if rms:
            noise *= rms / np.sqrt(np.mean(noise ** 2))
            for db in levels:
                mixed = audio + noise * 10 ** (-db / 20)
                yield f"{label}_{db}dB", mixed / max(1.0, np.max(np.abs(mixed)))
        yield "silence", np.zeros_like(audio)


def measure(model, audio, ref, vad=False, dictionary=None, denoise=False):
    start = perf_counter()
    if denoise:
        audio = suppress_noise(audio)
    filter_s = perf_counter() - start if denoise else 0
    segments, info = model.transcribe(audio, language="en", word_timestamps=True,
                                      vad_filter=vad, **hints(dictionary))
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
    missed = [k for k in keywords if (" " + " ".join(tokens(workshop_units(k))) + " ") not in normalized]
    hits = len(keywords) - len(missed)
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
                start_mae_s=errors, transcript=formatted, raw_transcript=text,
                dictionary=bool(dictionary), missed_keywords=" | ".join(missed),
                review_flags=review(text, dictionary), denoise=denoise,
                filter_s=round(filter_s, 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path,
                        default=Path(__file__).with_name("recordings"))
    parser.add_argument("--model", default="base.en")
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--denoise", action="store_true", help="Apply spectral gating before VAD")
    parser.add_argument("--background", type=Path, help="Use recorded noise instead of white noise")
    parser.add_argument("--snr", nargs="+", type=int, help="White noise SNR levels in dB")
    parser.add_argument("--dictionary", action="store_true", help="Use automotive vocabulary hints")
    parser.add_argument("--report-dir", type=Path, help="Separate experiment output directory")
    parser.add_argument("--vad", action="store_true", help="Enable bundled Silero VAD")
    args = parser.parse_args()
    formats = {".mp4", ".wav", ".mp3", ".m4a", ".mov", ".flac", ".webm", ".ogg"}
    single = args.folder.is_file()
    candidates = [args.folder] if single else args.folder.glob("*")
    files = sorted(p for p in candidates if p.is_file() and p.suffix.lower() in formats)
    background = None
    if args.background:
        if not args.background.is_file():
            parser.error("Background recording not found")
        files = [p for p in files if p.resolve() != args.background.resolve()]
        background = decode_audio(str(args.background), sampling_rate=16000)
    if not files:
        parser.error("No supported recordings found")
    dictionary = load_dictionary() if args.dictionary else None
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
            stress = args.stress or bool(args.snr) or background is not None
            for condition, samples in variants(audio, stress, args.snr or (20, 10, 0), background):
                reference = {"no_speech": True, "step_starts": []} if condition == "silence" else ref
                row = measure(model, samples, reference, vad=args.vad, dictionary=dictionary,
                              denoise=args.denoise)
                actual = tokens(row["raw_transcript"])
                if condition == "original":
                    baseline = actual
                drift = wer(baseline, actual) if "_noise_" in condition else None
                results.append(dict(file=path.name, model=args.model, condition=condition,
                                    change_vs_original_pct=drift, **row))
                print(path.name, condition, row["processing_s"], row["unit_wer_pct"], flush=True)
        except Exception as exc:
            failed = True
            print(f"Failed {path.name}: {exc}")
    if results:
        suffix = "_silero" if args.vad else ""
        if args.dictionary:
            suffix += "_dictionary"
        if args.denoise:
            suffix += "_denoised"
        if args.background:
            suffix += "_bg_" + args.background.stem
        if single:
            suffix += "_" + args.folder.stem
        folder = args.report_dir or (args.folder.parent if single else args.folder) / "benchmarks"
        folder.mkdir(parents=True, exist_ok=True)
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
