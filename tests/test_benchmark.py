import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/speech_recognition"))
from benchmark import measure, tokens, variants, wer
from spelling import british_units, workshop_units
from benchmark import unit_tokens
from terminology import load_dictionary, review
from noise_reduction import suppress_noise
from timeline import timeline_segment


class BenchmarkTests(unittest.TestCase):
    def test_timeline_review_without_dictionary(self):
        raw = "Fifteen newton metres. 15, not 15."
        word = SimpleNamespace(word=" Fifteen", start=1.0, end=1.5, probability=0.96)
        entry = timeline_segment(SimpleNamespace(text=raw, start=1, end=4, words=[word]))
        self.assertEqual(entry["raw_transcript"], raw)
        self.assertEqual(entry["measurements"], ["15 Nm"])
        self.assertEqual(entry["words"][0]["start_seconds"], 1.0)
        self.assertTrue(entry["review_required"])
        self.assertIn("Repeated value", " ".join(entry["review_flags"]))

    def test_timeline_confidence(self):
        segment = SimpleNamespace(text="Check bolts.", start=0, end=1, words=[])
        self.assertIsNone(timeline_segment(segment)["confidence"])
        segment.words = [SimpleNamespace(word=w, start=i / 2, end=(i+1) / 2, probability=p)
                         for i, (w, p) in enumerate([("Check", 0.9), ("bolts.", 0.3)])]
        entry = timeline_segment(segment)
        self.assertAlmostEqual(entry["confidence"], 0.6)
        self.assertTrue(entry["review_required"])
        segment.words[1].probability = 0.95
        self.assertFalse(timeline_segment(segment)["review_required"])
        segment.text = "Not 50."
        self.assertTrue(timeline_segment(segment)["review_required"])

    def test_gate_preserves_sample_positions(self):
        for length in (1, 16000, 16123):
            audio = np.zeros(length, dtype=np.float32)
            np.testing.assert_array_equal(suppress_noise(audio), audio)
            for index in (0, length // 2, length - 1):
                signal = audio.copy()
                signal[index] = 1
                filtered = suppress_noise(signal)
                self.assertEqual(filtered.shape, signal.shape)
                self.assertEqual(filtered.dtype, np.float32)
                self.assertEqual(np.argmax(np.abs(filtered)), index)
                self.assertTrue(np.isfinite(filtered).all())

    def test_gate_attenuates_stationary_noise(self):
        noise = np.random.default_rng(8).normal(0, 0.05, 32000).astype(np.float32)
        original = noise.copy()
        filtered = suppress_noise(noise)
        self.assertLess(np.std(filtered), np.std(noise))
        np.testing.assert_array_equal(noise, original)

    def test_custom_noise_levels(self):
        audio = np.full(16000, 0.01, dtype=np.float32)
        for db in (30, 15, -5):
            cases = dict(variants(audio, True, [db]))
            noise = cases[f"white_noise_{db}dB"] - audio
            self.assertAlmostEqual(10 * np.log10(np.mean(audio**2) / np.mean(noise**2)),
                                   db, places=3)

    def test_recorded_noise(self):
        audio = np.full(16000, 0.01, dtype=np.float32)
        background = np.tile(np.array([0.1, -0.1], dtype=np.float32), 9000)
        cases = dict(variants(audio, True, [0], background))
        np.testing.assert_allclose(cases["recorded_noise_0dB"], audio + background[:16000] / 10,
                                   atol=1e-7)
        for invalid in (background[:100], np.zeros_like(audio)):
            with self.assertRaises(ValueError):
                list(variants(audio, True, [0], invalid))

    def test_gate_before_recognition(self):
        model = Mock()
        model.transcribe.return_value = ([], None)
        audio = np.random.default_rng(8).normal(0, 0.05, 16000).astype(np.float32)
        row = measure(model, audio, {}, denoise=True)
        np.testing.assert_array_equal(model.transcribe.call_args.args[0], suppress_noise(audio))
        self.assertTrue(row["denoise"])
        self.assertEqual(row["duration_s"], 1)

    def test_dictionary_preserves_model_errors(self):
        model = Mock()
        text = "Wheel speed centre. 15 mm, not 15 mm."
        model.transcribe.return_value = ([SimpleNamespace(text=text, words=[])], None)
        row = measure(model, np.zeros(16000), {"keywords": ["wheel speed sensor"]},
                      dictionary=load_dictionary())
        prompt = model.transcribe.call_args.kwargs["hotwords"]
        self.assertIn("wheel speed sensor", prompt)
        self.assertNotIn("wheel speed centre", prompt)
        self.assertEqual(row["raw_transcript"], text)
        self.assertEqual(row["transcript"], text)
        self.assertEqual(row["keyword_recall_pct"], 0)
        self.assertEqual(row["missed_keywords"], "wheel speed sensor")
        self.assertIn("wheel speed centre", row["review_flags"])

    def test_review_only_flags_known_phrases(self):
        self.assertEqual(review("operator, wheel speed sensor", load_dictionary()), "")
        self.assertEqual(review("RATO", None), "")
        self.assertIn("rattle", review("Rato.", load_dictionary()))

    def test_repeated_value_review(self):
        dictionary = load_dictionary()
        for text in ("15, not 15.", "15 mm, not 15 mm.", "15. Not 15."):
            self.assertIn("Verify audio", review(text, dictionary))
        for text in ("15, not 50.", "15, not 150", "15, not 15.5"):
            self.assertEqual(review(text, dictionary), "")

    def test_workshop_units(self):
        self.assertEqual(workshop_units("thirteen millimetres, 10mm, 2.5 kilograms"),
                         "13 mm, 10 mm, 2.5 kg")
        self.assertEqual(workshop_units("twenty-five Newton-metres, 50 nanometers"),
                         "25 Nm, 50 nm")
        self.assertEqual(workshop_units("The meter reads twelve volts."), "The meter reads 12 V.")
        self.assertEqual(workshop_units("15 Nm, not 50 Nm"), "15 Nm, not 50 Nm")
        self.assertNotEqual(unit_tokens("15 Nm"), unit_tokens("15 nm"))
        self.assertEqual(unit_tokens("three millimeters"), unit_tokens("3mm"))

    def test_measurements(self):
        self.assertEqual(british_units("13 millimeter, 3 millimeters, Newton\nmeters."),
                         "13 millimetre, 3 millimetres, Newton\nmetres.")
        self.assertEqual(british_units("meter and multimeter"), "meter and multimeter")
        model = Mock()
        model.transcribe.return_value = ([SimpleNamespace(text="3 millimeters", words=[])], None)
        row = measure(model, np.zeros(16000), {"text": "3 millimetres"})
        self.assertEqual(row["wer_pct"], 50)
        self.assertEqual(row["british_wer_pct"], 0)

    def test_silero_silence(self):
        model = Mock()
        model.transcribe.return_value = ([], SimpleNamespace(duration_after_vad=0.0))
        audio = np.zeros(16000, dtype=np.float32)
        row = measure(model, audio, {"no_speech": True}, vad=True)
        model.transcribe.assert_called_once_with(
            audio, language="en", word_timestamps=True, vad_filter=True
        )
        self.assertEqual(row["retained_s"], 0)
        self.assertEqual(row["false_words"], 0)

    def test_edit_distance(self):
        self.assertEqual(wer(tokens("Turn the bolt."), tokens("turn a bolt")), 33.33)
        self.assertEqual(wer(["bolt"], []), 100)
        self.assertIsNone(wer([], ["noise"]))

    def test_conditions(self):
        audio = np.full(16000, 0.1, dtype=np.float32)
        cases = dict(variants(audio, True))
        self.assertEqual(len(cases), 5)
        self.assertFalse(cases["silence"].any())
        noise = cases["white_noise_10dB"] - audio
        self.assertAlmostEqual(10 * np.log10(np.mean(audio**2) / np.mean(noise**2)), 10, places=4)

    def test_scoring(self):
        model = Mock()
        words = [SimpleNamespace(word=w, start=i, end=i + 1)
                 for i, w in enumerate(["Step", "turn", "bolt"])]
        model.transcribe.return_value = ([SimpleNamespace(text="Step turn bolt", words=words)], None)
        audio = np.zeros(16000)
        result = measure(model, audio, dict(step_starts=[0.2], keywords=["bolt", "nut"]))
        self.assertEqual(result["start_mae_s"], 0.2)
        self.assertEqual(result["keyword_recall_pct"], 50)
        self.assertIsNone(result["wer_pct"])
        self.assertEqual(measure(model, audio, {"no_speech": True})["false_words"], 3)
