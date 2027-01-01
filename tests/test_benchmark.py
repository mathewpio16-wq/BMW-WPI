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


class BenchmarkTests(unittest.TestCase):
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
