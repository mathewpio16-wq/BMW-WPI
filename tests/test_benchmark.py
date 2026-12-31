import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/speech_recognition"))
from benchmark import measure, tokens, variants, wer


class BenchmarkTests(unittest.TestCase):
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
