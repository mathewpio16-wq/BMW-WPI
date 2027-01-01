import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/speech_recognition"))
from diagnostic_decisions import extract_decisions


def candidates(text):
    segment = dict(raw_transcript=text, start_seconds=2.1, end_seconds=9.3)
    return extract_decisions(dict(schema_version=1, recording="example.mp4",
                                  segments=[segment]))["events"]


class DiagnosticTests(unittest.TestCase):
    def test_plan_is_not_a_completed_repair(self):
        events = candidates("The engine is overheating. I've checked the coolant level "
                            "and it's fine, so I’m going to inspect the thermostat.")
        self.assertEqual([e["category"] for e in events], ["problem", "inspection", "decision"])
        self.assertEqual(events[-1]["evidence"], "I’m going to inspect the thermostat.")
        self.assertEqual(events[-1]["start_seconds"], 2.1)
        self.assertTrue(all(e["review_required"] for e in events))

    def test_explicit_reason(self):
        events = candidates("I replaced the clip because it was broken. It now works.")
        self.assertEqual([e["category"] for e in events], ["reported_action", "reason", "outcome"])

    def test_uncertainty_and_negation(self):
        events = candidates("I didn't replace the clip. It might be loose.")
        self.assertEqual([e["category"] for e in events], ["negated_action", "uncertain"])

    def test_no_evidence(self):
        self.assertEqual(candidates("The fault isn't resolved.")[0]["category"], "negated_statement")
        self.assertEqual(candidates("Is it loose? Good morning."), [])
        with self.assertRaises(ValueError):
            extract_decisions({})
