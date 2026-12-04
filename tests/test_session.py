import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from core_mini.calculator import calculate
from core_mini.session import read_transcript, run_session


class SessionTests(unittest.TestCase):
    def test_resume_retry_and_undo_save_consistent_turns(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "chat.json"
            answer = Mock(side_effect=["First", "Second", "Second revised", "Third"])

            def chat(commands):
                inputs = iter(commands)
                run_session(answer, read_transcript(path), "balanced", path,
                            read=lambda _: next(inputs), write=lambda _: None)

            chat(["Hello", "/quit"])
            self.assertEqual([t["content"] for t in read_transcript(path)], ["Hello", "First"])
            chat(["/style brief", "/think on", "What next?", "/retry", "/quit"])
            self.assertEqual([t["content"] for t in read_transcript(path)],
                             ["Hello", "First", "What next?", "Second revised"])
            self.assertEqual(answer.call_args.args[1], "brief")
            self.assertEqual(answer.call_args.kwargs["temperature"], 0.7)
            self.assertEqual(answer.call_args.kwargs["think"], "on")
            self.assertEqual(len(answer.call_args.args[0]), 3)
            chat(["/undo", "New direction", "/quit"])
            self.assertEqual([t["content"] for t in read_transcript(path)],
                             ["Hello", "First", "New direction", "Third"])

    def test_malformed_chat_file_is_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "chat.json"
            path.write_text(json.dumps({"version": 1, "messages": [
                {"role":"assistant","content":"First"}, {"role":"user","content":"Hi"},
            ]}))
            with self.assertRaisesRegex(ValueError, "Malformed chat file"):
                read_transcript(path)

    def test_offline_percentages_and_conversions(self):
        cases = {
            "What is 17.5% of 240?": "42",
            "Percent change from 80 to 100.": "25%",
            "Percent change from 0 to 12.": "Percent change from zero is undefined.",
            "Convert 72 °F to °C.": "≈ 22.222222 °C",
            "Convert -40 Celsius to Fahrenheit": "-40 °F",
            "Convert 2.5 km to m": "2500 m",
            "How many people live within 4 km?": None,
            "Convert 5 kg to m": None,
        }
        for prompt, expected in cases.items():
            with self.subTest(prompt=prompt):
                self.assertEqual(calculate(prompt), expected)
