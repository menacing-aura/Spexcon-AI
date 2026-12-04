import unittest
from unittest.mock import MagicMock, Mock, patch
from threading import Lock
from types import SimpleNamespace
from contextlib import contextmanager, nullcontext

from core_mini.chat import CoreMini
from core_mini.router import route


def user(text):
    return {"role": "user", "content": text}


class RouterTests(unittest.TestCase):
    def test_first_turn(self):
        for text in ("Calculate 45 × 8.", "Write a function to sort names.",
                     "Pick a unit of mass: (a) meter (b) gram (c) liter"):
            with self.subTest(text=text):
                self.assertEqual(route([user(text)]), "base")
        for text in ("Who developed you?", "I have 2 dogs.", "Explain entropy."):
            with self.subTest(text=text):
                self.assertEqual(route([user(text)]), "adapter")

    def test_follow_up_uses_adapter(self):
        turns = [user("Hi"), {"role": "assistant", "content": "Hello"}, user("Calculate 45 × 8.")]
        self.assertEqual(route(turns), "adapter")


class ChatTests(unittest.TestCase):
    def setUp(self):
        # Exercise the public method without loading model weights.
        self.bot = CoreMini.__new__(CoreMini)
        self.bot.lock = Lock()
        self.bot.model = Mock()
        self.bot.model.parameters.side_effect = lambda: iter([SimpleNamespace(device="cpu")])
        self.bot.model.generation_config = SimpleNamespace(pad_token_id=0)
        self.bot.tokenizer = Mock()
        self.bot.tokenizer.apply_chat_template.side_effect = lambda turns, **_: " ".join(t["content"] for t in turns)

        class Inputs(dict):
            def to(self, device):
                return self

        self.bot.tokenizer.side_effect = lambda text, **_: Inputs(input_ids=SimpleNamespace(shape=(1, len(text))))
        self.bot.tokenizer.decode.return_value = "answer"
        self.bot.model.generate.return_value = MagicMock()
        self.enabled = True

        @contextmanager
        def disable():
            self.enabled = False
            try:
                yield
            finally:
                self.enabled = True

        self.bot.model.disable_adapter.side_effect = disable
        self.torch = patch.dict("sys.modules", torch=SimpleNamespace(inference_mode=nullcontext))
        self.torch.start()
        self.addCleanup(self.torch.stop)

    def test_generation_scope_and_recovery(self):
        for prompt, expected in (("Calculate 1 + 2.", False), ("Hello!", True)):
            def fail(**_):
                self.assertEqual(self.enabled, expected)
                raise RuntimeError("interrupted")

            self.bot.model.generate.side_effect = fail
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                self.bot.answer([user(prompt)])
            self.assertTrue(self.enabled)

    def test_invalid_turns_and_context(self):
        for turns in ([], [user("  ")], [user("Q"), {"role": "assistant", "content": "A"}], [user("x" * 2048)]):
            with self.assertRaises(ValueError):
                self.bot.answer(turns)
        self.bot.model.generate.assert_not_called()

    def test_history_is_trimmed_in_pairs(self):
        turns = [user("x" * 2048), {"role": "assistant", "content": "old reply"}, user("Calculate 1 + 2.")]
        self.assertEqual(self.bot.answer(turns), "answer")
        rendered = self.bot.tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(rendered[1:], turns[-1:])
        self.bot.model.disable_adapter.assert_not_called()
