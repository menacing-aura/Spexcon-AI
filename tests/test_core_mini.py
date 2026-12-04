import unittest
from unittest.mock import MagicMock, Mock, patch
from threading import Lock
from types import SimpleNamespace
from contextlib import contextmanager, nullcontext

from core_mini.calculator import calculate
from core_mini.chat import CASUAL_SYSTEM, DRAFT_TOKENS, REVIEW_PROMPT, SYSTEM, CoreMini, system_for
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
                self.bot.answer([user(prompt)], conversation=False)
            self.assertTrue(self.enabled)

    def test_invalid_turns_and_context(self):
        for turns in ([], [user("  ")], [user("Q"), {"role": "assistant", "content": "A"}], [user("x" * 2048)]):
            with self.assertRaises(ValueError):
                self.bot.answer(turns)
        self.bot.model.generate.assert_not_called()

    def test_history_is_trimmed_in_pairs(self):
        turns = [user("x" * 2048), {"role": "assistant", "content": "old reply"}, user("Calculate 1 + 2.")]
        self.assertEqual(self.bot.answer(turns, conversation=False), "answer")
        rendered = self.bot.tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(rendered[1:], turns[-1:])
        self.bot.model.disable_adapter.assert_not_called()

    def test_calculation_uses_last_turn_without_generation(self):
        turns = [user("Hey"), {"role": "assistant", "content": "Hello"}, user("Calculate (12 − 3) ÷ 2.")]
        self.assertEqual(self.bot.answer(turns, think="on"), "9/2")
        self.bot.model.generate.assert_not_called()

    def test_retry_sampling_and_style_are_per_reply(self):
        self.bot.answer([user("Hello!")], style="brief", temperature=0.7)
        replay = self.bot.model.generate.call_args.kwargs["generation_config"]
        self.assertTrue(replay.do_sample)
        self.assertEqual(replay.temperature, 0.7)
        system = self.bot.tokenizer.apply_chat_template.call_args.args[0][0]["content"]
        self.assertIn("Keep it concise.", system)
        self.bot.answer([user("Hello!")])
        regular = self.bot.model.generate.call_args.kwargs["generation_config"]
        self.assertFalse(regular.do_sample)
        self.assertIsNone(regular.temperature)

    def test_auto_checks_a_hard_answer_and_returns_only_the_revision(self):
        question = user("Write a function that sorts names.")
        self.bot.tokenizer.decode.side_effect = ["provisional draft", "checked final"]
        self.assertEqual(self.bot.answer([question], temperature=0.7), "checked final")
        draft, final = self.bot.model.generate.call_args_list
        self.assertEqual(draft.kwargs["generation_config"].max_new_tokens, DRAFT_TOKENS)
        self.assertFalse(draft.kwargs["generation_config"].do_sample)
        self.assertTrue(final.kwargs["generation_config"].do_sample)
        prompt = self.bot.tokenizer.apply_chat_template.call_args.args[0]
        self.assertEqual(prompt[1:], [
            question, {"role": "assistant", "content": "provisional draft"}, user(REVIEW_PROMPT),
        ])
        self.assertTrue(self.enabled)

    def test_review_obeys_manual_modes(self):
        for question, mode, count in [
            ("Hello!", "auto", 1), ("Hello!", "on", 2),
            ("Write a function that sorts names.", "off", 1),
        ]:
            with self.subTest(mode=mode):
                self.bot.model.generate.reset_mock()
                self.bot.answer([user(question)], think=mode)
                self.assertEqual(self.bot.model.generate.call_count, count)

    def test_review_falls_back_when_draft_cannot_fit_in_final_prompt(self):
        question = user("x" * 1600)
        self.bot.tokenizer.decode.side_effect = ["x" * 128, "ordinary final"]
        self.assertEqual(self.bot.answer([question], think="on"), "ordinary final")
        self.assertEqual(self.bot.model.generate.call_count, 2)
        final_input = self.bot.model.generate.call_args_list[-1].kwargs["input_ids"]
        self.assertEqual(final_input.shape[-1], len(SYSTEM) + 1 + len(question["content"]))


class ConversationPolicyTests(unittest.TestCase):
    def test_technical_requests_keep_neutral_prompt(self):
        self.assertEqual(system_for([user("Hi, write a function that sorts names.")], "base"), SYSTEM)
        self.assertEqual(system_for([user("Explain entropy.")], "adapter"), SYSTEM)

    def test_casual_followup_keeps_direct_tone(self):
        turns = [user("I’m nervous about my talk."), {"role": "assistant", "content": "You can rehearse it."},
                 user("Yeah, it’s the first sentence that worries me.")]
        self.assertEqual(system_for(turns, "adapter"), CASUAL_SYSTEM)

    def test_exact_arithmetic_defers_on_non_arithmetic(self):
        self.assertEqual(calculate("What is 0.1 + 0.2?"), "3/10")
        self.assertEqual(calculate("Calculate (0.1 + 0.2) × 3."), "9/10")
        self.assertEqual(calculate("1 ÷ 0"), "Division by zero is undefined.")
        for prompt in ("2 ** 99", "9 // 2", "1 / 0 + 2 ** 3", "2 ^ 3", "Apply a 20% discount to 30",
                       "Calculate 2+3 and explain", "Calculate 8 + float(4)", "2", "9/3\nprint(2)"):
            with self.subTest(prompt=prompt):
                self.assertIsNone(calculate(prompt))
