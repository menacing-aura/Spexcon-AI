"""Generate a response using the evaluated base and v0.3 adapter on one GPU."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import re
from threading import Lock

from .calculator import calculate
from .router import CODE, route
from .session import STYLES, THINK_MODES, read_transcript, run_session

BASE = "unsloth/Ministral-3-3B-Instruct-2512-unsloth-bnb-4bit"
REVISION = "3ceb2ca98a6774fed19b19fc98d46d7f0d7dd49a"
SYSTEM = "Answer accurately and match your level of detail to the request."
CASUAL_SYSTEM = (
    "Talk to the user directly, in plain language. Match their tone and use relevant facts from earlier turns. "
    "Respond to what they actually said. Be warm when it helps and brief for small talk. "
    "Start with the useful part. Skip generic greetings, canned sympathy, and routine sign-offs. "
    "Follow any requested format and be honest about what you know."
)
SOCIAL = re.compile(
    r"^(?:hey|hi|hello|yo|good (?:morning|evening)|thanks|thank you)\b|"
    r"\b(?:i(?:'m| am) (?:feeling|nervous|worried|excited|tired|bored|stressed)|"
    r"rough day|long day|made me (?:happy|sad)|i (?:got the job|passed|failed)|"
    r"feel(?:ing)? (?:down|bad|great|better|lonely)|what's up|how are you)\b",
    re.I,
)
FOLLOWUP = re.compile(r"^(?:yeah|exactly|right|that|it|i know|i guess|same|maybe|okay|ok|and|but)\b", re.I)
REVIEW_TASK = re.compile(
    r"\b(?:do the math|calculate|compute|debug|double.check|check my (?:work|math|logic)|"
    r"trade.offs?|step by step|pros and cons|compare|diagnose|derive|"
    r"prove that|verify (?:whether|that)|what would happen if)\b",
    re.I,
)
DRAFT_PROMPT = (
    "Write a short preliminary answer to the user's latest request. Include any important assumptions, "
    "calculations, or constraints a reviewer should verify."
)
REVIEW_PROMPT = (
    "Review that preliminary answer against my preceding request. Independently check its facts, "
    "calculations, assumptions, and requested format. Correct any mistakes and give only the final answer "
    "to my preceding request. Follow my original instructions and do not mention the review."
)
CONTEXT_LENGTH = 2048
DRAFT_TOKENS = 128


def system_for(messages, choice):
    if choice == "base":
        return SYSTEM
    prompt = messages[-1]["content"].strip().replace("’", "'")
    cue = bool(SOCIAL.search(prompt))
    if len(messages) > 1 and FOLLOWUP.search(prompt):
        prior = messages[-3]["content"].strip().replace("’", "'")
        cue = cue or bool(SOCIAL.search(prior))
    return CASUAL_SYSTEM if cue else SYSTEM


class CoreMini:
    def __init__(self, adapter):
        # Unsloth must load before Transformers and PEFT.
        from unsloth import FastLanguageModel
        import torch
        from peft import PeftModel
        from transformers import AutoTokenizer

        adapter = Path(adapter)
        config = json.loads((adapter / "adapter_config.json").read_text())
        if (config["base_model_name_or_path"], config["revision"]) != (BASE, REVISION):
            raise ValueError("Use the v0.3 SFT adapter built against the pinned base.")
        base, native = FastLanguageModel.from_pretrained(
            model_name=BASE, revision=REVISION, max_seq_length=CONTEXT_LENGTH,
            load_in_4bit=True, dtype=torch.float16,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION, fix_mistral_regex=True)
        self.tokenizer.chat_template = native.chat_template
        self.model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False)
        FastLanguageModel.for_inference(self.model)
        self.model.eval()
        self.lock = Lock()

    def answer(
        self, messages, max_new_tokens=192, *, conversation=True, style="balanced", temperature=None, think="auto",
    ):
        if not messages or len(messages) % 2 == 0:
            raise ValueError("Send alternating user and assistant messages ending with a user question.")
        for i, msg in enumerate(messages):
            if msg["role"] != ("assistant" if i % 2 else "user") or not isinstance(msg["content"], str) or not msg["content"].strip():
                raise ValueError("Expected alternating, nonempty text messages.")
        if not 1 <= max_new_tokens < CONTEXT_LENGTH:
            raise ValueError("Invalid generation budget.")
        if style not in STYLES:
            raise ValueError(f"Unknown reply style: {style}")
        if think not in THINK_MODES:
            raise ValueError(f"Unknown thinking mode: {think}")
        if temperature is not None and not 0.1 <= temperature <= 2:
            raise ValueError("Temperature must be between 0.1 and 2.")
        if conversation:
            exact = calculate(messages[-1]["content"])
            if exact is not None:
                return exact

        choice = route(messages)
        system = system_for(messages, choice) if conversation else SYSTEM
        style_prompt, _ = STYLES[style]
        if style_prompt:
            system += " " + style_prompt
        turns = list(messages)
        while turns:
            inputs = self._inputs(turns, system)
            if self._fits(inputs, max_new_tokens):
                break
            turns = turns[2:]
        else:
            raise ValueError("The last message exceeds the context window.")

        question = messages[-1]["content"]
        should_review = think == "on" or (
            think == "auto" and conversation
            and (choice == "base" or REVIEW_TASK.search(question) or CODE.search(question))
        )
        if should_review:
            draft_inputs = self._inputs(turns, system + " " + DRAFT_PROMPT)
            if self._fits(draft_inputs, DRAFT_TOKENS):
                draft = self._generate(draft_inputs, choice, DRAFT_TOKENS, None)
                if draft:
                    review_turns = [
                        *turns,
                        {"role": "assistant", "content": draft},
                        {"role": "user", "content": REVIEW_PROMPT},
                    ]
                    review_inputs = self._inputs(review_turns, system)
                    if self._fits(review_inputs, max_new_tokens):
                        inputs = review_inputs
        return self._generate(inputs, choice, max_new_tokens, temperature)

    def _inputs(self, turns, system):
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, *turns], tokenize=False, add_generation_prompt=True,
        )
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False)

    @staticmethod
    def _fits(inputs, budget):
        return inputs["input_ids"].shape[-1] + budget <= CONTEXT_LENGTH

    def _generate(self, inputs, choice, max_new_tokens, temperature):
        import torch

        length = inputs["input_ids"].shape[-1]
        inputs = inputs.to(next(self.model.parameters()).device)
        gen = deepcopy(self.model.generation_config)
        gen.do_sample, gen.num_beams, gen.max_new_tokens = False, 1, max_new_tokens
        gen.temperature = gen.top_p = gen.top_k = gen.repetition_penalty = None
        if temperature is not None:
            gen.do_sample, gen.temperature, gen.top_p = True, temperature, 0.9
            gen.top_k = 0
        if gen.pad_token_id is None:
            gen.pad_token_id = self.tokenizer.eos_token_id
        # Disabling PEFT changes model-wide state. Serialize both generation paths.
        with self.lock, torch.inference_mode():
            with self.model.disable_adapter() if choice == "base" else nullcontext():
                output = self.model.generate(**inputs, generation_config=gen)
        return self.tokenizer.decode(output[0, length:], skip_special_tokens=True).strip()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, help="Local v0.3 adapter. Required for model-generated replies.")
    parser.add_argument("--neutral", action="store_true", help="Use the original prompt and generation paths.")
    parser.add_argument("--style", choices=STYLES, default="balanced")
    parser.add_argument("--think", choices=THINK_MODES, default="auto", help="Review a draft before the final reply.")
    parser.add_argument("--chat-file", type=Path, help="Save and resume this terminal chat in a local JSON file.")
    parser.add_argument("prompt", nargs="?", help="Omit to start a terminal chat.")
    args = parser.parse_args(argv)
    if args.chat_file and args.prompt is not None:
        parser.error("--chat-file is for interactive chat. Omit the one-shot prompt.")

    model = None

    def answer(messages, style, temperature=None, think=args.think):
        nonlocal model
        if not args.neutral:
            exact = calculate(messages[-1]["content"])
            if exact is not None:
                return exact
        if args.adapter is None:
            raise ValueError("Add --adapter PATH for model-generated replies.")
        if model is None:
            model = CoreMini(args.adapter)
        return model.answer(messages, STYLES[style][1], conversation=not args.neutral,
                            style=style, temperature=temperature, think=think)

    try:
        if args.prompt is not None:
            print(answer([{"role": "user", "content": args.prompt}], args.style))
        else:
            messages = read_transcript(args.chat_file)
            run_session(answer, messages, args.style, args.chat_file, think=args.think)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
