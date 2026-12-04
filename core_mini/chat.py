"""Generate a response using the evaluated base and v0.3 adapter on one GPU."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
from threading import Lock
import re

from .calculator import calculate
from .router import route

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
CONTEXT_LENGTH = 2048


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

    def answer(self, messages, max_new_tokens=192, *, conversation=True):
        if not messages or len(messages) % 2 == 0:
            raise ValueError("Send alternating user and assistant messages ending with a user question.")
        for i, msg in enumerate(messages):
            if msg["role"] != ("assistant" if i % 2 else "user") or not isinstance(msg["content"], str) or not msg["content"].strip():
                raise ValueError("Expected alternating, nonempty text messages.")
        if not 1 <= max_new_tokens < CONTEXT_LENGTH:
            raise ValueError("Invalid generation budget.")
        if conversation:
            exact = calculate(messages[-1]["content"])
            if exact is not None:
                return exact

        import torch

        choice = route(messages)
        system = system_for(messages, choice) if conversation else SYSTEM
        turns = list(messages)
        while turns:
            text = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": system}, *turns], tokenize=False, add_generation_prompt=True,
            )
            inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
            length = inputs["input_ids"].shape[-1]
            if length + max_new_tokens <= CONTEXT_LENGTH:
                break
            turns = turns[2:]
        else:
            raise ValueError("The last message exceeds the context window.")

        inputs = inputs.to(next(self.model.parameters()).device)
        gen = deepcopy(self.model.generation_config)
        gen.do_sample, gen.num_beams, gen.max_new_tokens = False, 1, max_new_tokens
        gen.temperature = gen.top_p = gen.top_k = gen.repetition_penalty = None
        if gen.pad_token_id is None:
            gen.pad_token_id = self.tokenizer.eos_token_id
        # Disabling PEFT changes model-wide state. Serialize both generation paths.
        with self.lock, torch.inference_mode():
            with self.model.disable_adapter() if choice == "base" else nullcontext():
                output = self.model.generate(**inputs, generation_config=gen)
        return self.tokenizer.decode(output[0, length:], skip_special_tokens=True).strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True, type=Path)
    parser.add_argument("--neutral", action="store_true", help="Use the original prompt and generation paths.")
    parser.add_argument("prompt")
    args = parser.parse_args()
    print(CoreMini(args.adapter).answer([{"role": "user", "content": args.prompt}], conversation=not args.neutral))
