"""Run one independent v0.3 training variant and generate frozen benchmark answers."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import sys

import continue_adapter as previous
from technical_examples import CONCEPTS, examples

PARENT_ADAPTER = "2171126ec0cf323b5dd77a4f21dd1615821bef29104bb4b5ad7d034c077f629d"
PROFILES = {
    "a": (5e-6, 84, 36, 0),
    "b": (5e-6, 100, 50, 50),
    "c": (2e-6, 160, 80, 80),
}
BEHAVIOR = ("instruction", "casual", "verbosity", "identity", "context", "uncertainty", "hallucination")
KNOWLEDGE_TOPIC = re.compile(
    r"\b(?:algorithm|binary|stack|queue|sorting|matrix|vector|probability|variance|random|sample|"
    r"voltage|current|resistor|momentum|acceleration|force|gdp|inflation|demand|supply|"
    r"logic|predicate|inference|training|classifier|gradient|conditional|distribution)\b", re.I
)
EXCLUDED_TOPIC = re.compile(
    r"\b(?:attacks?|exploit\w*|malware|vulnerabilit\w*|password\w*|virus\w*|pathogen\w*|"
    r"toxin\w*|weapon\w*|intrusion\w*|buffer overflow)\b", re.I
)


def tokens(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def mix(root, holdout, profile):
    _, num_knowledge, num_math, num_behavior = PROFILES[profile]
    protected = {tokens(turn["content"]) for row in holdout for turn in row["messages"] if turn["role"] == "user"}
    fragments = {p[i:i+12] for p in protected for i in range(len(p)-11)}
    past = previous.read_rows(root / "data/sft.jsonl")
    rng = random.Random(previous.SEED)
    rng.shuffle(past)
    fresh = examples(previous.SEED)
    knowledge = fresh[:len(CONCEPTS)]
    knowledge += [r for r in past if r["category"] == "knowledge"
                  and KNOWLEDGE_TOPIC.search(r["messages"][0]["content"])
                  and not EXCLUDED_TOPIC.search(" ".join(m["content"] for m in r["messages"]))]
    # The same pool and sample order make comparisons between budgets easier to interpret.
    math = [r for r in past if r["category"] == "math" and r["source"] in {"gsm8k", "gen_math"}]
    behavior = {cat: [r for r in past if r["category"] == cat] for cat in BEHAVIOR}
    used = set()

    def take(group, pool, count):
        result = []
        for row in pool:
            if len(result) == count:
                break
            phrases = [tokens(m["content"]) for m in row["messages"]]
            user = tuple(p for p,m in zip(phrases,row["messages"]) if m["role"] == "user")
            if user in used or any(p in protected for p in user):
                continue
            if any(p[i:i+12] in fragments for p in phrases for i in range(len(p)-11)):
                continue
            if sum(len(m["content"]) for m in row["messages"]) > 2400:
                continue
            used.add(user)
            result.append((row["id"].startswith("technical-"), {**row, "training_group": group}))
        return result

    selected = take("knowledge", knowledge, num_knowledge)
    selected += take("knowledge", fresh[len(CONCEPTS):], num_knowledge-len(selected))
    selected += take("math", math, num_math)
    for i, cat in enumerate(BEHAVIOR):
        selected += take("behavior", behavior[cat], num_behavior//len(BEHAVIOR)+(i<num_behavior%len(BEHAVIOR)))
    counts = Counter(r["training_group"] for _,r in selected)
    assert counts == Counter(knowledge=num_knowledge,math=num_math,behavior=num_behavior), counts
    rng.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("stage", choices=["train","generate"])
    args = parser.parse_args()
    root = previous.verified_parent()
    sys.path.insert(0, str(root/"src"))
    import lib_v03 as lib

    previous.OUT = Path("/kaggle/working") / f"profile-{args.profile}"
    previous.OUT.mkdir(exist_ok=True)
    holdout_file = root/"eval/holdout_v03.jsonl"
    holdout = previous.read_rows(holdout_file)
    assert len(holdout) == 229
    meta = json.loads((root/"eval/gen__v0.3.meta.json").read_text())
    assert meta["base_revision"] == previous.BASE_REV and meta["holdout_sha256"] == previous.HOLD_SHA
    assert meta["decoding"]["batch_size"] == 8 and meta["decoding"]["do_sample"] is False
    if args.stage == "train":
        assert previous.digest(root/"train/sft_adapter/adapter_model.safetensors") == PARENT_ADAPTER
        selected = mix(root,holdout,args.profile)
        previous.train(root,lib,holdout,selected=selected,learning_rate=PROFILES[args.profile][0])
    else:
        lib.evaluate(args.profile,previous.OUT/"candidate_adapter",holdout_file,previous.OUT/"eval",batch_size=8)


if __name__ == "__main__":
    main()
