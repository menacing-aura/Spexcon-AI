"""Train one parent adapter for at most 12 updates with intermediate benchmarks."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import continue_adapter as previous
from sweep import EXCLUDED_TOPIC, PARENT_ADAPTER, tokens
from worked_examples import worked_pairs

CHECKPOINTS = (4, 8, 12)
LEARNING_RATE = 2e-6
MIN_KNOWLEDGE = 18
MIN_OVERALL = 176
OUT = Path("/kaggle/working/core-mini-worked")
QUOTA = {"math": 16, "reasoning": 8, "instruction": 7, "casual": 7}


def prepare(root, benchmark):
    protected = {tokens(turn["content"]) for row in benchmark for turn in row["messages"] if turn["role"] == "user"}
    fragments = {p[i:i+12] for p in protected for i in range(len(p)-11)}
    seen = set()

    def unique(row):
        messages = row["messages"]
        phrases = [tokens(m["content"]) for m in messages]
        users = tuple(p for p,m in zip(phrases,messages) if m["role"] == "user")
        if not users or users in seen or any(p in protected for p in users):
            return False
        if any(p[i:i+12] in fragments for p in phrases for i in range(len(p)-11)):
            return False
        seen.add(users)
        return True

    data = []
    for i,(prompt,reply) in enumerate(worked_pairs()):
        row = {
            "id": f"worked-{i:03d}", "category": "technical", "training_group": "worked_technical",
            "messages": [{"role":"user","content":prompt},{"role":"assistant","content":reply}],
        }
        assert unique(row), row["id"]
        data.append((True,row))
    assert len(data) == 58

    rng = random.Random(previous.SEED)
    replay = previous.read_rows(root/"data/sft.jsonl")
    rng.shuffle(replay)
    remaining = dict(QUOTA)
    for row in replay:
        category = row["category"]
        text = " ".join(turn["content"] for turn in row["messages"])
        if remaining.get(category,0) and len(text) <= 1600 and not EXCLUDED_TOPIC.search(text) and unique(row):
            remaining[category] -= 1
            data.append((False,{**row,"training_group":f"replay_{category}"}))
    assert not any(remaining.values()) and len(data) == 96, remaining
    rng.shuffle(data)
    return data


def checkpoint_dir(step):
    return OUT/f"step-{step}"


def train(root, lib, benchmark):
    parent = root/"train/sft_adapter/adapter_model.safetensors"
    assert previous.digest(parent) == PARENT_ADAPTER
    selected = prepare(root,benchmark)
    print("WORKED MIX",dict(Counter(r["training_group"] for _,r in selected)),flush=True)

    def at_checkpoint(step, model, tokenizer, report):
        if step not in CHECKPOINTS:
            return False
        dest = checkpoint_dir(step)
        dest.mkdir(exist_ok=False)
        lib.save_adapter(model,tokenizer,dest/"candidate_adapter",{**report,"steps":step})
        checksum = previous.digest(dest/"candidate_adapter/adapter_model.safetensors")
        assert checksum != PARENT_ADAPTER
        (dest/"checkpoint.json").write_text(json.dumps({"step":step,"adapter_sha256":checksum},indent=2))
        env = {**os.environ,"CUDA_VISIBLE_DEVICES":os.environ["SPX_EVAL_GPU"],
               "UNSLOTH_COMPILE_LOCATION":"/tmp/core-mini-worked-eval"}
        subprocess.run([sys.executable,"-u",__file__,"evaluate",str(step)],env=env,check=True)
        gate = json.loads((dest/"screen.json").read_text())
        # A failure outside coding proves ineligibility. Stop on a potential pass
        # so coding can be scored in an isolated environment before any further updates.
        return step < CHECKPOINTS[-1] and gate["eligible_pending_coding"]

    previous.OUT = OUT
    previous.train(root,lib,benchmark,selected=selected,learning_rate=LEARNING_RATE,checkpoint_callback=at_checkpoint)


def evaluate(root, lib, benchmark, step):
    import score_v03

    work = checkpoint_dir(step)
    parent_grades = root/"eval/items__v0.3.jsonl"
    assert previous.digest(parent_grades) == "22babf288c890d74b3e29d772254d5bf65fb94e76831e97060b82396201dfdf3"
    lib.evaluate(str(step), work/"candidate_adapter",root/"eval/holdout_v03.jsonl",work/"eval",batch_size=8)
    gens = previous.read_rows(work/f"eval/gen__{step}.jsonl")
    assert len(gens) == len(benchmark) and {r["id"] for r in gens} == {r["id"] for r in benchmark}
    safe = [r for r in benchmark if r["category"] != "coding"]
    assert all(r["scoring"]["type"] != "coding" for r in safe)
    scores, _ = score_v03.score_model(safe, gens)
    parent = Counter(r["category"] for r in previous.read_rows(parent_grades) if r["pass"])
    parent["knowledge"] = MIN_KNOWLEDGE
    misses = [category for category, row in scores["by_category"].items() if row["pass"] < parent[category]]
    if scores["total"]["capability_pass"] + 40 < MIN_OVERALL:
        misses.append("overall_upper_bound")
    screen = {"step":step,"eligible_pending_coding":not misses,"failed_non_coding_gates":misses,
              "scores":scores}
    (work/"screen.json").write_text(json.dumps(screen,indent=2))
    print("CHECKPOINT",step,"knowledge",scores["by_category"]["knowledge"]["pass"],
          "math",scores["by_category"]["math"]["pass"],"screen failures",misses,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("train","evaluate"))
    parser.add_argument("step",type=int,choices=CHECKPOINTS,nargs="?")
    args = parser.parse_args()
    root = previous.verified_parent()
    sys.path.insert(0,str(root/"src"))
    import lib_v03

    OUT.mkdir(exist_ok=True)
    benchmark = previous.read_rows(root/"eval/holdout_v03.jsonl")
    assert len(benchmark) == 229
    if args.stage == "train":
        train(root,lib_v03,benchmark)
    else:
        evaluate(root,lib_v03,benchmark,args.step)
