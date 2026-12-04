"""Private Kaggle continuation. Attach the measured Core Mini v0.3 kernel output."""

import argparse
from collections import Counter
import hashlib
from itertools import chain
import json
import math
from pathlib import Path
import random
import re
import sys

from technical_examples import examples

SEED = 3407
BASE_REV = "3ceb2ca98a6774fed19b19fc98d46d7f0d7dd49a"
HOLD_SHA = "9c80c47f6f1aa4f2eb20629d0a501a81654f2058aabec437885746feb152d0cf"
REPLAY_SHA = "f5086a213cc5fff5def5c9638450e7fd5cb7fe3b3c09e44982e94852b771a23b"
LIB_HASH = "5cc3f8430b476f719fc47acbd72c394a3904bb22f18b0219a6ec52a602a633a3"
SCORE_HASH = "898ff8c12e80bba623339d05f867cd6790d460eb5cef67fa739c96af8cbafb5f"
OUT = Path("/kaggle/working/core-mini-technical")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def write_report(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2))


def verified_parent():
    matches = [p for p in Path("/kaggle/input").rglob("holdout_v03.jsonl")
               if p.parent.name == "eval" and digest(p) == HOLD_SHA]
    if len(matches) != 1:
        raise ValueError("Attach exactly one copy of the measured v0.3 run.")
    root = matches[0].parent.parent
    for filename, expected in [("lib_v03.py", LIB_HASH), ("score_v03.py", SCORE_HASH)]:
        content = (root / "src" / filename).read_text().rstrip().encode()
        assert hashlib.sha256(content).hexdigest() == expected, filename
    assert digest(root / "data/sft.jsonl") == REPLAY_SHA
    cfg = json.loads((root / "train/sft_adapter/adapter_config.json").read_text())
    assert cfg["revision"] == BASE_REV and cfg["r"] == 32 and cfg["use_rslora"]
    return root


def training_set(root, holdout):
    def tokens(text):
        return tuple(re.findall(r"\w+", text.casefold()))

    protected = {tokens(turn["content"]) for row in holdout for turn in row["messages"] if turn["role"] == "user"}
    fragments = {p[i:i+12] for p in protected for i in range(len(p)-11)}
    pool = read_rows(root / "data/sft.jsonl")
    random.Random(SEED).shuffle(pool)
    quota = {"math": 32, "casual": 12, "verbosity": 16, "identity": 8, "context": 8, "uncertainty": 12}
    seen, rows = set(), []
    for new, row in chain(((True, r) for r in examples(SEED)), ((False, r) for r in pool)):
        if not new and quota.get(row["category"], 0) == 0:
            continue
        phrases = [tokens(m["content"]) for m in row["messages"]]
        users = tuple(p for p,m in zip(phrases,row["messages"]) if m["role"] == "user")
        if users in seen or any(p in protected for p in users):
            continue
        if any(p[i:i+12] in fragments for p in phrases for i in range(len(p)-11)):
            continue
        seen.add(users)
        rows.append((new,row))
        if not new:
            quota[row["category"]] -= 1
    return rows


def train(root, lib, holdout, *, selected=None, learning_rate=1.5e-5, checkpoint_callback=None):
    from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments

    adapter = root / "train/sft_adapter"
    base, tok = lib.fresh_base()
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=True)
    FastLanguageModel.for_training(model)
    model.train()
    model.config.use_cache = False
    model.enable_input_require_grads()
    trainable = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n,_ in trainable)
    probe = next(p for n,p in trainable if "lora_B" in n)
    initial = probe.detach().float().cpu().clone()
    encoded, counts = [], Counter()
    for new,row in selected if selected is not None else training_set(root, holdout):
        messages = [{"role":"system","content":lib.assign_system(row)}, *row["messages"]]
        try:
            item = lib.mask_assistant(messages, tok, row["id"])
        except ValueError:
            if new:
                raise
            continue
        if len(item["input_ids"]) <= lib.MAX_LENGTH:
            encoded.append(item)
            label = row.get("training_group", "new_technical" if new else "replay_"+row["category"])
            counts[label] += 1
    if selected is None:
        assert counts["new_technical"] >= 180 and len(encoded)-counts["new_technical"] >= 35, counts
    else:
        assert len(encoded) >= math.ceil(0.95 * len(selected)), (len(encoded), len(selected))
    if checkpoint_callback is not None:
        assert len(encoded) == len(selected), "Checkpoint experiment requires all selected examples."
    args = TrainingArguments(
        output_dir=str(OUT/"trainer"), num_train_epochs=1, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=learning_rate, fp16=True, bf16=False,
        optim="adamw_8bit", lr_scheduler_type="cosine", warmup_steps=2, weight_decay=0.01,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant":False},
        seed=SEED, data_seed=SEED, save_strategy="no", logging_steps=5,
        report_to="none", remove_unused_columns=False, dataloader_num_workers=0,
    )
    report = {"parent_adapter_sha256":digest(adapter/"adapter_model.safetensors"),
              "base_revision":BASE_REV, "seed":SEED, "learning_rate":args.learning_rate,
              "examples":dict(counts), "rows":len(encoded), "supervised_tokens":
              sum(sum(y!=-100 for y in row["labels"]) for row in encoded)}
    print("Training started", report, flush=True)
    stopped_at = None

    class CheckpointCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            nonlocal stopped_at
            if checkpoint_callback(state.global_step, model, tok, report):
                stopped_at = state.global_step
                control.should_training_stop = True
            return control

    trainer = Trainer(model=model, args=args, train_dataset=Dataset.from_list(encoded),
                      data_collator=DataCollatorForSeq2Seq(tok,pad_to_multiple_of=8,label_pad_token_id=-100),
                      callbacks=[CheckpointCallback()] if checkpoint_callback is not None else [])
    result = trainer.train()
    change = (probe.detach().float().cpu()-initial).abs().max().item()
    assert result.global_step == (stopped_at or math.ceil(len(encoded)/8)) and math.isfinite(result.training_loss)
    assert math.isfinite(change) and change > 0, "Adapter probe did not update"
    report.update(steps=result.global_step, training_loss=result.training_loss, max_probe_change=change)
    candidate = OUT/"candidate_adapter"
    if checkpoint_callback is None:
        assert not candidate.exists()
        lib.save_adapter(model,tok,candidate,report)
    else:
        candidate = OUT/f"step-{result.global_step}"/"candidate_adapter"
    report["adapter_sha256"] = digest(candidate/"adapter_model.safetensors")
    write_report("training_report.json",report)
    print("Adapter saved", report, flush=True)


def evaluate(root, lib, holdout):
    import score_v03

    cases = [r for r in holdout if r["category"] != "coding"]
    assert len(cases) == 189 and all(r["scoring"]["type"] != "coding" for r in cases)
    eval_dir = OUT/"eval"
    case_file = OUT/"evaluation_cases.jsonl"
    lib.write_jsonl(case_file,cases)
    lib.evaluate("candidate",OUT/"candidate_adapter",case_file,eval_dir,batch_size=8)
    gens = read_rows(eval_dir/"gen__candidate.jsonl")
    expected = {r["id"]:(lib.digest([{"role":"system","content":lib.NEUTRAL_SYSTEM},*r["messages"]]), r["max_new_tokens"]) for r in cases}
    assert len(gens)==len(expected) and {g["id"]:(g["prompt_sha256"],g["max_new_tokens"]) for g in gens} == expected
    candidate, items = score_v03.score_model(cases,gens)
    parent_scores = {r["id"]:r["pass"] for r in read_rows(root/"eval/items__v0.3.jsonl")}
    summary = {cat:{"n":s["n"],"candidate":s["pass"],
                    "parent":sum(parent_scores[r["id"]] for r in cases if r["category"]==cat)}
               for cat,s in candidate["by_category"].items()}
    report = {"by_category":summary, "capability":candidate["total"],
              "parent_capability":sum(parent_scores[r["id"]] for r in cases if r["category"]!="identity"),
              "gained":sum(r["pass"] and not parent_scores[r["id"]] for r in items),
              "lost":sum(parent_scores[r["id"]] and not r["pass"] for r in items)}
    write_report("evaluation_report.json",report)
    print("Evaluation complete",json.dumps(report),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["train","evaluate"])
    stage = parser.parse_args().stage
    root = verified_parent()
    sys.path.insert(0,str(root/"src"))
    import lib_v03
    OUT.mkdir(exist_ok=True)
    holdout = read_rows(root/"eval/holdout_v03.jsonl")
    (train if stage=="train" else evaluate)(root,lib_v03,holdout)
