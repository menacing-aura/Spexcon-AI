"""Replay the router on the v0.3 Kaggle run's frozen per-response grades."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from .router import route

FILES = {
    "holdout_v03.jsonl": "9c80c47f6f1aa4f2eb20629d0a501a81654f2058aabec437885746feb152d0cf",
    "items__base.jsonl": "8efbfd22424702223f7f78bec6c374d863acc190e39db0757eb8dad5735f0b03",
    "items__v0.3.jsonl": "22babf288c890d74b3e29d772254d5bf65fb94e76831e97060b82396201dfdf3",
}


def load(directory, filename):
    data = (directory / filename).read_bytes()
    if hashlib.sha256(data).hexdigest() != FILES[filename]:
        raise ValueError(f"Unexpected {filename}. Use the evaluated v0.3 run.")
    return {row["id"]: row for row in map(json.loads, data.splitlines())}


def replay(directory):
    prompts = load(directory, "holdout_v03.jsonl")
    adapter = load(directory, "items__v0.3.jsonl")
    base = load(directory, "items__base.jsonl")
    scores = defaultdict(lambda: dict(n=0, v03=0, routed=0, base_calls=0, gained=0, lost=0))
    for key, row in prompts.items():
        use_base = route(row["messages"]) == "base"
        before = adapter[key]["pass"]
        after = (base if use_base else adapter)[key]["pass"]
        groups = [row["category"]]
        if row["category"] != "identity":
            groups.append("capability_total")
        for group in groups:
            tally = scores[group]
            tally["n"] += 1
            tally["base_calls"] += use_base
            tally["v03"] += before
            tally["routed"] += after
            tally["gained"] += after and not before
            tally["lost"] += before and not after
    return dict(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_directory", type=Path)
    print(json.dumps(replay(parser.parse_args().eval_directory), indent=2))
