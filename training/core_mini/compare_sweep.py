"""Score the v0.3 parent and generated sweep answers with isolated coding tests."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import shutil
import subprocess
import tempfile

from continue_adapter import HOLD_SHA, SCORE_HASH, digest, read_rows

MINIMUM = {"knowledge": 20, "math": 34, "coding": 25, "reasoning": 21}
PARENT_GRADES_SHA = "22babf288c890d74b3e29d772254d5bf65fb94e76831e97060b82396201dfdf3"


def digest_messages(messages):
    data = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def isolated_tests(code, tests, timeout=15):
    command = [
        "bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
        "--setenv", "PYTHONHASHSEED", "0", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp",
    ]
    prelude = "import math, re, heapq, collections, itertools, functools, string, sys\nfrom typing import *\n"

    def limits():
        resource.setrlimit(resource.RLIMIT_AS,(384*1024**2,384*1024**2))
        resource.setrlimit(resource.RLIMIT_FSIZE,(65536,65536))
        resource.setrlimit(resource.RLIMIT_CPU,(5,5))

    with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile() as errors:
        program = Path(directory) / "case.py"
        program.write_text(prelude + code + "\n\n" + tests)
        try:
            result = subprocess.run(
                [*command,"--ro-bind",str(program),"/case.py","/usr/bin/python3","-s","-B","/case.py"],
                stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=errors,timeout=timeout,
                preexec_fn=limits,
            )
        except subprocess.TimeoutExpired:
            return False,"timeout"
        errors.seek(max(0,errors.tell()-400))
        return result.returncode == 0,errors.read().decode(errors="replace")


def compare(root, generations, output, *, knowledge=20, overall=178):
    if not shutil.which("bwrap") or not Path("/usr/bin/python3").is_file():
        raise RuntimeError("Install bubblewrap and use Linux to grade generated Python.")
    ok, error = isolated_tests(
        "import os, socket\nassert not os.path.exists('/home')\nassert not os.path.exists('/proc/self/environ')",
        "assert list(socket.if_nameindex()) == [(1, 'lo')]",
    )
    if not ok:
        raise RuntimeError(f"Code isolation check failed: {error}")

    scorer_path = root/"src/score_v03.py"
    assert hashlib.sha256(scorer_path.read_text().rstrip().encode()).hexdigest() == SCORE_HASH
    assert digest(root/"eval/holdout_v03.jsonl") == HOLD_SHA
    assert digest(root/"eval/items__v0.3.jsonl") == PARENT_GRADES_SHA
    spec = importlib.util.spec_from_file_location("score_v03",scorer_path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    scorer.run_tests = isolated_tests
    meta = json.loads((root/"eval/gen__v0.3.meta.json").read_text())
    holdout = read_rows(root/"eval/holdout_v03.jsonl")
    expected = {
        r["id"]:(digest_messages([{"role":"system","content":meta["system_prompt"]},*r["messages"]]),r["max_new_tokens"])
        for r in holdout
    }

    def score(path):
        rows = read_rows(path)
        assert len(rows) == len(expected) and {r["id"]:(r["prompt_sha256"],r["max_new_tokens"]) for r in rows} == expected
        return scorer.score_model(holdout,rows)

    baseline, grades = score(root/"eval/gen__v0.3.jsonl")
    prior = {r["id"]:r["pass"] for r in read_rows(root/"eval/items__v0.3.jsonl")}
    assert prior == {r["id"]:r["pass"] for r in grades}, "Parent scores did not reproduce."
    minimum = {**MINIMUM,"knowledge":knowledge}
    limits = {k:max(v["pass"],minimum.get(k,0)) for k,v in baseline["by_category"].items()}
    report = {"required":{"categories":limits,"capability":overall},"parent":baseline,"candidates":{}}
    for label,path in generations.items():
        model, items = score(path)
        failures = [k for k,v in limits.items() if model["by_category"][k]["pass"] < v]
        if model["total"]["capability_pass"] < overall:
            failures.append("capability")
        report["candidates"][label] = {
            **model, "passed_gate":not failures, "failed_metrics":failures,
            "gained":sum(r["pass"] and not prior[r["id"]] for r in items),
            "lost":sum(prior[r["id"]] and not r["pass"] for r in items),
        }
    output.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("candidates",nargs="*",help="LABEL=PATH for each complete generation file")
    parser.add_argument("--knowledge",type=int,default=20)
    parser.add_argument("--overall",type=int,default=178)
    args = parser.parse_intermixed_args()
    generations = {k:Path(v) for k,v in (value.split("=",1) for value in args.candidates)}
    compare(args.parent,generations,args.output,knowledge=args.knowledge,overall=args.overall)
