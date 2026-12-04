# Core Mini v0.4 training sweep

Each variant starts from the same v0.3 adapter and checks its SHA-256 before
training. The training program also verifies the parent replay pool, frozen
benchmark, prompt formatter, and scorer. The mix excludes exact evaluation
questions and shared 12-word sequences. It combines new technical examples
with historical training examples.

| Variant | Knowledge | Math | Behavior | Updates | Learning rate |
|---|---:|---:|---:|---:|---:|
| A | 84 | 36 | 0 | 15 | 0.000005 |
| B | 100 | 50 | 50 | 25 | 0.000005 |
| C | 160 | 80 | 80 | 40 | 0.000002 |

The [private Kaggle sweep](https://www.kaggle.com/code/yakuroexe/spexcon-core-mini-v0-4-training-sweep)
attaches the [v0.3 training output](https://www.kaggle.com/code/yakuroexe/spexcon-core-mini-v0-3-training)
and uses its pinned CUDA environment. Upload the three training sources into
the notebook's working directory and run `sweep.py <profile> train` followed
by `sweep.py <profile> generate` for each profile. The notebook outputs the
adapter, training report, and benchmark answers for each variant.

To score a run on Linux, install bubblewrap and make the v0.3 parent output
and the sweep's private output available locally. The scorer isolates
generated Python in a separate process with its own network namespace and
no access to the workspace. It verifies the parent grades before scoring
the candidates.

```sh
python training/core_mini/compare_sweep.py /path/to/core-mini-v03 comparison.json \
  a=/path/to/profile-a/eval/gen__a.jsonl \
  b=/path/to/profile-b/eval/gen__b.jsonl \
  c=/path/to/profile-c/eval/gen__c.jsonl
```

The target is 20/30 knowledge and 178/224 overall while matching or exceeding
the parent in every other category, including identity.

## Worked-example continuation

The [private follow-up run](https://www.kaggle.com/code/yakuroexe/spexcon-core-mini-worked-continuation)
trains one trajectory from the same verified v0.3 weights at a 0.000002
learning rate. Its 96 examples include 58 worked technical explanations,
16 math, 8 reasoning, 7 conversational, and 7 instruction-following examples.
The four replay groups come from v0.3 training data. The selection checks
normalized prompts and shared 12-word sequences against the frozen benchmark.

Run `worked_continuation.py train` from the attached private notebook. Set
`CUDA_VISIBLE_DEVICES` for the training device and `SPX_EVAL_GPU` to the
second physical GPU for inference. The trainer saves and evaluates at
updates 4, 8, and 12. An early checkpoint that clears the non-coding screen
pauses further training for isolated coding verification.

Apply the new thresholds when grading the saved generations.

```sh
python training/core_mini/compare_sweep.py --knowledge 18 --overall 176 \
  /path/to/core-mini-v03 comparison.json \
  4=/path/to/step-4/eval/gen__4.jsonl \
  8=/path/to/step-8/eval/gen__8.jsonl \
  12=/path/to/step-12/eval/gen__12.jsonl
```

Use the generation files for the checkpoints reached by the run. The
comparison also requires each category to meet its v0.3 floor.
