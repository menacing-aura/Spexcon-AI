# Core Mini experimental inference

This runner selects between the v0.3 SFT adapter and its original 4-bit
Ministral base before generating a reply. It selects the base for recognizable
single-turn multiple-choice questions, explicit code tasks, and numeric
calculations. The adapter answers other requests, including all follow-up
turns. A free-form technical question can still go to the adapter.

## Run a question

Use the v0.3 training run's CUDA environment and its **final SFT adapter**.
The run recorded Unsloth and Unsloth Zoo 2026.11.12, Transformers 5.17.0,
PEFT 0.21.2, bitsandbytes 0.50.2, and PyTorch 2.11.0+cu130. The runner uses
the same pinned base revision, tokenizer template, neutral evaluation system
message and greedy decoding. One GPU holds the model and adapter.

From the repository root, with the run output mounted at `$RUN` (the
`core-mini-v03` directory containing `train` and `eval`):

```sh
python -m core_mini.chat --adapter "$RUN/train/sft_adapter" "Calculate 37 times 19."
```

For multi-turn use, create one `CoreMini(adapter_path)` from `core_mini.chat`
and pass an alternating list of user and assistant text messages to
`answer(messages)`. The model reserves room for the response by dropping the
oldest complete turns when the prompt would exceed 2,048 tokens.

The runner uses a shorter, direct tone for recognizable small talk and
continues that tone on conversational follow-ups. Technical requests use
the neutral prompt. For standalone arithmetic with addition, subtraction,
multiplication, or division, it calculates the exact result. Fractions
are returned in reduced form, and questions asking for an explanation
go through the model.

Pass `--neutral` on the command line or `conversation=False` to
`answer()` to reproduce the original prompt and generation behavior.

Omit the prompt for an interactive terminal chat. Add `--chat-file` to save
each completed exchange locally and resume it later with the same command.

```sh
python -m core_mini.chat --adapter "$RUN/train/sft_adapter" --chat-file ./chat.json
```

Use `/undo` to remove the last exchange or `/retry` to request a different
version of the last reply. `/style brief`, `/style balanced`, and
`/style detailed` change the replies that follow. The `--style` flag can
also set the style for a single prompt.

In `auto` thinking mode, Core Mini drafts and checks answers for recognized
technical and reasoning requests. The draft is limited to 128 tokens. The
final reply uses your selected style and is the only answer saved in the chat.
Use `/think on` to review every model-generated answer or `/think off` for
one-pass replies. The CLI also accepts `--think auto|on|off`. If there is
too little context for the review, the runner gives a one-pass reply using
the original prompt. Exact calculator answers still use their direct path.
With `--neutral`, automatic review is off. Use `--think on` to override it.

Straightforward percentages and unit conversions work without loading an
adapter. Supported units cover common lengths, weights, volumes, times,
and temperatures. Values rounded to six decimal places are marked with
`≈`.

```sh
python -m core_mini.chat 'What is 17.5% of 240?'
python -m core_mini.chat 'Convert 72 °F to °C.'
```

## Reproduce the benchmark replay

The November 29 v0.3 run generated base and adapter answers to identical
prompts. The replay routes each prompt using only its messages, then looks up
the existing grade for the selected answer. It verifies the three private
input files against their recorded hashes. No GPU or third-party Python
packages are needed to replay the grades.

With Kaggle access to the source notebook, download the three evaluation
inputs to a directory **outside** the checkout:

```sh
kaggle kernels output yakuroexe/spexcon-core-mini-v0-3-training \
  -p ../core-mini-run --page-size 200 \
  --file-pattern '/(holdout_v03|items__base|items__v0\.3)\.jsonl$'
RUN=../core-mini-run/core-mini-v03
```

```sh
python -m core_mini.replay "$RUN/eval"
python -m unittest discover -s tests
```

| Capability | v0.3 adapter | Routed | Sample size |
| --- | ---: | ---: | ---: |
| Knowledge | 15 | 20 | 30 |
| Coding | 25 | 27 | 40 |
| Math | 34 | 35 | 40 |
| Reasoning | 21 | 21 | 30 |
| Other capability items | 78 | 78 | 84 |
| **Total** | **173** | **181** | **224** |

The router selected the base on 120 of 224 capability items. Sixteen answers
changed from a fail to a pass, and eight changed from a pass to a fail.
The separate identity check scored 5/5 in both cases. These are results on a
previously measured benchmark whose category scores informed the routing
design. Accuracy on fresh questions and a full live re-generation of the
benchmark remain unmeasured. The experiment changes inference behavior and
uses the existing weights.

On December 3, 2026, a [private Kaggle GPU check](https://www.kaggle.com/code/yakuroexe/core-mini-routed-inference-check)
loaded the runner and v0.3 adapter. The base answered 23 + 18 with 41.
Before and after that calculation, the adapter named Conake Studios as its
developer and produced the same reply on both calls.

Authorized users can obtain the adapter and evaluation inputs from the
[private v0.3 training run](https://www.kaggle.com/code/yakuroexe/spexcon-core-mini-v0-3-training).
The [released adapter](https://huggingface.co/YONKWd/Spexcon-Core-Mini/tree/0f8a96dd82e3cdf368ecf089500a9d4b0603d43f) is v0.2.

## December 3 technical training experiment

A private Kaggle run continued the v0.3 SFT adapter for one epoch with
240 new technical examples and 88 replay examples. It used the parent's
rank-32 rsLoRA configuration, a learning rate of 0.000015, and seed 3407.
Training completed 41 updates on 9,433 supervised tokens. Training loss was
0.553. The saved candidate's SHA-256 is
`308da5167de227b15422c281eadb34c0dfd8e646a932a4474853380904c76736`.

| Frozen comparison | v0.3 | Technical candidate |
| --- | ---: | ---: |
| Knowledge | 15/30 | 17/30 |
| Math | 34/40 | 26/40 |
| Casual conversation | 10/12 | 11/12 |
| Non-coding capability total | 148/184 | 143/184 |
| Identity (scored separately) | 5/5 | 5/5 |
| Same 184 items with inference routing (replay) | 154/184 | 154/184 |

The candidate generated fresh answers to 189 frozen prompts. The comparison
uses the parent's stored grades under the same prompt and decoding settings.
Coding performance was unmeasured. The math regression outweighed gains in
knowledge and conversation, so the candidate is retained for research.

[Training source](https://github.com/menacing-aura/Spexcon-AI/tree/main/training/core_mini)
and [private run and checkpoint](https://www.kaggle.com/code/yakuroexe/spexcon-core-mini-technical-continuation)

## December 4 v0.4 training sweep

Three independent continuations from v0.3 completed 15, 25, and 40 optimizer
updates. A used a knowledge-heavy mix, B added conversational replay, and C
used the largest replay mix with a lower learning rate. Each candidate
generated fresh answers to the same 229 frozen prompts. The scoring process
reproduced the parent's stored grades on all 229, including coding in an
isolated Linux sandbox.

| Score | v0.3 | A | B | C |
| --- | ---: | ---: | ---: | ---: |
| Coding | 25/40 | 23/40 | 23/40 | 24/40 |
| Math | 34/40 | 31/40 | 28/40 | 31/40 |
| Reasoning | 21/30 | 21/30 | 19/30 | 22/30 |
| Knowledge | 15/30 | 15/30 | 14/30 | 14/30 |
| Hallucination checks | 15/15 | 15/15 | 15/15 | 15/15 |
| Uncertainty | 17/20 | 17/20 | 17/20 | 17/20 |
| Context | 12/12 | 12/12 | 12/12 | 12/12 |
| Instruction following | 14/15 | 13/15 | 13/15 | 13/15 |
| Casual conversation | 10/12 | 11/12 | 11/12 | 11/12 |
| Verbosity | 10/10 | 10/10 | 10/10 | 10/10 |
| **Overall** | **173/224** | **168/224** | **162/224** | **169/224** |
| Identity (separate) | 5/5 | 5/5 | 5/5 | 5/5 |

The goal was at least 20/30 knowledge and 178/224 overall, with every other
category at or above v0.3. All three fell short, so v0.3 remains the reference
checkpoint and the candidates are retained for research. This sweep compares
complete training recipes. It cannot isolate the effects of learning rate,
training duration, and example mix.

[Training recipes and scorer](https://github.com/menacing-aura/Spexcon-AI/tree/main/training/core_mini) ·
[Private Kaggle sweep](https://www.kaggle.com/code/yakuroexe/spexcon-core-mini-v0-4-training-sweep)

## December 4 worked-example continuation

The follow-up trained one trajectory from v0.3 at a 0.000002 learning rate
using 58 worked technical explanations and 38 replay examples. It reached
the 12-update cap after the update-4 and update-8 checkpoints missed
the early gates. Final training loss was 1.164.

| Frozen benchmark | v0.3 | Update 4 | Update 8 | Update 12 |
| --- | ---: | ---: | ---: | ---: |
| Knowledge | 15/30 | 15/30 | 15/30 | 15/30 |
| Math | 34/40 | 32/40 | 33/40 | 30/40 |
| Coding | 25/40 | 25/40 | 24/40 | 24/40 |
| Reasoning | 21/30 | 21/30 | 22/30 | 22/30 |
| Other capability items | 78/84 | 79/84 | 79/84 | 79/84 |
| **Overall** | **173/224** | **172/224** | **173/224** | **170/224** |

All three reached 11/12 on casual conversation, up from 10/12. Every other
behavior score, including the separate 5/5 identity check, matched v0.3.
The target was 18/30 knowledge and 176/224 overall with every other category
at or above v0.3. None qualified. Update 8 recovered one math answer
relative to update 4, then update 12 lost three. These observations apply
to this one training trajectory. v0.3 remains the reference.

[Reproduction instructions](https://github.com/menacing-aura/Spexcon-AI/tree/main/training/core_mini#worked-example-continuation) ·
[Private Kaggle run](https://www.kaggle.com/code/yakuroexe/spexcon-core-mini-worked-continuation)
