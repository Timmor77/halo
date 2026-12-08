# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-3B-Instruct-2512-BF16
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: none
- Team lead: @Timmor77
- Branch of the public fork that holds the final code: oulipo

## What changed and why

**Oulipo-bot** teaches Ministral 3 3B to write short French and English texts under exact constraints: lipogram, acrostic, tautogram and word count, alone or combined. Everything lives in a new `oulipo/` package; `halo/` is unchanged.

Code checks every constraint, plus guards on script, language, known words and repetition, so no judge model is needed. The base model writes its own SFT data under constrained decoding: token masks for lipograms and tautograms, forced line initials for acrostics. The checker keeps only the texts that pass.

Halo then trains three stages on one H100:

- **SFT:** a LoRA on 7,067 conversations.
- **Offline GRPO, round 1:** 1,200 groups of 8 rollouts with a dense reward.
- **Offline GRPO, round 2:** 1,200 more groups from the round-1 model. 60% of the requests are reworded, with or without the system prompt (`oulipo/phrasing.py`), and the weak constraint sets weigh more.

Eval topics come from their own list, and eval acrostic words are trained on in neither language. The eval also has three-constraint sets never trained on. A second set of wordings, never trained on, measures robustness.

## Result

Strict pass rate (every constraint and every guard hold), in % of tasks:

| | Base | Trained |
|---|---|---|
| All tasks (headline) | 4.83 | 19.75 |
| 1 constraint | 11.66 | 38.33 |
| 2 constraints | 0.42 | 10.83 |
| 3 constraints (never trained on) | 0.0 | 0.42 |
| French | 4.17 | 18.67 |
| English | 5.5 | 20.83 |

Conditions:

- 400 eval tasks per seed, seeds 0, 1 and 2, one sample per task.
- Temperature 0.7, top-p 0.95, at most 400 new tokens, batch 32.
- Standard deviation over the seeds: 0.51 for the base, 0.89 for the trained model.
- `python -m oulipo.eval`, transformers backend, on one H100 in the public Halo image (`halo:hopper-1.3.0`).

## How to reproduce

```bash
python -m oulipo.eval --model Timmor/oulipo-bot-ministral-3-3b --n 400 --out /tmp/oulipo-eval/final
python -m oulipo.eval --model mistralai/Ministral-3-3B-Instruct-2512-BF16 --n 400 --out /tmp/oulipo-eval/base
```

Each command runs the three seeds on one H100 in 4 minutes at most.

- Model: https://huggingface.co/Timmor/oulipo-bot-ministral-3-3b
- Data: https://huggingface.co/datasets/Timmor/oulipo-bot-data
- Writeup: https://huggingface.co/spaces/Timmor/oulipo-bot

Training:

1. `halo launch sft oulipo/configs/sft-ministral3-3b-lora.yaml -n 1`
2. Merge the SFT adapter, then `halo launch grpo/offline oulipo/configs/grpo-offline-ministral3-3b-lora.yaml -n 1`
3. Merge the round-1 adapter, then `halo launch grpo/offline oulipo/configs/grpo-offline-v2-ministral3-3b-lora.yaml -n 1`. The run stopped at step 103 of 147 after a cancellation we did not send; the model uses checkpoint-100.

`oulipo/modal_train.py` runs both stages on Modal (`::main`), and the eval too (`::score`). The data code is in `oulipo/`: `tasks.py`, `phrasing.py`, `sample_vllm.py`, `build_sft.py` and `build_grpo.py`. `robustness.py` and `overlap.py` hold the robustness eval and the train/eval audit.

## What it builds on

Nothing beyond the base model and the libraries the writeup lists.

## Limits

- **Pass rate:** One eval task in five passes. Exact word counts and three-constraint sets mostly fail.
- **Text quality:** Some passing texts are stilted or contain invented words that the 90 percent lexicon guard lets through.
- **Tautograms:** they pass less often after each GRPO round, because more texts loop and fail the repetition guard.
- **Echoed example:** the models copy the example word of the standard word-count rule (« peut-être ») into many French texts.
- **General check against the base:**
  - MMLU from 64.1 to 62.6;
  - IFEval prompt-strict from 51.9 to 54.9;
  - GSM8K flexible from 76.5 to 79.5;
  - tool calls 100 in both, a saturated test.
- **One run:** One base model, one training seed per stage.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Timmor77, 2026-12-01
