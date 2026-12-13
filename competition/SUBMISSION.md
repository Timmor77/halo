# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-3B-Instruct-2512-BF16
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: modal (Best use of Modal)
- Team lead: @Timmor77
- Branch of the public fork that holds the final code: oulipo

## What changed and why

Small models cannot follow formal writing rules: ask Ministral 3 3B for a text about the moon that never uses the letter s, and it uses the s a median of 16 times. **Oulipo-bot** fixes that with Halo. The trained model writes short French and English texts under four exact Oulipo rules, alone or combined: lipogram, acrostic, tautogram and word count. Its strict pass rate on fresh tasks goes from 4.83% to 23.42%, nearly five times the base. Everything lives in a new `oulipo/` package; `halo/` is unchanged.

Every point is verifiable: plain code checks each rule, plus guards on script, language, known words and repetition, so the reward is exact, cheap and needs no API. The pipeline feeds itself. The base model writes its own SFT data under constrained decoding: token masks for lipograms and tautograms, forced line initials for acrostics. The checker keeps only the texts that pass.

Halo then trains four stages on one H100:

- **SFT:** a LoRA on 7,067 conversations.
- **Offline GRPO, round 1:** 1,200 groups of 8 rollouts with a dense reward.
- **Offline GRPO, round 2:** 1,200 more groups from the round-1 model. 60% of the requests are reworded, with or without the system prompt (`oulipo/phrasing.py`), and the weak constraint sets weigh more.
- **Offline GRPO, round 3:** 1,200 groups of 16 answers from the round-2 model. A group with no passing answer gets passing samples from constrained decoding. An open judge (Qwen3-32B) rates writing quality, and its rating scales every reward. Word-count groups that just miss are relabeled in hindsight to the length the model wrote.

Round 3 was trained twice, with and without the relabeling, under a test fixed before any result. The choice between the two was made on eval seeds 3 to 7. The chosen run was then confirmed against round 2 on seeds 8 to 12, never used before: +2.7 points, sign test over tasks p = 0.002. The gain comes mostly from lipograms and from fewer looping texts.

Eval topics come from their own list, and eval acrostic words are trained on in neither language. The eval also has three-constraint sets never trained on. The gains hold on wordings never trained on: from 4.42% to 19.25% on reworded requests and from 4.58% to 18.5% with no system prompt.

An everyday-use trial (`oulipo/applied.py`) asks 400 requests the way a user would, with no system prompt: exact lengths, name acrostics, classroom lipograms, tongue twisters and banned words. The final model passes 30.5% of them against 22.2% for the base. Tongue twisters go from 1.7% to 40.0%.

## Result

Strict pass rate (every constraint and every guard hold), in % of tasks:

| | Base | Trained |
|---|---|---|
| All tasks (headline) | 4.83 | 23.42 |
| 1 constraint | 11.66 | 43.75 |
| 2 constraints | 0.42 | 14.58 |
| 3 constraints (never trained on) | 0.0 | 0.42 |
| French | 4.17 | 22.5 |
| English | 5.5 | 24.33 |

Conditions:

- 400 eval tasks per seed, seeds 0, 1 and 2, one sample per task.
- Temperature 0.7, top-p 0.95, at most 400 new tokens, batch 32.
- Standard deviation over the seeds: 0.51 for the base, 0.24 for the trained model.
- `python -m oulipo.eval`, transformers backend, on one H100 in the public Halo image (`halo:hopper-1.3.0`).
- A rerun of the same command from the public Hub checkpoint gave 22.17 ± 0.51 (seeds 21.5, 22.25 and 22.75): GPU sampling is not bit-identical between runs.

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
4. Merge the round-2 checkpoint, then `halo launch grpo/offline oulipo/configs/grpo-offline-v3h-ministral3-3b-lora.yaml -n 1`.

`bash oulipo/reproduce.sh` runs the four stages and the merges between them from the published data, then scores the result. `oulipo/modal_train.py` runs every stage on Modal (`::main`), and the eval too (`::score`). The data code is in `oulipo/`: `tasks.py`, `phrasing.py`, `sample_vllm.py`, `judge.py`, `build_sft.py` and `build_grpo.py`. `robustness.py` and `overlap.py` hold the robustness eval and the train/eval audit.

## What it builds on

Besides the base model and the libraries the writeup lists, the `builds_on` field of the manifest names three works. The open judge model of round 3 (`Qwen/Qwen3-32B-AWQ`) scales its reward. The word-count relabeling follows Hindsight Experience Replay (Andrychowicz et al., 2017) and Hindsight Instruction Relabeling (Zhang et al., 2023).

## Limits

- **Hardest cases:** exact word counts and three-constraint sets.
- **Lexicon guard:** a text passes when 90 percent of its words are known, so a few passing texts contain invented words.
- **One judge:** round 3's reward and our writing-quality audit share one judge model.
- **General skills hold up against the base:**
  - IFEval prompt-strict from 51.9 to 55.5;
  - GSM8K flexible from 76.5 to 78.0;
  - MMLU from 64.1 to 62.3;
  - tool calls 100 in both.
- **One run:** one base model, one training seed per stage.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Timmor77, 2026-12-01
