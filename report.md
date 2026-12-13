---
title: Homework 4 -- Grade-5 Ukrainian Math with Gemma-3-4B and MamayLM
author: Olha Kaplysh
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Summary

The final model is **MamayLM-Gemma-3-4B-IT + LoRA**, trained on Python solutions distilled from Qwen3-4B-Instruct-2507 and verified against the reference answers. The model writes a short plan and Python code; we execute the code and normalize the result. On the validation split it scores **100%** (98.7% before a final format fix), versus **91.5%** for the best prompting setup (Gemma-3-4B + tool use).

- Adapter and model card: [KaplyshOlha/MamayLM-Gemma-3-4B-uk-math5-lora](https://huggingface.co/KaplyshOlha/MamayLM-Gemma-3-4B-uk-math5-lora)
- Selected Kaggle submissions: `submission_sft_train_synth_k1.csv` (notebook `02_distill_sft` Version 4, final run; public **0.99812**, private **0.99919**) and the run-1 SFT submission (`02_distill_sft` Version 1; public 0.99250, private 0.99358).

## Setup

**Validation.** One fixed split for all comparisons: 20% of `train.csv` (306 problems), stratified by `skill`, `random_state=42`. The other 1,220 problems are used for examples and training. Test rows are never used for any choice.

**Normalization.** `canonical()` only rewrites the model's number into the required format (comma to dot, no separators or trailing zeros, `\frac{a}{b}` to `a/b`, reduced fractions, `0.3333333` to `1/3`).

**Inference.** Unsloth on Kaggle T4 ×2, one worker per GPU, batched greedy decoding. Empty outputs (Gemma 3 float16 overflow) are retried with smaller batches; a run with over 50% empty outputs fails loudly.

## Prompting

1. **Zero-shot CoT**: reason step by step, end with `Відповідь: <число>`.
2. **Few-shot**: three solved problems of the same skill; with no worked solutions in the data, an example shows only `steps` and the answer.
3. **Tool use**: a 1–2 sentence plan plus Python code that sets `answer`, run in a sandboxed process (5 s timeout). The prompt requires `Decimal`/`Fraction` and forbids `round()` (Python rounds half to even). Four demonstrations.
4. **Self-consistency (SC)**: tool use, 5 samples at T=0.7, majority vote.

| Strategy | Gemma-3-4B | MamayLM-4B |
|---|---|---|
| zero-shot CoT | 79.7% | 78.4% |
| few-shot | 69.3% | 72.2% |
| tool use | **91.5%** | 85.6% |
| tool use + SC×5 | **91.5%** | 90.2% |

**Tool use was the best prompt** (+11.8 pp for Gemma): the models know *what* to compute but slip in arithmetic, which Python removes. **Few-shot was worse than zero-shot** (−10.4 pp for Gemma) because answer-only examples taught the model to skip reasoning. **SC helped only MamayLM** (+4.6 pp): its code crashed on 19/306 problems and one of five samples usually runs, while Gemma's errors are systematic, so all samples agree on the same wrong answer.

**Errors** were labelled automatically as typical error (in `typical_errors`), format, code error or other (Table A1). Tool use cut "other" errors, mostly arithmetic, from 51 to 14 for Gemma. What remains are understanding errors: truncating instead of rounding (N-ROUND, 33–58%), remainder instead of quotient (N-DIVREM), fraction reduction and mixed numbers, and crashing GCD/LCM code in MamayLM. Every setup also had 4 format errors in D-MUL10: the dataset writes integer division by 10/100/1000 as a fraction (138 : 10 = 69/5), the model writes 13.8.

## Fine-tuning: distillation + LoRA SFT

**Data.** The teacher Qwen3-4B-Instruct-2507 (allowed only as a teacher) solves problems in the tool-use format. A solution is kept **only if its executed result equals the reference answer**: one greedy pass, then up to 4 samples at T=0.8. Sources: the 1,220 training problems (teacher 98.5%, 1,218 kept) and, as a bonus, **570 synthetic problems** from our generator `src/synth.py` (19 weak skills × 30, e.g. rounding, fractions, GCD/LCM, remainders, D-MUL10, multi-digit arithmetic; answers computed exactly, duplicates of train removed; teacher 99.1%, all kept). Total **1,788 verified examples**. The generator only makes training data and never answers test problems.

**Training.** Student: MamayLM, for its Ukrainian and because its main weakness, crashing code, is what correct code examples fix. LoRA r=16, alpha=32 on attention and MLP of the language model; 2 epochs, lr 2e-4, cosine, warmup 5%, effective batch 16, AdamW 8-bit, 16-bit weights, one T4, ~47 min. Loss only on response tokens; the training prompt has no demonstrations, so the test prompt is short. Loss drops from 0.83 to ~0.06 (Figures A2–A3).

| Validation (306 problems) | Accuracy |
|---|---|
| MamayLM, no fine-tuning, tool use | 85.6% |
| Best prompt: Gemma-3-4B, tool use | 91.5% |
| SFT, train only (1,216 ex.), run 1 | 98.4% |
| SFT, train + synthetic (1,785 ex.), run 1 | 98.7% |
| same + SC×5, run 1 | 98.7% |
| SFT + fraction-format rule, run 2 (**final**) | **100%** |

**Distillation + SFT was the largest gain overall**: +13 pp over the untrained MamayLM and +7 pp over the best prompt. **Synthetic data added +0.3 pp** (one problem), within noise. **SC after SFT adds nothing**, so the test run uses one greedy pass. The 4 errors left after run 1 were all D-MUL10 format errors; run 2 added a prompt rule (integers with a non-integer quotient → `Fraction`), one demonstration and the same convention in the synthetic data. No ablation was run for these three changes.

**Caveat.** The format rule was added after seeing validation errors, so 100% is optimistic. The test set is the independent check: the final model scores 99.8% public / 99.9% private, close to validation and above run 1 (99.3%), so the fix generalized (Table A2).

## What did not work

- **vLLM** refused Gemma 3 in float16 on a T4, so we used the slower Unsloth (~4.5 h prompting, ~3.5 h SFT notebook).
- **Answer-only few-shot** lost 7–10 pp against zero-shot CoT.
- **SC** costs 5× compute and helped only the untrained MamayLM.
- **MamayLM did not beat Gemma at prompting**, unlike the reference results.
- Not tried: fine-tuning Gemma, DPO with `typical_errors`, GRPO.

## How to run

Import a notebook from `notebooks/clean/` into Kaggle, add the competition data, select *GPU T4 x2*, Internet on, secret `HF_TOKEN` (Write). Run with `SMOKE = True`, then `False`. `01_prompting` gives the prompting results and `submission_prompting.csv`; `02_distill_sft` builds the data, trains, evaluates, writes `submission_sft_train_synth_k1.csv` and pushes the adapter. Executed notebooks: `notebooks/`; details: `notebooks/README.md`.

---

## Appendix

**Table A1.** Error types on the validation split (306 problems).

| Type | Gemma CoT | Gemma few-shot | Gemma tool | Gemma tool SC | Mamay CoT | Mamay few-shot | Mamay tool | Mamay tool SC |
|---|---|---|---|---|---|---|---|---|
| correct | 244 | 212 | 280 | 280 | 240 | 221 | 262 | 276 |
| typical error | 8 | 8 | 7 | 10 | 2 | 4 | 2 | 0 |
| format | 3 | 4 | 4 | 4 | 4 | 4 | 4 | 4 |
| code error | 0 | 0 | 1 | 0 | 0 | 0 | 19 | 6 |
| other | 51 | 82 | 14 | 12 | 60 | 77 | 19 | 20 |

**Table A2.** Validation accuracy vs. Kaggle scores.

| Submission (Kaggle notebook version) | Validation | Public | Private | Selected |
|---|---|---|---|---|
| `submission_prompting.csv` (`01-prompting` v2, Gemma tool use) | 91.5% | 0.92134 | 0.92699 | |
| run-1 SFT, train + synthetic (`02_distill_sft` v1) | 98.7% | 0.99250 | 0.99358 | yes |
| `submission_sft_train_synth_k1.csv` (`02_distill_sft` v4, final) | 100% | **0.99812** | **0.99919** | yes |

![Figure A1. Validation accuracy per skill for each prompting strategy](images/prompting_per_skill.png)

![Figure A2. Training loss, run 1 (train only vs. train + synthetic)](images/train_loss_ablation.png)

![Figure A3. Training loss, final run](images/train_loss_final.png)
