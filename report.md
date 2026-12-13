---
title: Homework 4 - Ukrainian grade-5 math with Gemma-3-4B and MamayLM-4B
author: Zakhar Veresniuk
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## 1. Idea and setup

Small models make most of their mistakes in plain arithmetic: long addition, decimals, rounding, and reducing fractions. So I don't ask the model to compute the answer itself. Instead it writes a short Python program (program-of-thought, a kind of tool use). I run the program with exact `Fraction` math and take the variable `answer`. My code only runs what the model wrote and formats the result. It never computes anything on its own.

**Validation.** All comparisons use one fixed split: 20% of `train.csv`, stratified by skill, seed 42. That gives 306 problems. The other 1,220 problems are the "training part", the only source of training data.

**Answer format.** A non-integer is written as a decimal if the problem text has a decimal number in it (like `8,586`), and as a reduced fraction otherwise. I checked this rule on all 1,526 train rows and it always matches the given answer. It only decides how a number is written, not what the number is.

All code is in `code/` (one Kaggle notebook plus helper scripts). See `code/README.md` for how to run it.

## 2. Prompting without fine-tuning (not done)

The notebook has a stage that compares 6 prompting strategies on both base models (direct answer, CoT, few-shot CoT, PoT, few-shot PoT, few-shot PoT with self-consistency). I didn't get results from it. The first run used up the whole 12-hour session on training and generation (see section 4). The second run waited in the Kaggle GPU queue for more than 2 hours, and I ran out of time before the deadline.

So the only reference for the base models is the organisers' CoT baseline on the test set: 81.1% for Gemma and 84.3% for MamayLM. This is not the same split as my validation, so it's only a rough comparison.

## 3. Fine-tuning

**Data.** I wrote my own generators for all 29 skills (`code/src/synth.py`). They make new problems with exact answers: 150 per skill, 4,350 in total. Any generated problem whose text matches a validation or test problem is removed.

The teacher is Qwen3-4B in non-thinking mode. It writes Python solutions for the training part and for the synthetic problems. I keep a solution only if running it gives the correct answer. Unsolved problems get one more try with 4 samples. The teacher solved 94.6% of the training part and 92.7% of the synthetic problems on the first try. The final SFT set has 6,599 examples: 2,310 from the training part (up to 2 solutions per problem) and 4,289 synthetic. The teacher never sees validation or test problems.

**Training.** Unsloth LoRA with r = 16, alpha = 32, on all attention and MLP layers. The base model is in 16-bit, training uses fp16 on a T4, for 1 epoch with lr 2e-4, cosine schedule and effective batch 16. The loss is only on the answer part. Both models trained at the same time, one per T4. Each took about 55 minutes, and the final train loss was 0.18 for MamayLM and 0.20 for Gemma (loss curve in the appendix).

**Results.** At test time both models get the same zero-shot PoT prompt they were trained on. "SC + greedy" means a majority vote over the greedy answer and the sampled answers (T = 0.7).

| model | val greedy | val SC + greedy |
|---|---|---|
| MamayLM + LoRA | 98.69% | 98.69% |
| Gemma + LoRA | 98.69% | 98.69% |
| ensemble of both | - | 98.69% |

My best final submission got **0.98997 on the private leaderboard**. For comparison, the organisers' CoT baseline on the test set was 0.811 for Gemma and 0.843 for MamayLM, and Qwen3-4B (the teacher) got 0.975.

All fine-tuned versions make the same 4 mistakes on validation, so the split can't tell them apart anymore. One problem is 0.33%. On the test set the submissions still differ in 5 to 46 answers, so I chose the final ones by how they are built.

Adapters on Hugging Face (model cards include the data, the training setup and the validation accuracy):

- [Zaharko/mamaylm-4b-ukr-math-pot-lora](https://huggingface.co/Zaharko/mamaylm-4b-ukr-math-pot-lora)
- [Zaharko/gemma-3-4b-ukr-math-pot-lora](https://huggingface.co/Zaharko/gemma-3-4b-ukr-math-pot-lora)

**Error analysis.** Per skill, both fine-tuned models get 100% on 28 of 29 skills and 7/11 on F-REDUCE. All 4 validation errors come from that one skill: "by what largest number can the fraction 60/75 be reduced?". Both models write `Fraction('60/75')`, but Python reduces it right away to 4/5. They then take the GCD of 4 and 5 and answer 1 instead of 15. I also found a teacher solution in the training data that does the same wrong thing and then just writes `answer = 15` by hand. It passed my check because I only compare the final answer. So checking by answer alone lets some bad reasoning into the training data. A simple fix would be to also check that the program actually computes the answer and doesn't just type it in.

## 4. Problems and things that didn't work

- **Time limit.** The full notebook didn't fit into one 12-hour Kaggle session. Generation with plain transformers on a T4 was much slower than I planned (about 38 programs per minute per GPU). The run stopped right before it wrote the submission files. All model outputs were saved, so I rebuilt the submissions on CPU with the same code (`code/make_subs_local.py`). Then I made the notebook able to resume from the previous run's output.
- **Gemma self-consistency is partial.** Because of the limit, Gemma got sampled answers for only 108 of 306 validation problems and 1,132 of 3,561 test problems. For the rest it uses only the greedy answer.
- **No ablation.** I planned to train MamayLM without the synthetic problems to measure their effect. It is in the notebook (stage 7) but didn't run for the same reason as section 2.
- **fp16 on T4.** Gemma 3 can overflow in fp16. I used Unsloth and checked the share of empty outputs, and it stayed close to zero.


## Appendix

**Figure 1.** Training loss of both LoRA runs.

![Training loss](images/train_loss.png)
