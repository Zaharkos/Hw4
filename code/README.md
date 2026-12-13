# Code · HW4 — Ukrainian grade-5 math with Gemma-3-4B / MamayLM-4B

**Approach.** The model does not do arithmetic "in its head". It writes a short Python program (program-of-thought, tool use).
We execute that program with exact `Fraction` arithmetic and write the value in the canonical format. On top of that:
LoRA SFT of both models on solutions written by the teacher Qwen3-4B and **verified by execution against the known answer**,
for the training part of the split plus **synthetic problems** from our own generators; self-consistency
(majority vote over executed answers); and an ensemble of both fine-tuned models.

## Files
| file | what it does |
|---|---|
| `notebooks/hw4_full_pipeline.ipynb` | **the whole pipeline in one Kaggle notebook** (stages below) |
| `src/hw4_utils.py` | data, fixed validation split, answer parsing/formatting, prompts, code execution, voting, multi-GPU generation |
| `src/gen_worker.py` | generation worker (Unsloth / transformers), one process per GPU |
| `src/train_sft.py` | LoRA SFT (Unsloth + TRL) |
| `src/synth.py` | our own synthetic problem generators (29 skills, exact answers) |
| `build_notebooks.py` | builds the notebook from `src/`: the notebook writes the helpers with `%%writefile`, so it is self-contained |
| `make_subs_local.py` | rebuilds the § 4 submissions on CPU from saved generations (see "How the final submissions were made") |
| `push_hf.py` | uploads the adapters with model cards to Hugging Face from a local machine (same card as § 5) |
| `results/` | validation accuracies, teacher statistics, training logs, submission files |

Notebook stages:
1. Data and the fixed validation split.
2. Synthetic problems, plus Qwen3-4B solutions verified by execution.
3. LoRA SFT of MamayLM and Gemma, in parallel on 2×T4.
4. Validation, test, ensemble, **submissions**.
5. Hugging Face push with model cards.
6. Prompting strategies × 2 base models: per-skill accuracy and error analysis.
7. Ablation without synthetic data.
8. Summary table.

Stages 5–8 are optional: if one fails, the notebook prints the error and continues.

## Running on Kaggle
1. Import `notebooks/hw4_full_pipeline.ipynb` (File → Import Notebook), then Add Input → the competition data.
2. Settings: **Accelerator: GPU T4 ×2** and **Internet: On**. Add-ons → Secrets → `HF_TOKEN` (a Hugging Face write token).
3. In the first code cell, set `HF_USER`.
4. *Save Version → Save & Run All.*

A fresh run does **not** fit into one 12-hour Kaggle session. Stages 1–3 take ≈ 5 h, and the § 4 generation (both models,
val + test, greedy + self-consistency) takes ≈ 7 h. The notebook is resumable:
- Attach the output of the previous version (Add Input → Your Work → this notebook) and run again.
- With `RESUME_FROM = "auto"`, the notebook copies the cached teacher generations, the trained adapters and finished
  generations, and computes only what is missing.
- With `FINISH_FT_GEN = False`, a partially finished § 4 generation is used as it is.

## How the final submissions were made
- **Run 1** (T4×2) finished stages 1–3. Training took 56 min for MamayLM and 55 min for Gemma, on 6,599 SFT examples each.
- MamayLM finished all § 4 generations (val + test, greedy + 6/8 SC samples).
- Gemma finished greedy decoding, plus SC for 108/306 val and 1,132/3,561 test problems.
- Then the session hit the 12-hour limit, before the cell that writes the CSV files.
- `make_subs_local.py results/kaggle_out` (the unpacked output of run 1) runs exactly the § 4 logic on CPU and wrote
  `results/submission_*.csv`.
- Final Kaggle submissions:
  - `submission_ft_ensemble.csv`: a vote over all answers of both LoRA models;
  - `submission_ft_mamay_sc+greedy.csv`.
- The adapters were uploaded with `push_hf.py` (`hf auth login`, then `python push_hf.py results/kaggle_out/adapters <hf_user>`).
- Stages 6 (prompting comparison) and 7 (ablation) were not run: the resumed run 2 did not get a GPU from the Kaggle queue
  before the deadline. The code for them is in the notebook.

Validation: `make_split(train, 0.2, seed=42)` gives 306 problems, stratified by skill. Their ids are in `results/val_ids.txt`.
Local use: put `train.csv`, `test.csv` and `sample_submission.csv` into `code/data/`; this folder is not committed.

## Rule compliance
* Test answers come only from Gemma-3-4B / MamayLM-4B (our LoRA adapters). Qwen3-4B only writes training data.
* Our code only executes the program the model wrote, then formats the value. The formatting rule: a non-integer is
  written as a decimal if the statement contains a decimal number, otherwise as a reduced fraction. The rule holds for
  all 1,526 train rows. It decides only how a value is written, never what the value is.
* Synthetic problems come from our own generators. Validation and test statements are removed from them. The validation
  set never enters training, few-shot exemplars or prompt choices.
