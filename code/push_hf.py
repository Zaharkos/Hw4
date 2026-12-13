"""Upload the trained LoRA adapters with a model card to the Hugging Face Hub (same card as § 5 of the notebook).

    hf auth login                                   # once; the token is stored by huggingface_hub, not in this repo
    python push_hf.py <adapters_dir> <hf_user>      # adapters_dir = adapters/ from the Kaggle notebook output
"""
import json
import os
import sys

from huggingface_hub import HfApi

ADAPTERS, USER = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
BASES = {"mamay": ("INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0", "mamaylm-4b-ukr-math-pot-lora"),
         "gemma": ("google/gemma-3-4b-it", "gemma-3-4b-ukr-math-pot-lora")}
VAL = json.load(open(os.path.join(HERE, "results", "ft_results.json")))
TEACHER = json.load(open(os.path.join(HERE, "results", "teacher_stats.json")))
sys.path.insert(0, os.path.join(HERE, "src"))
from hw4_utils import PROMPT_POT  # noqa: E402  (the exact prompt used in training and inference)

PROMPT = PROMPT_POT.format(q="<задача>")

CARD = """---
base_model: {base}
library_name: peft
license: gemma
language: [uk]
pipeline_tag: text-generation
tags: [lora, unsloth, trl, sft, math, ukrainian, program-of-thought]
---
# {repo}

LoRA adapter for **{base}** that solves Ukrainian grade-5 math word problems by writing a short Python program
(program-of-thought). The program is executed and the variable `answer` is the result.
Made for Homework 4 of the UCU Artificial Intelligence 2026 course. Code: the course homework repository (`code/` folder).

## Training data
* {n_train} problems from the training part of the course `train.csv` (a fixed 20% stratified validation split, seed 42, is held out).
* {n_syn} synthetic problems made by our own Python generators for all 29 skills, with exact answers. Generated problems
  whose text matches a validation or test problem are removed.
* Solutions are written by the teacher **Qwen/Qwen3-4B** (non-thinking mode) and **kept only if the executed program gives
  the known answer**. Unsolved problems get one retry with 4 samples (T = 0.9).
* {n_sft} examples in total ({n_sft_train} from the training part, up to 2 solutions per problem; {n_sft_syn} synthetic).

## Training setup
Unsloth + TRL SFT, LoRA r=16, alpha=32, dropout 0, all attention and MLP projections of the language model,
16-bit base weights, fp16 on one Kaggle T4, 1 epoch, lr 2e-4, cosine schedule, warmup 3%, effective batch 16
(4 x 4 accumulation), max length 768, loss on the response only. Training time: {minutes:.0f} min, final train loss {loss:.3f}.

## Validation accuracy (306 held-out problems from train.csv)
| decoding | accuracy |
|---|---|
| greedy | {acc_greedy:.2%} |
| self-consistency (T = 0.7) + greedy, majority vote | {acc_sc:.2%} |

All validation errors are in one skill (F-REDUCE, "by what largest number can a fraction be reduced"): the model builds
`Fraction(a, b)`, which is already reduced, and then takes the GCD of the reduced numbers.

## Usage
One user turn with the Gemma chat template:
~~~
{prompt}
~~~
Take the ```python``` block from the reply, run it with `from fractions import Fraction` available and read `answer`.
Non-integer answers are written as a decimal if the problem text has a decimal number, otherwise as a reduced fraction.
"""

api = HfApi()  # uses the token saved by `hf auth login`
for m, (base, name) in BASES.items():
    folder = os.path.join(ADAPTERS, m)
    info = json.load(open(os.path.join(folder, "train_info.json")))
    repo = f"{USER}/{name}"
    card = CARD.format(base=base, repo=repo, n_train=TEACHER["n_train_part"], n_syn=TEACHER["n_synthetic"],
                       n_sft=info["n_examples"], n_sft_train=TEACHER["sft_by_source"]["train"],
                       n_sft_syn=TEACHER["sft_by_source"]["synthetic"], minutes=info["minutes"], loss=info["train_loss"],
                       acc_greedy=VAL[f"ft_{m}_greedy"], acc_sc=VAL[f"ft_{m}_sc+greedy"], prompt=PROMPT)
    open(os.path.join(folder, "README.md"), "w", encoding="utf-8").write(card)
    api.create_repo(repo, exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=repo, ignore_patterns=["ckpt/*", "checkpoint-*"])
    print("pushed https://huggingface.co/" + repo)
