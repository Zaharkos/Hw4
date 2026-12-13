"""Rebuild the § 4 submissions on CPU from the generations saved by an interrupted Kaggle run.

    python make_subs_local.py results/kaggle_out     # = unpacked "Output" of the Kaggle notebook version

The fine-tuned models already wrote their programs on Kaggle (gen_ft_<model>/). Here we only execute those programs,
evaluate on the fixed validation split and write the submission files into results/ (same logic as § 4 of the notebook).
Used for the final submissions because the first full run hit the 12 h Kaggle limit right before writing them.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from hw4_utils import (answers_from_code, build_messages, evaluate, load_data, load_partial_generation,  # noqa: E402
                       make_split, save_submission, vote)

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/kaggle_out"
RES = "results"
K_VAL, K_TEST = 8, 6
os.makedirs(RES, exist_ok=True)
train, test, sample = load_data()
tr, va = make_split(train, 0.2, seed=42)
DF = {"val": va, "test": test}


def pot_jobs(df, prefix, k):  # same jobs as in § 4 (only tags and prompt counts matter here)
    prompts = [build_messages("pot", q) for q in df["statement"]]
    return [dict(tag=prefix + "greedy", prompts=prompts, n=1), dict(tag=prefix + "sc", prompts=prompts, n=k)]


A = {}
for m in ["mamay", "gemma"]:
    gen = load_partial_generation(os.path.join(OUT, f"gen_ft_{m}"), pot_jobs(va, "val_", K_VAL) + pot_jobs(test, "test_", K_TEST))
    if gen is None:
        continue
    for sp, df in DF.items():
        st = df["statement"].tolist()
        A[(m, sp)] = ([a[0] if a else None for a in answers_from_code(gen[f"{sp}_greedy"], st)],
                      answers_from_code(gen[f"{sp}_sc"], st))


def combos(sp):
    ms, out = [m for m in ["mamay", "gemma"] if (m, sp) in A], {}
    for m in ms:
        g, s = A[(m, sp)]
        out[f"ft_{m}_greedy"] = g
        out[f"ft_{m}_sc+greedy"] = [vote([gi] + si)[0] for gi, si in zip(g, s)]
    if len(ms) > 1:  # ensemble: vote over every answer of both models; ties -> first = MamayLM greedy
        out["ft_ensemble"] = [vote(sum(([A[(m, sp)][0][i]] + A[(m, sp)][1][i] for m in ms), []))[0]
                              for i in range(len(DF[sp]))]
    return out


val = {k: evaluate(va, v, k)["acc"] for k, v in combos("val").items()}
print("val accuracy %:", json.dumps({k: round(v * 100, 2) for k, v in sorted(val.items(), key=lambda kv: -kv[1])}, indent=1))
json.dump(val, open(os.path.join(RES, "ft_results.json"), "w"), indent=1)
for k, preds in combos("test").items():
    save_submission(sample, test, preds, os.path.join(RES, f"submission_{k}.csv"))
