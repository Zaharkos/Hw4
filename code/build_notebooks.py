"""Builds the single Kaggle notebook notebooks/hw4_full_pipeline.ipynb from the code in src/.

The notebook is self-contained: its first cells write the src/*.py helpers into the working dir
with %%writefile, so nothing has to be uploaded to Kaggle except the notebook itself.
    python build_notebooks.py
"""
import json
import os

ROOT = os.path.dirname(os.path.abspath(__file__))


def src(name):
    return open(os.path.join(ROOT, "src", name), encoding="utf-8").read()


_ID = [0]


def _id():
    _ID[0] += 1
    return f"c{_ID[0]:03d}"


def md(text):
    return {"cell_type": "markdown", "id": _id(), "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "id": _id(), "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n")}


def writefile(name):
    return code(f"%%writefile {name}\n" + src(name))


def save(cells, fname):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
    with open(os.path.join(ROOT, "notebooks", fname), "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print("wrote", fname)




SETUP_COMMON = r'''
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
os.chdir(WORK); sys.path.insert(0, WORK)
try:  # HF token from Kaggle secrets (Add-ons -> Secrets -> HF_TOKEN)
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded")
except Exception as e:
    print("no HF_TOKEN secret:", type(e).__name__)
!nvidia-smi -L
'''


def opt(name, text):
    """Non-critical stage: an exception is printed and the notebook continues."""
    body = "\n".join(("    " + l) if l.strip() else l for l in text.strip("\n").splitlines())
    return code(f'with optional_stage("{name}"):\n' + body)


CELLS = [
    md(r"""
# UCU AI 2026 · HW4 — Ukrainian grade-5 math with Gemma-3-4B / MamayLM-4B (full pipeline)

**Idea.** The model writes a short Python program (*program-of-thought*, tool use), we execute it with exact `Fraction` arithmetic
and write the value in the canonical answer format. On top: LoRA SFT on verified solutions from a teacher, synthetic data, self-consistency.

| § | stage | ≈ GPU time (2×T4) |
|---|---|---|
| 1 | setup, data, fixed validation split | — |
| 2 | synthetic problems (own generators) + teacher Qwen3-4B solutions verified by execution | 1–1.5 h |
| 3 | LoRA SFT of MamayLM-4B and Gemma-3-4B, in parallel (one per GPU) | ~1 h |
| 4 | fine-tuned models: validation, test, ensemble, **submissions** | ~1.5 h |
| 5 | push adapters + model cards to Hugging Face | — |
| 6 | prompting strategies (6 × 2 models) on validation, per-skill accuracy, error analysis | ~1 h |
| 7 | ablation: SFT without synthetic data (bonus) | ~0.7 h |
| 8 | summary tables for the report | — |

Stages 5–8 are *optional*: if one fails, the error is printed and the notebook continues, so the submissions from § 4 are never lost.

**Kaggle settings:** Accelerator **GPU T4 ×2**, Internet **on**, input = competition data, secret `HF_TOKEN` (write).
Run with *Save Version → Save & Run All*. A fresh run does not fit in one 12 h session on T4×2 (the § 4 generation is the\nbottleneck): attach the output of the previous version as input and run again — it resumes (`RESUME_FROM`).
"""),
    code(r'''
# ---------------- configuration ----------------
HF_USER = "your-hf-username"        # <- change me (adapters are pushed to HF_USER/...)
PUSH_TO_HUB = True
N_PER_SKILL = 150                   # synthetic problems per skill (29 skills)
TRAIN_MODELS = ["mamay", "gemma"]   # both trained in parallel on 2×T4
EPOCHS, LR, MAX_EXAMPLES = 1.0, 2e-4, 7000
K_VAL, K_TEST = 8, 6                # self-consistency samples for fine-tuned models (validation / test)
RUN_PROMPTING = True                # § 6
PROMPTING_TEST_SUBMISSION = False   # also predict test with the best prompting setup (+~30 min)
RUN_ABLATION = True                 # § 7
K_SC = 5                            # § 6 self-consistency samples for the base models
# Resume from the output of an earlier (e.g. timed-out) version of this notebook: attach it with
# Add Input -> Your Work -> <this notebook>. "auto" finds it under /kaggle/input; "" = start from scratch.
# Cached teacher generations, trained adapters and finished generations are reused instead of recomputed.
RESUME_FROM = "auto"
FINISH_FT_GEN = False               # resumed run: False = use partially finished § 4 generations as they are
'''),
    code(r'''
!pip install -q unsloth
''' + SETUP_COMMON + r'''
import traceback, contextlib, subprocess
FAILED_STAGES = []

@contextlib.contextmanager
def optional_stage(name):
    try:
        yield
    except Exception:
        traceback.print_exc()
        FAILED_STAGES.append(name)
        print(f"!!! optional stage '{name}' failed -> continuing")
'''),
    writefile("hw4_utils.py"),
    writefile("gen_worker.py"),
    writefile("train_sft.py"),
    writefile("synth.py"),
    code(r'''
import glob, shutil
if RESUME_FROM == "auto":
    hits = sorted(glob.glob("/kaggle/input/**/adapters/mamay/train_info.json", recursive=True))
    RESUME_FROM = hits[0].rsplit("/adapters/", 1)[0] if hits else ""
if RESUME_FROM:
    print("resuming from", RESUME_FROM)
    for name in sorted(os.listdir(RESUME_FROM)):
        src_p, dst_p = os.path.join(RESUME_FROM, name), os.path.join(WORK, name)
        if os.path.isdir(src_p) and (name == "adapters" or name.startswith("gen_")):
            shutil.copytree(src_p, dst_p, dirs_exist_ok=True); print("  copied", name + "/")
else:
    print("fresh run (no previous output attached)")
'''),
    md("## 1 · Data and the fixed validation split"),
    code(r'''
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from collections import Counter
from hw4_utils import *
from synth import generate_synthetic

train, test, sample = load_data()
tr, va = make_split(train)   # 20 %, stratified by skill, seed 42 -- used for ALL comparisons
print(len(train), "train rows ->", len(tr), "training part /", len(va), "validation;", len(test), "test")
open("val_ids.txt", "w").write("\n".join(sorted(va["id"])))
print(train["skill"].value_counts().to_dict())
'''),
    md(r"""
## 2 · Synthetic problems + teacher solutions
* **Synthetic problems** come from our own generators (`synth.py`) with exact answers. Statements that coincide with validation or test statements are removed.
* **Teacher** `Qwen/Qwen3-4B` (non-thinking) writes Python solutions for the training part and the synthetic problems, plus CoT solutions
  for the training part (few-shot exemplars in § 6). A solution is **kept only if the executed program reproduces the known answer**;
  unsolved problems get a retry with 4 samples. The teacher never sees validation or test problems.
"""),
    code(r'''
exclude = set(va["statement"]) | set(test["statement"])
syn = pd.DataFrame(generate_synthetic(N_PER_SKILL, seed=2026, exclude=exclude))
print(len(syn), "synthetic problems")
syn.groupby("skill").head(1)[["skill", "statement", "answer"]]
'''),
    code(r'''
TEACHER_DIR = os.path.join(WORK, "gen_teacher")
q_tr, q_syn = tr["statement"].tolist(), syn["statement"].tolist()
jobs = [
    dict(tag="tr_pot", prompts=[build_messages("pot", q) for q in q_tr], n=2, temperature=0.7, max_new_tokens=512),
    dict(tag="tr_cot", prompts=[build_messages("cot", q) for q in q_tr], n=1, temperature=0.0, max_new_tokens=700),
    dict(tag="syn_pot", prompts=[build_messages("pot", q) for q in q_syn], n=1, temperature=0.0, max_new_tokens=512),
]
gen = run_generation(TEACHER, jobs, TEACHER_DIR, backend="hf")
print(gen["tr_pot"][0][0][:800])
'''),
    code(r'''
def verified_pot(outputs, df):
    ans = answers_from_code(outputs, df["statement"].tolist())
    gold = [canon_gold(a, q) for a, q in zip(df["answer"], df["statement"])]
    good = []
    for outs, aa, g in zip(outputs, ans, gold):
        codes, seen = [], set()
        for o, a in zip(outs, aa):
            c = extract_code(o)
            if a == g and c and c.strip() not in seen:
                seen.add(c.strip()); codes.append(c.strip())
        good.append(codes)
    first_acc = sum(a[0] == g for a, g in zip(ans, gold)) / len(gold)
    return good, first_acc

tr_good, tr_acc = verified_pot(gen["tr_pot"], tr)
syn_good, syn_acc = verified_pot(gen["syn_pot"], syn)
cot_ans = answers_from_text(gen["tr_cot"], q_tr)
tr_gold = [canon_gold(a, q) for a, q in zip(tr["answer"], tr["statement"])]
cot_ok = [a[0] == g for a, g in zip(cot_ans, tr_gold)]
print(f"teacher PoT acc (1st sample): training part {tr_acc:.3f}, synthetic {syn_acc:.3f}; teacher CoT acc {np.mean(cot_ok):.3f}")

miss_tr = [i for i, g in enumerate(tr_good) if not g]
miss_syn = [i for i, g in enumerate(syn_good) if not g]
jobs = [dict(tag="tr_pot_retry", prompts=[build_messages("pot", q_tr[i]) for i in miss_tr], n=4, temperature=0.9, max_new_tokens=512),
        dict(tag="syn_pot_retry", prompts=[build_messages("pot", q_syn[i]) for i in miss_syn], n=4, temperature=0.9, max_new_tokens=512)]
jobs = [j for j in jobs if j["prompts"]]
if jobs:
    gen2 = run_generation(TEACHER, jobs, TEACHER_DIR, backend="hf")
    if "tr_pot_retry" in gen2:
        for i, g in zip(miss_tr, verified_pot(gen2["tr_pot_retry"], tr.iloc[miss_tr])[0]): tr_good[i] = g[:1]
    if "syn_pot_retry" in gen2:
        for i, g in zip(miss_syn, verified_pot(gen2["syn_pot_retry"], syn.iloc[miss_syn])[0]): syn_good[i] = g[:1]
print("solved:", sum(map(bool, tr_good)), "/", len(tr), "training part;", sum(map(bool, syn_good)), "/", len(syn), "synthetic")
'''),
    code(r'''
MAX_PER_TRAIN, MAX_PER_SYN = 2, 1
sft = []
for df, goods, src_name, cap in [(tr, tr_good, "train", MAX_PER_TRAIN), (syn, syn_good, "synthetic", MAX_PER_SYN)]:
    for (_, r), codes in zip(df.iterrows(), goods):
        for c in codes[:cap]:
            sft.append({"id": r["id"], "skill": r["skill"], "source": src_name,
                        "messages": [user_msg("pot", r["statement"]), {"role": "assistant", "content": wrap_code(c)}]})
assert not {x["id"] for x in sft} & set(va["id"]), "validation leakage!"
with open("sft_pot.jsonl", "w") as f:
    for x in sft: f.write(json.dumps(x, ensure_ascii=False) + "\n")

shot_rows = [{"id": r["id"], "skill": r["skill"], "statement": r["statement"],
              "pot": wrap_code(codes[0]) if codes else None, "cot": cot[0].strip() if ok else None}
             for (_, r), codes, cot, ok in zip(tr.iterrows(), tr_good, gen["tr_cot"], cot_ok)]
with open("teacher_shots.jsonl", "w") as f:
    for x in shot_rows: f.write(json.dumps(x, ensure_ascii=False) + "\n")

teacher_stats = {"n_train_part": len(tr), "n_val": len(va), "n_synthetic": len(syn), "n_sft": len(sft),
                 "teacher_pot_acc_train": tr_acc, "teacher_pot_acc_syn": syn_acc, "teacher_cot_acc_train": float(np.mean(cot_ok)),
                 "sft_by_source": dict(Counter(x["source"] for x in sft))}
json.dump(teacher_stats, open("teacher_stats.json", "w"), indent=1)
print(json.dumps(teacher_stats, indent=1)); print(sft[0]["messages"][1]["content"])
'''),
    md(r"""
## 3 · LoRA SFT (both models in parallel, one T4 each)
Unsloth LoRA r = 16, α = 32 on all attention + MLP projections of the language model, 16-bit base, fp16, 1 epoch, lr 2e-4, cosine,
effective batch 16, loss on the answer only. On CUDA OOM the run is retried with a smaller micro-batch, then with a 4-bit base.
"""),
    code(r'''
def write_sft(sources, path):
    rows = [r for r in sft if r["source"] in sources]
    with open(path, "w") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path, len(rows)

FALLBACKS = [(), ("--bs", "2", "--ga", "8"), ("--bs", "2", "--ga", "8", "--load_4bit")]

def train_models(specs):
    """specs: {run_name: (base_model, sft_path, adapter_dir)} -> trains up to #GPU runs at a time."""
    todo = [k for k, (_, _, out) in specs.items() if not os.path.exists(os.path.join(out, "train_info.json"))]
    attempt, running, ngpu, t0 = {k: 0 for k in todo}, {}, gpu_count(), time.time()
    def launch(k, gpu):
        base, data, out = specs[k]
        cmd = [sys.executable, "train_sft.py", "--base", base, "--data", data, "--out", out, "--epochs", str(EPOCHS),
               "--lr", str(LR), "--max_examples", str(MAX_EXAMPLES), *FALLBACKS[attempt[k]]]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
        return subprocess.Popen(cmd, stdout=open(f"train_{k}.log", "a"), stderr=subprocess.STDOUT, env=env)
    while todo or running:
        while todo and len(running) < ngpu:
            k = todo.pop(0)
            gpu = [g for g in range(ngpu) if g not in [x[1] for x in running.values()]][0]
            running[k] = (launch(k, gpu), gpu); print(f"started {k} on GPU{gpu} (attempt {attempt[k]})")
        time.sleep(60)
        for k, (p, gpu) in list(running.items()):
            tail = [l for l in open(f"train_{k}.log", errors="ignore").read().replace("\r", "\n").splitlines() if l.strip()]
            print(f"{(time.time() - t0) / 60:5.1f} min [{k}] {tail[-1][-150:] if tail else ''}", flush=True)
            if p.poll() is None: continue
            del running[k]
            if p.returncode == 0: print(f"{k} finished")
            elif attempt[k] + 1 < len(FALLBACKS):
                attempt[k] += 1; todo.append(k); print(f"{k} failed (code {p.returncode}), retry with {FALLBACKS[attempt[k]]}")
            else:
                print(open(f"train_{k}.log").read()[-4000:]); raise RuntimeError(f"training {k} failed")

SFT_ALL, n_all = write_sft(["train", "synthetic"], "sft_all.jsonl")
ADAPTERS = {m: os.path.join(WORK, "adapters", m) for m in TRAIN_MODELS}
print(n_all, "SFT examples")
train_models({m: (MODELS[m], SFT_ALL, ADAPTERS[m]) for m in TRAIN_MODELS})
'''),
    code(r'''
fig, ax = plt.subplots(figsize=(6, 3))
for m in TRAIN_MODELS:
    info = json.load(open(os.path.join(ADAPTERS[m], "train_info.json")))
    h = [x for x in info["log_history"] if "loss" in x]
    ax.plot([x["step"] for x in h], [x["loss"] for x in h], label=f"{m} ({info['minutes']:.0f} min)")
ax.set_xlabel("step"); ax.set_ylabel("train loss"); ax.set_yscale("log"); ax.legend(); plt.tight_layout()
plt.savefig("train_loss.png", dpi=150); plt.show()
'''),
    md(r"""
## 4 · Fine-tuned models: validation, test, submissions
Zero-shot PoT prompt (the same as in training); greedy + self-consistency (T = 0.7), majority vote over executed answers;
ensemble = vote over all answers of both models (ties → MamayLM greedy).
"""),
    code(r'''
def pot_jobs(df, prefix, k):
    prompts = [build_messages("pot", q) for q in df["statement"]]
    return [dict(tag=prefix + "greedy", prompts=prompts, n=1, temperature=0.0, max_new_tokens=400),
            dict(tag=prefix + "sc", prompts=prompts, n=k, temperature=0.7, max_new_tokens=400)]

def ft_generation(m):
    jobs, d = pot_jobs(va, "val_", K_VAL) + pot_jobs(test, "test_", K_TEST), os.path.join(WORK, f"gen_ft_{m}")
    if RESUME_FROM and not FINISH_FT_GEN and os.path.isdir(d):
        part = load_partial_generation(d, jobs)  # resumed run: take what the previous run finished
        if part is not None:
            return part
    return run_generation(MODELS[m], jobs, d, adapter=ADAPTERS[m])

GEN = {m: ft_generation(m) for m in TRAIN_MODELS}

def ft_answers(gen_m, df, split):
    g, ge = answers_from_code(gen_m[f"{split}_greedy"], df["statement"].tolist(), return_errors=True)
    s, _ = answers_from_code(gen_m[f"{split}_sc"], df["statement"].tolist(), return_errors=True)
    return [a[0] if a else None for a in g], s, [e[0] if e else None for e in ge]

A = {(m, sp): ft_answers(GEN[m], va if sp == "val" else test, sp) for m in TRAIN_MODELS for sp in ["val", "test"]}

def combos(split):
    n, out = len(va if split == "val" else test), {}
    for m in TRAIN_MODELS:
        g, s, _ = A[(m, split)]
        out[f"ft_{m}_greedy"] = g
        out[f"ft_{m}_sc"] = [vote(x)[0] for x in s]
        out[f"ft_{m}_sc+greedy"] = [vote([gi] + x)[0] for gi, x in zip(g, s)]
    if len(TRAIN_MODELS) > 1:
        out["ft_ensemble"] = [vote(sum(([A[(m, split)][0][i]] + A[(m, split)][1][i] for m in TRAIN_MODELS), []))[0] for i in range(n)]
    return out

VAL = {k: evaluate(va, v, k) for k, v in combos("val").items()}
ft_tab = pd.Series({k: v["acc"] for k, v in VAL.items()}).sort_values(ascending=False)
display((ft_tab * 100).round(2).to_frame("val acc %"))
json.dump({k: v["acc"] for k, v in VAL.items()}, open("ft_results.json", "w"), indent=1)
'''),
    code(r'''
TEST = combos("test")
for k, preds in TEST.items():
    save_submission(sample, test, preds, f"submission_{k}.csv")
print("\nRecommended final submissions (best on validation):", list(ft_tab.index[:2]))
keys = list(TEST)  # agreement between configurations on test (no labels involved)
display(pd.DataFrame([[np.mean([a == b for a, b in zip(TEST[x], TEST[y])]) for y in keys] for x in keys], index=keys, columns=keys).round(3))
'''),
    code(r'''
ps = pd.DataFrame({k: VAL[k]["per_skill"] for k in VAL})
ps.insert(0, "n", va.groupby("skill").size())
ps.to_csv("ft_per_skill.csv")
display(ps.style.format("{:.2f}", subset=list(VAL)).background_gradient(cmap="RdYlGn", vmin=0.7, vmax=1, subset=list(VAL)))
for m in TRAIN_MODELS:
    et = error_table(va, A[(m, "val")][0], A[(m, "val")][2])
    et.to_csv(f"errors_ft_{m}_greedy.csv", index=False)
    print(f"\n{m} greedy: {len(et)} errors", et["category"].value_counts().to_dict())
    display(et.head(10)[["skill", "statement", "gold", "pred", "category"]])
'''),
    md("## 5 · Push adapters + model cards to the Hugging Face Hub"),
    code(r'''
CARD = """---
base_model: {base}
library_name: peft
license: gemma
language: [uk]
tags: [lora, unsloth, math, ukrainian, program-of-thought, sft]
---
# {repo}

LoRA adapter for **{base}** that solves Ukrainian grade-5 math word problems by writing a short Python program
(program-of-thought); the program is executed and the variable `answer` is the result.
Made for Homework 4 of the UCU Artificial Intelligence 2026 course.

## Training data
* {n_train} problems from the training part of the course `train.csv` (a fixed 20 % stratified validation split is held out),
* {n_syn} synthetic problems produced by our own Python generators for the 29 skills (exact answers; statements that coincide
  with validation/test statements removed),
* solutions written by the teacher **Qwen/Qwen3-4B** (non-thinking mode) and **kept only if the executed program reproduces
  the known answer**; {n_sft} examples in total (≤2 solutions per train problem, 1 per synthetic problem).

## Training setup
Unsloth + TRL SFT, LoRA r=16, alpha=32, dropout 0, all attention and MLP projections of the language model,
16-bit base weights, fp16 on a Kaggle T4, {epochs} epoch(s), lr {lr}, cosine schedule, effective batch 16, max length 768,
loss on the response only. Training time: {minutes:.0f} min.

## Validation accuracy (306 held-out problems from train.csv)
| decoding | accuracy |
|---|---|
| greedy | {acc_greedy:.2%} |
| self-consistency ({k} samples) + greedy | {acc_sc:.2%} |

## Usage
Prompt (single user turn, Gemma chat template):
```
{prompt}
```
Run the returned ```python``` block with `from fractions import Fraction` available and read `answer`.
"""
'''),
    opt("HF push", r'''
if PUSH_TO_HUB and os.environ.get("HF_TOKEN") and HF_USER != "your-hf-username":
    from huggingface_hub import HfApi
    api = HfApi(token=os.environ["HF_TOKEN"])
    for m in TRAIN_MODELS:
        info = json.load(open(os.path.join(ADAPTERS[m], "train_info.json")))
        repo = f"{HF_USER}/{'mamaylm' if m == 'mamay' else 'gemma-3'}-4b-ukr-math-pot-lora"
        card = CARD.format(base=MODELS[m], repo=repo, n_train=len(tr), n_syn=teacher_stats["sft_by_source"].get("synthetic", 0),
                           n_sft=info["n_examples"], epochs=EPOCHS, lr=LR, minutes=info["minutes"],
                           acc_greedy=VAL[f"ft_{m}_greedy"]["acc"], acc_sc=VAL[f"ft_{m}_sc+greedy"]["acc"], k=K_VAL,
                           prompt=PROMPT_POT.format(q="<задача>"))
        open(os.path.join(ADAPTERS[m], "README.md"), "w").write(card)
        api.create_repo(repo, exist_ok=True)
        api.upload_folder(folder_path=ADAPTERS[m], repo_id=repo, ignore_patterns=["ckpt/*", "checkpoint-*"])
        print("pushed https://huggingface.co/" + repo)
else:
    print("skip push: set HF_USER and the HF_TOKEN secret (adapters are also in the notebook output: adapters/)")
'''),
    md(r"""
## 6 · Prompting strategies without fine-tuning (both base models, same validation split)
| tag | strategy |
|---|---|
| `direct` | zero-shot, answer only |
| `cot` | zero-shot Ukrainian chain-of-thought ending with `Відповідь: <число>` (≈ the organisers' reference) |
| `fs_cot` | 3-shot CoT, exemplars of the **same skill** from the training part (teacher solutions, verified) |
| `pot` | zero-shot tool use: the model writes Python, we execute it |
| `fs_pot` | 3-shot program-of-thought |
| `fs_pot_sc` | `fs_pot` + self-consistency, `K_SC` samples (T = 0.7), majority vote |
"""),
    opt("prompting: generation", r'''
POOLS = {"pot": ShotPool(shot_rows, "pot", k=3), "cot": ShotPool(shot_rows, "cot", k=3)}
STRATS = {  # name: (prompt kind, few-shot?, n, temperature, max_new_tokens)
    "direct": ("direct", False, 1, 0.0, 24), "cot": ("cot", False, 1, 0.0, 768), "fs_cot": ("cot", True, 1, 0.0, 768),
    "pot": ("pot", False, 1, 0.0, 400), "fs_pot": ("pot", True, 1, 0.0, 400), "fs_pot_sc": ("pot", True, K_SC, 0.7, 400)}

def make_jobs(df, strategies, prefix=""):
    jobs = []
    for s in strategies:
        kind, fs, n, t, mx = STRATS[s]
        prompts = [build_messages(kind, q, POOLS[kind].get(sk, i) if fs else ())
                   for q, sk, i in zip(df["statement"], df["skill"], df["id"])]
        jobs.append(dict(tag=prefix + s, prompts=prompts, n=n, temperature=t, max_new_tokens=mx))
    return jobs

def to_answers(strategy, outputs, df):
    if STRATS[strategy][0] == "pot":
        return answers_from_code(outputs, df["statement"].tolist(), return_errors=True)
    return answers_from_text(outputs, df["statement"].tolist()), None

if RUN_PROMPTING:
    RAW, RES = {}, {}
    for mkey in ["gemma", "mamay"]:
        RAW[mkey] = run_generation(MODELS[mkey], make_jobs(va, STRATS), os.path.join(WORK, f"gen_base_{mkey}"))
        for s in STRATS:
            ans, errs = to_answers(s, RAW[mkey][s], va)
            preds = [vote(a)[0] for a in ans]
            RES[(mkey, s)] = dict(ans=ans, errs=errs, preds=preds, **evaluate(va, preds))
            print(f"{mkey:6s} {s:10s} acc = {RES[(mkey, s)]['acc']:.3f}")
'''),
    opt("prompting: tables", r'''
acc = pd.DataFrame({m: {s: RES[(m, s)]["acc"] for s in STRATS} for m in ["gemma", "mamay"]})
display((acc * 100).round(1))
ax = (acc * 100).plot.bar(figsize=(8, 3.5), ylim=(40, 100), rot=0, title="Validation accuracy by prompting strategy (%)")
for c in ax.containers: ax.bar_label(c, fmt="%.1f", fontsize=7)
plt.tight_layout(); plt.savefig("prompting_acc.png", dpi=150); plt.show()

per_skill = pd.DataFrame({f"{m}/{s}": RES[(m, s)]["per_skill"] for m in ["gemma", "mamay"] for s in STRATS})
per_skill.insert(0, "n", va.groupby("skill").size())
per_skill.to_csv("prompting_per_skill.csv")
show = [c for c in per_skill if c.endswith(("/cot", "/fs_pot", "/fs_pot_sc"))]
display(per_skill[["n"] + show].style.format("{:.2f}", subset=show).background_gradient(cmap="RdYlGn", vmin=0.5, vmax=1, subset=show))

sc_curve = {m: [evaluate(va, [vote(a[:k])[0] for a in RES[(m, "fs_pot_sc")]["ans"]])["acc"] for k in range(1, K_SC + 1)]
            for m in ["gemma", "mamay"]}
sc_df = pd.DataFrame(sc_curve, index=range(1, K_SC + 1))
sc_df.plot(marker="o", figsize=(6, 3), title="fs_pot self-consistency", xlabel="samples", ylabel="val acc"); plt.show()
json.dump({**{f"{m}/{s}": RES[(m, s)]["acc"] for m in ["gemma", "mamay"] for s in STRATS}, "sc_curve": sc_curve},
          open("prompting_results.json", "w"), indent=1)
'''),
    md("### Error analysis (categories; `typical:<id>` = the wrong answer equals one of the dataset's typical errors)"),
    opt("prompting: errors", r'''
for m, s in [("gemma", "cot"), ("mamay", "cot"), ("mamay", "fs_pot"), ("mamay", "fs_pot_sc")]:
    r = RES[(m, s)]
    errs = [e[0] if e else None for e in r["errs"]] if r["errs"] else None
    et = error_table(va, r["preds"], errs)
    et.to_csv(f"errors_{m}_{s}.csv", index=False)
    print(f"\n=== {m} / {s}: {len(et)} errors ===")
    print(et["category"].value_counts().head(8).to_string())
    print("by skill:", et["skill"].value_counts().head(8).to_dict())
et = pd.read_csv("errors_mamay_cot.csv", dtype=str)
display(et.head(8)[["skill", "statement", "gold", "pred", "category"]])
if len(et):  # one wrong reasoning trace (tail only)
    i = va.index[va["id"] == et["id"].iloc[0]][0]
    print(va["statement"][i], "| gold:", et["gold"].iloc[0]); print(RAW["mamay"]["cot"][i][0][-600:])
'''),
    opt("prompting: test submission", r'''
if RUN_PROMPTING and PROMPTING_TEST_SUBMISSION:
    best_p = max(RES, key=lambda k: RES[k]["acc"]); mkey, s = best_p
    jobs = make_jobs(test, [s], prefix="test_")
    if STRATS[s][2] > 1: jobs[0]["n"] = 5
    out = run_generation(MODELS[mkey], jobs, os.path.join(WORK, f"gen_base_{mkey}"))
    save_submission(sample, test, [vote(a)[0] for a in to_answers(s, out["test_" + s], test)[0]], f"submission_prompting_{mkey}_{s}.csv")
'''),
    md(r"""
## 7 · Ablation (bonus): does the synthetic data help?
MamayLM trained with the same recipe on the training part **only** (no synthetic problems); evaluated on the same validation split.
"""),
    opt("ablation", r'''
if RUN_ABLATION:
    SFT_TR, n_tr = write_sft(["train"], "sft_train_only.jsonl")
    AB = os.path.join(WORK, "adapters", "mamay_train_only")
    print(n_tr, "SFT examples (train only)")
    train_models({"mamay_train_only": (MODELS["mamay"], SFT_TR, AB)})
    g_ab = run_generation(MODELS["mamay"], pot_jobs(va, "val_", K_VAL), os.path.join(WORK, "gen_ft_mamay_train_only"), adapter=AB)
    gg, ss, _ = ft_answers(g_ab, va, "val")
    ABL = {"ft_mamay_train_only_greedy": evaluate(va, gg)["acc"],
           "ft_mamay_train_only_sc+greedy": evaluate(va, [vote([a] + b)[0] for a, b in zip(gg, ss)])["acc"]}
    json.dump(ABL, open("ablation_results.json", "w"), indent=1)
    display(pd.DataFrame({"train + synthetic": [VAL["ft_mamay_greedy"]["acc"], VAL["ft_mamay_sc+greedy"]["acc"]],
                          "train only": list(ABL.values())}, index=["greedy", "sc+greedy"]).mul(100).round(2))
'''),
    md("## 8 · Summary for the report"),
    code(r'''
rows = {k: v["acc"] for k, v in VAL.items()}
for f in ["prompting_results.json", "ablation_results.json"]:
    if os.path.exists(f):
        rows.update({("base:" + k if f.startswith("prompting") else k): v for k, v in json.load(open(f)).items() if isinstance(v, float)})
summary = pd.Series(rows).sort_values(ascending=False).mul(100).round(2).to_frame("val acc %")
summary.to_csv("summary_val_acc.csv"); display(summary)
print("teacher:", json.dumps(teacher_stats))
print("failed optional stages:", FAILED_STAGES or "none")
print("submissions:", sorted(f for f in os.listdir(".") if f.startswith("submission_")))
'''),
]
save(CELLS, "hw4_full_pipeline.ipynb")
