"""Shared utilities for UCU AI 2026 HW4: Ukrainian grade-5 math with Gemma-3-4B / MamayLM-4B.

Contents
  * data loading + fixed stratified validation split
  * answer parsing / canonical formatting (integer, decimal with dot, reduced fraction)
  * prompt builders (direct, CoT, program-of-thought, few-shot variants)
  * safe-ish parallel execution of model-written Python code
  * multi-GPU generation orchestrator (one worker process per GPU, see gen_worker.py)
  * voting, evaluation and error analysis helpers
"""
from __future__ import annotations

import contextlib
import glob
import io
import json
import math
import multiprocessing as mp
import os
import random
import re
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction

import pandas as pd

# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
MODELS = {
    # unsloth/gemma-3-4b-it is an ungated mirror with the same weights as google/gemma-3-4b-it
    "gemma": "unsloth/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
}
TEACHER = "Qwen/Qwen3-4B"  # teacher for training data only (never used on test)

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "gen_worker.py")

# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

def find_file(name: str, roots=("/kaggle/input", "/kaggle/working", ".", "..", "data", "../data")) -> str:
    env = os.environ.get("HW4_DATA_DIR")
    if env and os.path.exists(os.path.join(env, name)):
        return os.path.join(env, name)
    for root in roots:
        if not os.path.isdir(root):
            continue
        hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{name} not found (attach the competition data / notebook outputs)")


def load_data():
    train = pd.read_csv(find_file("train.csv"), dtype=str)
    test = pd.read_csv(find_file("test.csv"), dtype=str)
    sample = pd.read_csv(find_file("sample_submission.csv"), dtype=str)
    return train, test, sample


def make_split(train: pd.DataFrame, val_frac: float = 0.2, seed: int = 42):
    """Fixed, stratified-by-skill validation split. Used for ALL comparisons."""
    rng = random.Random(seed)
    val_ids = []
    for _, g in sorted(train.groupby("skill"), key=lambda kv: kv[0]):
        ids = sorted(g["id"].tolist())
        rng.shuffle(ids)
        val_ids += ids[: max(1, round(len(ids) * val_frac))]
    val_ids = set(val_ids)
    tr = train[~train["id"].isin(val_ids)].reset_index(drop=True)
    va = train[train["id"].isin(val_ids)].reset_index(drop=True)
    return tr, va


# --------------------------------------------------------------------------------------
# Answers: parsing and canonical format
# --------------------------------------------------------------------------------------
_DEC_IN_STATEMENT = re.compile(r"\d,\d")
_NUM_RE = re.compile(r"-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def wants_decimal(statement: str) -> bool:
    """Output-format rule observed on train.csv (no exceptions in 1,526 rows):
    a non-integer answer is written as a decimal iff the statement itself contains a
    decimal number (e.g. "8,586 × 1000"); otherwise it is a reduced fraction a/b
    (e.g. "926 : 1000" -> 463/500, fractional part of 29/4 -> 1/4).
    This only chooses how to WRITE the model's value; it never computes it."""
    return bool(_DEC_IN_STATEMENT.search(str(statement)))


def parse_number(s) -> Fraction | None:
    """Parse the first number in a string: '1 220', '17,7', '3/4', '−5' ..."""
    if s is None:
        return None
    s = str(s).replace("−", "-").replace(" ", " ").replace(" ", " ")
    s = s.replace("**", "").replace("$", "")
    s = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "", s)  # thousands separators
    m = _NUM_RE.search(s)
    if not m:
        return None
    tok = m.group().replace(" ", "").replace(",", ".")
    try:
        if "/" in tok:
            a, b = tok.split("/")
            b = Fraction(b)
            return Fraction(a) / b if b != 0 else None
        return Fraction(tok)
    except (ValueError, ZeroDivisionError):
        return None


def to_fraction(v) -> Fraction | None:
    """Convert a Python value produced by model code into an exact Fraction."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, Fraction):
        return v
    if isinstance(v, int):
        return Fraction(v)
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):  # numpy scalars
        try:
            return to_fraction(v.item())
        except Exception:
            pass
    if isinstance(v, float):
        if not math.isfinite(v):
            return None
        return Fraction(repr(round(v, 9)))
    if isinstance(v, str):
        return parse_number(v)
    try:  # Decimal, sympy.Rational, ...
        return Fraction(str(v))
    except Exception:
        try:
            return to_fraction(float(v))
        except Exception:
            return None


def _exact_decimal(fr: Fraction) -> str | None:
    k, f = 0, fr
    while f.denominator != 1 and k < 30:
        f *= 10
        k += 1
    if f.denominator != 1:
        return None
    n = f.numerator
    sign = "-" if n < 0 else ""
    digits = str(abs(n)).rjust(k + 1, "0")
    s = digits[:-k] + "." + digits[-k:] if k else digits
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return sign + s


def format_answer(fr: Fraction | None, statement: str) -> str | None:
    if fr is None:
        return None
    if fr.denominator == 1:
        return str(fr.numerator)
    if wants_decimal(statement):
        s = _exact_decimal(fr)
        if s is None:  # non-terminating: best effort
            s = f"{float(fr):.6f}".rstrip("0").rstrip(".")
        return s
    return f"{fr.numerator}/{fr.denominator}"


def canon_gold(ans: str, statement: str) -> str:
    fr = parse_number(ans)
    return format_answer(fr, statement) if fr is not None else str(ans).strip()


def parse_text_answer(text: str) -> Fraction | None:
    """Answer of a CoT/direct response: number after the last 'Відповідь:', else the last number."""
    if not text:
        return None
    text = text.replace("**", "")
    idx = max(text.rfind("Відповідь"), text.rfind("відповідь"))
    if idx >= 0:
        fr = parse_number(text[idx:])
        if fr is not None:
            return fr
    nums = _NUM_RE.findall(re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "", text))
    return parse_number(nums[-1]) if nums else None


# --------------------------------------------------------------------------------------
# Prompts
# --------------------------------------------------------------------------------------
PROMPT_DIRECT = (
    "Розв'яжи задачу з математики для 5 класу. Не пиши пояснень, дай лише відповідь у форматі "
    "«Відповідь: <число>».\n\nЗадача: {q}"
)
PROMPT_COT = (
    "Розв'яжи задачу з математики для 5 класу. Міркуй крок за кроком і ретельно перевіряй кожне "
    "обчислення. В останньому рядку напиши «Відповідь: <число>» (лише число, без одиниць виміру).\n\n"
    "Задача: {q}"
)
PROMPT_POT = (
    "Розв'яжи задачу з математики для 5 класу, написавши коротку програму на Python.\n"
    "Вимоги:\n"
    "- у коментарях коротко поясни кроки розв'язання;\n"
    "- обчислюй точно: десяткові й звичайні дроби задавай через Fraction "
    "(наприклад, Fraction('12.53'), Fraction(3, 4));\n"
    "- збережи остаточну числову відповідь у змінній answer;\n"
    "- виведи лише код у блоці ```python```.\n\n"
    "Задача: {q}"
)
PROMPTS = {"direct": PROMPT_DIRECT, "cot": PROMPT_COT, "pot": PROMPT_POT}


def user_msg(kind: str, q: str):
    return {"role": "user", "content": PROMPTS[kind].format(q=q)}


def build_messages(kind: str, q: str, shots=()):
    """shots: list of (statement, assistant_solution) pairs -> multi-turn few-shot chat."""
    msgs = []
    for sq, sa in shots:
        msgs += [user_msg(kind, sq), {"role": "assistant", "content": sa}]
    msgs.append(user_msg(kind, q))
    return msgs


def wrap_code(code: str) -> str:
    return "```python\n" + code.strip() + "\n```"


class ShotPool:
    """Few-shot exemplars of the SAME skill, taken only from the training part of the split."""

    def __init__(self, rows, field: str, k: int = 3, seed: int = 0):
        self.by_skill = defaultdict(list)
        for r in rows:  # rows: dicts with skill, statement, <field>
            if r.get(field):
                self.by_skill[r["skill"]].append((r["statement"], r[field]))
        self.k, self.seed = k, seed

    def get(self, skill: str, key: str, exclude_statement: str | None = None):
        pool = [p for p in self.by_skill.get(skill, []) if p[0] != exclude_statement]
        if not pool:
            pool = [p for v in self.by_skill.values() for p in v]
        rng = random.Random(f"{self.seed}-{key}")
        return rng.sample(pool, min(self.k, len(pool)))


# --------------------------------------------------------------------------------------
# Code extraction and execution
# --------------------------------------------------------------------------------------
_CODE_RE = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.S)


def extract_code(text: str) -> str | None:
    if not text:
        return None
    blocks = _CODE_RE.findall(text)
    if blocks:
        with_ans = [b for b in blocks if "answer" in b]
        return (with_ans or blocks)[-1]
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*)$", text, re.S)  # truncated block
    if m:
        return m.group(1)
    if "answer" in text and ("=" in text or "print" in text):
        return text
    return None


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def _init_exec_worker():
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024**3, 2 * 1024**3))
    except Exception:
        pass
    signal.signal(signal.SIGALRM, _alarm)


def _no_input(*a, **k):
    raise RuntimeError("input() is not allowed")


def _exec_one(code: str):
    g = {"__name__": "__main__", "Fraction": Fraction, "math": math, "input": _no_input}
    buf = io.StringIO()
    signal.alarm(3)
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, "<model>", "exec"), g)
        signal.alarm(0)
    except BaseException as e:  # noqa: BLE001 - model code may raise anything
        signal.alarm(0)
        return None, type(e).__name__
    val = g.get("answer", None)
    fr = to_fraction(val)
    if fr is None:  # fall back to the last printed number
        lines = [l for l in buf.getvalue().strip().splitlines() if l.strip()]
        if lines:
            fr = parse_number(lines[-1])
    if fr is None:
        return None, "NoAnswer"
    return str(fr), None


def run_codes(codes, timeout: float = 6.0, procs: int | None = None):
    """Execute model-written programs in a forked process pool. Returns list of
    (fraction_str | None, error | None) aligned with `codes` (None code -> NoCode)."""
    uniq = sorted({c for c in codes if c})
    res = {}
    if uniq:
        ctx = mp.get_context("fork")
        pool = ctx.Pool(procs or max(2, (os.cpu_count() or 2)), initializer=_init_exec_worker,
                        maxtasksperchild=500)
        try:
            futs = {c: pool.apply_async(_exec_one, (c,)) for c in uniq}
            for c, f in futs.items():
                try:
                    res[c] = f.get(timeout=timeout)
                except mp.TimeoutError:
                    res[c] = (None, "Timeout")
                except Exception as e:  # noqa: BLE001
                    res[c] = (None, type(e).__name__)
        finally:
            pool.terminate()
    return [res[c] if c else (None, "NoCode") for c in codes]


# --------------------------------------------------------------------------------------
# Turning raw generations into answers
# --------------------------------------------------------------------------------------

def answers_from_text(outputs, statements):
    """outputs: list[list[str]] (samples per problem) for direct / CoT prompts."""
    return [[format_answer(parse_text_answer(o), q) for o in outs] for outs, q in zip(outputs, statements)]


def answers_from_code(outputs, statements, return_errors: bool = False):
    flat_codes, shape = [], []
    for outs in outputs:
        shape.append(len(outs))
        flat_codes += [extract_code(o) for o in outs]
    flat = run_codes(flat_codes)
    ans, errs, i = [], [], 0
    for n, q in zip(shape, statements):
        chunk = flat[i : i + n]
        i += n
        ans.append([format_answer(Fraction(v), q) if v is not None else None for v, _ in chunk])
        errs.append([e for _, e in chunk])
    return (ans, errs) if return_errors else ans


def vote(answers, weights=None):
    """Majority vote over non-empty answers; ties broken by first occurrence."""
    c, first = Counter(), {}
    for i, a in enumerate(answers):
        if a is None:
            continue
        c[a] += weights[i] if weights else 1
        first.setdefault(a, i)
    if not c:
        return None, 0.0
    best = max(c, key=lambda a: (c[a], -first[a]))
    return best, c[best] / max(1e-9, sum(c.values()))


# --------------------------------------------------------------------------------------
# Evaluation / analysis
# --------------------------------------------------------------------------------------

def evaluate(df: pd.DataFrame, preds, name: str = "") -> dict:
    gold = [canon_gold(a, q) for a, q in zip(df["answer"], df["statement"])]
    ok = [p is not None and p == g for p, g in zip(preds, gold)]
    acc = sum(ok) / len(ok)
    per_skill = pd.Series(ok, index=df["skill"].values).groupby(level=0).mean()
    return {"name": name, "acc": acc, "n": len(ok), "per_skill": per_skill, "ok": ok, "gold": gold}


def error_table(df: pd.DataFrame, preds, errors=None):
    """Error categories + whether the wrong value equals one of the dataset's typical_errors."""
    rows = []
    for i, (p, a, q) in enumerate(zip(preds, df["answer"], df["statement"])):
        g = canon_gold(a, q)
        if p == g:
            continue
        typ = None
        try:
            for te in json.loads(df["typical_errors"].iloc[i] or "[]"):
                if p is not None and canon_gold(str(te.get("value")), q) == p:
                    typ = te.get("id")
        except Exception:
            pass
        cat = "no_answer" if p is None else ("typical:" + typ if typ else "wrong_value")
        if p is None and errors is not None and errors[i]:
            cat = "exec:" + str(errors[i])
        rows.append({"id": df["id"].iloc[i], "skill": df["skill"].iloc[i], "statement": q,
                     "gold": g, "pred": p, "category": cat})
    return pd.DataFrame(rows)


def save_submission(sample: pd.DataFrame, test: pd.DataFrame, preds, path: str):
    m = dict(zip(test["id"], preds))
    sub = sample[["id"]].copy()
    sub["answer"] = [m.get(i) if m.get(i) not in (None, "") else "0" for i in sub["id"]]
    assert len(sub) == len(sample) and sub["id"].is_unique
    sub.to_csv(path, index=False)
    print(f"saved {path}: {len(sub)} rows, {(sub['answer'] == '0').sum()} zeros")
    return sub


# --------------------------------------------------------------------------------------
# Multi-GPU generation orchestrator
# --------------------------------------------------------------------------------------

def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20).stdout
        return max(1, len([l for l in out.splitlines() if l.startswith("GPU")]))
    except Exception:
        return 1


def family_of(model: str) -> str:
    return "qwen" if "qwen" in model.lower() else "gemma"


def run_generation(model: str, jobs, out_dir: str, adapter: str | None = None, backend: str = "auto",
                   gpus: list[int] | None = None, token_budget: int = 24000, max_batch: int = 64,
                   poll: int = 60):
    """Generate for many prompt-sets with ONE model load per GPU.

    jobs: list of dicts {tag, prompts: list[messages], n, temperature, max_new_tokens}
    Returns {tag: list[list[str]]} (n outputs per prompt). Results are cached in out_dir/<tag>.json,
    so re-running a notebook cell (or a crashed session with persisted outputs) resumes cheaply."""
    os.makedirs(out_dir, exist_ok=True)
    results, todo = {}, []
    for job in jobs:
        cache = os.path.join(out_dir, f"{job['tag']}.json")
        if os.path.exists(cache):
            results[job["tag"]] = json.load(open(cache))
            print(f"[cache] {job['tag']}")
        else:
            todo.append(job)
    if not todo:
        return results

    gpus = gpus if gpus is not None else list(range(gpu_count()))
    G = len(gpus)
    import hashlib

    key = json.dumps([model, adapter, [j["tag"] for j in todo], gpus])
    run_id = "run_" + hashlib.md5(key.encode()).hexdigest()[:10]  # deterministic -> worker can resume
    procs, outs, logs = [], [], []
    for gi, g in enumerate(gpus):
        req_path = os.path.join(out_dir, f"{run_id}_req{gi}.jsonl")
        out_path = os.path.join(out_dir, f"{run_id}_out{gi}.jsonl")
        log_path = os.path.join(out_dir, f"{run_id}_log{gi}.txt")
        with open(req_path, "w") as f:
            for job in todo:
                for idx, msgs in enumerate(job["prompts"]):
                    if idx % G == gi:
                        f.write(json.dumps({"tag": job["tag"], "idx": idx, "messages": msgs, "n": job.get("n", 1),
                                            "temperature": job.get("temperature", 0.0),
                                            "max_new_tokens": job.get("max_new_tokens", 512)},
                                           ensure_ascii=False) + "\n")
        cmd = [sys.executable, WORKER, "--requests", req_path, "--out", out_path, "--model", model,
               "--family", family_of(model), "--backend", backend, "--token_budget", str(token_budget),
               "--max_batch", str(max_batch)]
        if adapter:
            cmd += ["--adapter", adapter]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), PYTHONUNBUFFERED="1",
                   TOKENIZERS_PARALLELISM="false")
        procs.append(subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env=env))
        outs.append(out_path)
        logs.append(log_path)
    total = sum(len(j["prompts"]) for j in todo)
    print(f"generation: {model} adapter={adapter} | {len(todo)} jobs, {total} prompts on GPUs {gpus}")
    t0 = time.time()
    while any(p.poll() is None for p in procs):
        time.sleep(poll)
        done = sum(sum(1 for _ in open(o)) if os.path.exists(o) else 0 for o in outs)
        last = []
        for lp in logs:
            try:
                ls = [l for l in open(lp, errors="ignore").read().splitlines() if l.strip()]
                last.append(ls[-1][-120:] if ls else "")
            except Exception:
                last.append("")
        print(f"  {time.time() - t0:6.0f}s  {done}/{total} prompts | " + " || ".join(last), flush=True)
    for p, lp in zip(procs, logs):
        if p.returncode != 0:
            print(open(lp, errors="ignore").read()[-5000:])
            raise RuntimeError(f"generation worker failed (log: {lp})")
    merged = {j["tag"]: [None] * len(j["prompts"]) for j in todo}
    for o in outs:
        for line in open(o):
            d = json.loads(line)
            merged[d["tag"]][d["idx"]] = d["outputs"]
    for tag, lst in merged.items():
        missing = sum(x is None for x in lst)
        assert missing == 0, f"{tag}: {missing} prompts missing"
        json.dump(lst, open(os.path.join(out_dir, f"{tag}.json"), "w"), ensure_ascii=False)
        empty = sum(1 for x in lst for s in x if not s.strip())
        n_out = sum(len(x) for x in lst)
        print(f"  {tag}: {n_out} outputs, empty={empty} ({empty / max(1, n_out):.1%})")
        if empty / max(1, n_out) > 0.05:
            print("  WARNING: many empty outputs -> possible float16 overflow, inspect samples!")
        results[tag] = lst
    print(f"generation finished in {(time.time() - t0) / 60:.1f} min")
    return results


def load_partial_generation(out_dir: str, jobs):
    """Read what an interrupted run_generation() left in out_dir: finished <tag>.json caches, otherwise the
    worker's partial run_*_out*.jsonl. Missing prompts get [] (no outputs). Returns None if nothing is there."""
    import glob

    res, found = {}, False
    for job in jobs:
        n, cache = len(job["prompts"]), os.path.join(out_dir, f"{job['tag']}.json")
        if os.path.exists(cache):
            res[job["tag"]], found = json.load(open(cache)), True
            continue
        lst = [[] for _ in range(n)]
        for o in glob.glob(os.path.join(out_dir, "run_*_out*.jsonl")):
            for line in open(o, errors="ignore"):
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:  # the last line of a killed run may be cut off
                    continue
                if d.get("tag") == job["tag"] and d["idx"] < n:
                    lst[d["idx"]] = d["outputs"]
        done = sum(1 for x in lst if x)
        found |= done > 0
        print(f"[partial] {job['tag']}: {done}/{n} prompts")
        res[job["tag"]] = lst
    return res if found else None
