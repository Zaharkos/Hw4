"""Generation worker: one process per GPU (launched by hw4_utils.run_generation).

Reads a jsonl of requests {tag, idx, messages, n, temperature, max_new_tokens}, generates with
batched HF `generate` and appends {tag, idx, outputs} to --out (resumable).

Backends
  unsloth : Unsloth FastModel (handles Gemma-3 float16 overflow on T4; fast) -- default for Gemma
  hf      : plain transformers. Qwen -> fp16; Gemma -> 4-bit weights with float32 compute (safe fallback)
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict


def render(messages, family, tok):
    if family == "gemma":  # identical to the official Gemma-3 chat template (text only)
        s = "<bos>"
        for m in messages:
            role = "model" if m["role"] == "assistant" else "user"
            s += f"<start_of_turn>{role}\n{m['content'].strip()}<end_of_turn>\n"
        return s + "<start_of_turn>model\n"
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load(args):
    import torch

    token = os.environ.get("HF_TOKEN") or None
    name = args.adapter or args.model
    if args.backend in ("auto", "unsloth") and args.family == "gemma":
        try:
            from unsloth import FastModel

            model, tok = FastModel.from_pretrained(model_name=name, max_seq_length=args.max_seq_len,
                                                   load_in_4bit=False, full_finetuning=False, token=token)
            FastModel.for_inference(model)
            return model, getattr(tok, "tokenizer", tok), "unsloth"
        except Exception as e:  # noqa: BLE001
            if args.backend == "unsloth":
                raise
            print("Unsloth load failed, falling back to transformers:", repr(e), flush=True)
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(args.model, token=token)
    if args.family == "qwen":
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16, device_map="cuda:0",
                                                     token=token)
    else:
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float32)
        model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=q, torch_dtype=torch.float32,
                                                     device_map="cuda:0", token=token)
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    return model, tok, "hf"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--family", default="gemma")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--max_seq_len", type=int, default=4096)
    ap.add_argument("--token_budget", type=int, default=24000)
    ap.add_argument("--max_batch", type=int, default=64)
    args = ap.parse_args()

    reqs = [json.loads(l) for l in open(args.requests)]
    done = set()
    if os.path.exists(args.out):
        for l in open(args.out):
            try:
                d = json.loads(l)
                done.add((d["tag"], d["idx"]))
            except Exception:
                pass
    reqs = [r for r in reqs if (r["tag"], r["idx"]) not in done]
    print(f"{len(reqs)} requests to do ({len(done)} already done)", flush=True)
    if not reqs:
        return

    import torch

    model, tok, backend = load(args)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    stop = [tok.eos_token_id]
    for t in ("<end_of_turn>", "<|im_end|>", "<eos>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i >= 0 and i != tok.unk_token_id and i not in stop:
            stop.append(i)
    print(f"backend={backend} stop={stop}", flush=True)

    texts = [render(r["messages"], args.family, tok) for r in reqs]
    lens = [len(tok(t, add_special_tokens=False).input_ids) for t in texts]
    # units: (request index, sample index); grouped by sampling config
    groups = defaultdict(list)
    for i, r in enumerate(reqs):
        for _ in range(r["n"]):
            groups[(float(r["temperature"]), int(r["max_new_tokens"]))].append(i)
    outputs = defaultdict(list)
    fout = open(args.out, "a")
    n_units = sum(len(v) for v in groups.values())
    n_done, t0 = 0, time.time()

    for (temp, max_new), units in groups.items():
        units.sort(key=lambda i: -lens[i])
        pos = 0
        bs_cap = args.max_batch
        while pos < len(units):
            plen = lens[units[pos]]
            bs = max(1, min(bs_cap, args.token_budget // (plen + max_new)))
            batch = units[pos : pos + bs]
            enc = tok([texts[i] for i in batch], return_tensors="pt", padding=True,
                      add_special_tokens=False).to("cuda")
            gen_kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id, eos_token_id=stop)
            if temp > 0:
                gen_kw.update(do_sample=True, temperature=temp, top_p=0.95, top_k=64)
            else:
                gen_kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            try:
                with torch.inference_mode():
                    out = model.generate(**enc, **gen_kw)
            except torch.cuda.OutOfMemoryError:
                del enc
                torch.cuda.empty_cache()
                bs_cap = max(1, bs // 2)
                print(f"OOM at batch {bs}, retry with {bs_cap}", flush=True)
                continue
            dec = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for i, d in zip(batch, dec):
                d = d.replace("<think>", "").replace("</think>", "").strip()
                outputs[i].append(d)
                if len(outputs[i]) == reqs[i]["n"]:
                    fout.write(json.dumps({"tag": reqs[i]["tag"], "idx": reqs[i]["idx"], "outputs": outputs[i]},
                                          ensure_ascii=False) + "\n")
            fout.flush()
            pos += len(batch)
            n_done += len(batch)
            if n_done == len(batch):
                print("SAMPLE OUTPUT:", repr(dec[0][:300]), flush=True)
            el = time.time() - t0
            print(f"{n_done}/{n_units} gens, bs={len(batch)}, {el / 60:.1f} min, "
                  f"eta {el / n_done * (n_units - n_done) / 60:.1f} min", flush=True)
    fout.close()


if __name__ == "__main__":
    sys.exit(main())
