"""LoRA SFT of Gemma-3-4B / MamayLM-4B on verified program-of-thought solutions (Unsloth + TRL).

python train_sft.py --base INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 --data sft.jsonl --out adapters/mamay
Exit code 3 = CUDA OOM (the notebook then retries with a smaller micro-batch).
"""
import argparse
import inspect
import json
import os
import random
import sys
import time


def render_user(messages):
    s = ""
    for m in messages:
        role = "model" if m["role"] == "assistant" else "user"
        s += f"<start_of_turn>{role}\n{m['content'].strip()}<end_of_turn>\n"
    return s + "<start_of_turn>model\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--ga", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=768)
    ap.add_argument("--max_examples", type=int, default=0)
    ap.add_argument("--load_4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    from unsloth import FastModel, is_bfloat16_supported  # import unsloth before trl/transformers
    from unsloth.chat_templates import train_on_responses_only
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    rows = [json.loads(l) for l in open(args.data)]
    random.Random(args.seed).shuffle(rows)
    if args.max_examples:
        rows = rows[: args.max_examples]
    # chat text WITHOUT <bos>: the tokenizer adds it (avoids a double BOS)
    texts = [render_user(r["messages"][:-1]) + r["messages"][-1]["content"].strip() + "<end_of_turn>\n" for r in rows]
    print(f"{len(texts)} training examples; example:\n{texts[0]}", flush=True)

    model, tok = FastModel.from_pretrained(model_name=args.base, max_seq_length=args.max_len,
                                           load_in_4bit=args.load_4bit, full_finetuning=False,
                                           token=os.environ.get("HF_TOKEN") or None)
    model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
                                     finetune_attention_modules=True, finetune_mlp_modules=True, r=args.r,
                                     lora_alpha=args.alpha, lora_dropout=0, bias="none", random_state=args.seed)
    ds = Dataset.from_dict({"text": texts})
    bf16 = is_bfloat16_supported()
    cfg_kw = dict(dataset_text_field="text", per_device_train_batch_size=args.bs,
                  gradient_accumulation_steps=args.ga, warmup_ratio=0.03, num_train_epochs=args.epochs,
                  learning_rate=args.lr, logging_steps=10, optim="adamw_8bit", weight_decay=0.01,
                  lr_scheduler_type="cosine", seed=args.seed, output_dir=os.path.join(args.out, "ckpt"),
                  report_to="none", save_strategy="no", fp16=not bf16, bf16=bf16, max_seq_length=args.max_len,
                  max_length=args.max_len, dataset_num_proc=1, packing=False)
    fields = set(getattr(SFTConfig, "__dataclass_fields__", {}))
    cfg = SFTConfig(**{k: v for k, v in cfg_kw.items() if k in fields})
    try:
        trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds, args=cfg)
    except TypeError:
        trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, args=cfg)
    # loss only on the model's answer (the program), not on the prompt
    trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n",
                                      response_part="<start_of_turn>model\n")
    t0 = time.time()
    try:
        stats = trainer.train()
    except torch.cuda.OutOfMemoryError as e:
        print("OOM:", e, flush=True)
        sys.exit(3)
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    info = {"base": args.base, "n_examples": len(texts), "minutes": (time.time() - t0) / 60,
            "args": vars(args), "train_loss": getattr(stats, "training_loss", None),
            "log_history": trainer.state.log_history}
    json.dump(info, open(os.path.join(args.out, "train_info.json"), "w"), indent=1)
    print(f"done in {info['minutes']:.1f} min, loss={info['train_loss']}", flush=True)


if __name__ == "__main__":
    main()
