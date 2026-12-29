"""PEFT LoRA / QLoRA fine-tuning with plain transformers + peft (+ bitsandbytes on CUDA).

    python -m src.train_qlora --config configs/qlora_t4.yaml                  # Colab/Kaggle T4
    python -m src.train_qlora --config configs/qlora_t4.yaml --no-quant --model-id Qwen/Qwen2.5-0.5B-Instruct --max-steps 3 --limit 32   # CPU/MPS smoke test
Loss is computed on the assistant JSON only (prompt tokens masked with -100). Test split is never read.
"""
import argparse
import torch
import yaml
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments, set_seed)

from src.common import ROOT, load_jsonl, messages, target_json


def encode(tok, ex, max_len):
    prompt = tok.apply_chat_template(messages(ex["text"]), add_generation_prompt=True, tokenize=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(target_json(ex) + (tok.eos_token or ""), add_special_tokens=False)["input_ids"]
    ids = (p_ids + t_ids)[:max_len]
    labels = ([-100] * len(p_ids) + t_ids)[:max_len]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/qlora_t4.yaml")
    ap.add_argument("--model-id")
    ap.add_argument("--no-quant", action="store_true")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--limit", type=int, help="use only first N train examples (smoke test)")
    ap.add_argument("--output-dir")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--grad-accum", type=int)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / a.config if not a.config.startswith("/") else a.config))
    if a.model_id: cfg["model_id"] = a.model_id
    if a.no_quant: cfg["quantize_4bit"] = False
    if a.max_steps: cfg["max_steps"] = a.max_steps
    if a.output_dir: cfg["output_dir"] = a.output_dir
    if a.batch_size: cfg["per_device_batch_size"] = a.batch_size
    if a.grad_accum: cfg["grad_accum"] = a.grad_accum
    set_seed(cfg["seed"])
    cuda = torch.cuda.is_available()
    print(f"cuda={cuda} model={cfg['model_id']} 4bit={cfg['quantize_4bit']}")

    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if cfg["quantize_4bit"]:
        assert cuda, "4-bit bitsandbytes needs a CUDA GPU; use --no-quant elsewhere"
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.float16)
        kw["device_map"] = {"": 0}
    dtype = torch.float16 if cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], dtype=dtype, **kw)
    if cfg["quantize_4bit"]:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
                                             target_modules=cfg["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    rows = load_jsonl(ROOT / "data/train.jsonl")[: a.limit]
    val = load_jsonl(ROOT / "data/val.jsonl")[: (a.limit and max(a.limit // 4, 4))]
    train_ds = [encode(tok, e, cfg["max_seq_length"]) for e in rows]
    val_ds = [encode(tok, e, cfg["max_seq_length"]) for e in val]

    # transformers 5 replaced warmup_ratio by a float warmup_steps (<1 = ratio); support both
    warmup = ({"warmup_ratio": cfg["warmup_ratio"]} if "warmup_ratio" in TrainingArguments.__dataclass_fields__
              else {"warmup_steps": cfg["warmup_ratio"]})
    args = TrainingArguments(
        output_dir=str(ROOT / cfg["output_dir"] / "ckpt"), num_train_epochs=cfg["epochs"], max_steps=cfg["max_steps"],
        per_device_train_batch_size=cfg["per_device_batch_size"], per_device_eval_batch_size=cfg["per_device_batch_size"],
        gradient_accumulation_steps=cfg["grad_accum"], learning_rate=cfg["learning_rate"], **warmup,
        lr_scheduler_type="cosine", logging_steps=10, eval_strategy="epoch" if cfg["max_steps"] < 0 else "no", save_strategy="no",
        fp16=cuda, gradient_checkpointing=cuda, optim="paged_adamw_8bit" if cuda else "adamw_torch",
        report_to="none", seed=cfg["seed"], use_cpu=not (cuda or torch.backends.mps.is_available()))
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
    trainer.train()
    out = ROOT / cfg["output_dir"]
    model.save_pretrained(out)
    tok.save_pretrained(out)
    print("adapter saved to", out)


if __name__ == "__main__":
    main()
