"""HF transformers/PEFT inference over the test set -> results/preds_<name>.jsonl (Colab/GPU path).

    python -m src.predict_hf --model-id meta-llama/Llama-3.2-3B-Instruct --name llama3b_zeroshot
    python -m src.predict_hf --model-id ... --few-shot 7 --name llama3b_fewshot7
    python -m src.predict_hf --model-id ... --adapter adapters/qlora --name llama3b_qlora
"""
import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.common import ROOT, load_jsonl, messages, parse_prediction
from src.predict_mlx import pick_few_shot


def load_model(model_id, adapter=None, quant=True):
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {}
    if quant and cuda:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=torch.float16)
        kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16 if cuda else torch.float32, **kw)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    if not (quant and cuda):
        model.to("cuda" if cuda else "cpu")
    return model.eval(), tok


@torch.no_grad()
def generate_batch(model, tok, texts, shots=None, max_new_tokens=110):
    prompts = [tok.apply_chat_template(messages(t, shots), add_generation_prompt=True, tokenize=False) for t in texts]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--name", required=True)
    ap.add_argument("--few-shot", type=int, default=0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--no-quant", action="store_true")
    a = ap.parse_args()
    model, tok = load_model(a.model_id, a.adapter, quant=not a.no_quant)
    rows = load_jsonl(ROOT / "data/test.jsonl")[: a.limit]
    shots = pick_few_shot(load_jsonl(ROOT / "data/train.jsonl"), a.few_shot) if a.few_shot else None
    t0 = time.time()
    with open(ROOT / "results" / f"preds_{a.name}.jsonl", "w", encoding="utf-8") as f:
        for i in range(0, len(rows), a.batch_size):
            chunk = rows[i:i + a.batch_size]
            for r, raw in zip(chunk, generate_batch(model, tok, [r["text"] for r in chunk], shots)):
                f.write(json.dumps({"id": r["id"], **parse_prediction(raw), "raw": raw}, ensure_ascii=False) + "\n")
            print(f"{min(i + a.batch_size, len(rows))}/{len(rows)} {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
