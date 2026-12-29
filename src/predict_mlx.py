"""Run an MLX model (optionally + LoRA adapter) over the test set -> results/preds_<name>.jsonl.

    python -m src.predict_mlx --model mlx-community/Qwen2.5-1.5B-Instruct-4bit --name base_zeroshot
    python -m src.predict_mlx --model ... --few-shot 6 --name base_fewshot
    python -m src.predict_mlx --model ... --adapter adapters/mlx --name lora_ft
Greedy decoding. Few-shot examples are taken from train.jsonl (fixed seed), one per category first.
"""
import argparse
import json
import random
import time

from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

from src.common import CATEGORIES, ROOT, load_jsonl, messages, parse_prediction


def pick_few_shot(train, k):
    rng = random.Random(0)
    shots = [rng.choice([e for e in train if e["kategorie"] == c]) for c in CATEGORIES][:k]
    while len(shots) < k:
        shots.append(rng.choice(train))
    rng.shuffle(shots)
    return shots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--name", required=True)
    ap.add_argument("--few-shot", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=110)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    model, tok = load(a.model, adapter_path=a.adapter)
    rows = load_jsonl(ROOT / f"data/{a.split}.jsonl")[: a.limit]
    shots = pick_few_shot(load_jsonl(ROOT / "data/train.jsonl"), a.few_shot) if a.few_shot else None
    sampler = make_sampler(temp=0.0)
    out_path = ROOT / "results" / f"preds_{a.name}.jsonl"
    t0 = time.time()
    with open(out_path, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            prompt = tok.apply_chat_template(messages(r["text"], shots), add_generation_prompt=True, tokenize=False)
            raw = generate(model, tok, prompt=prompt, max_tokens=a.max_tokens, sampler=sampler)
            p = parse_prediction(raw)
            f.write(json.dumps({"id": r["id"], **p, "raw": raw}, ensure_ascii=False) + "\n")
            if i % 25 == 0:
                print(f"{i}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
    print(f"done {len(rows)} in {time.time()-t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main()
