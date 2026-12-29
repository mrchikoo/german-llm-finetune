"""Write data/mlx/{train,valid}.jsonl in chat format for mlx_lm.lora (test is never written)."""
import json
from src.common import ROOT, load_jsonl, messages, target_json

out = ROOT / "data/mlx"
out.mkdir(exist_ok=True)
for src, dst in (("train", "train"), ("val", "valid")):
    with open(out / f"{dst}.jsonl", "w", encoding="utf-8") as f:
        for ex in load_jsonl(ROOT / f"data/{src}.jsonl"):
            m = messages(ex["text"]) + [{"role": "assistant", "content": target_json(ex)}]
            f.write(json.dumps({"messages": m}, ensure_ascii=False) + "\n")
print("wrote", out)
