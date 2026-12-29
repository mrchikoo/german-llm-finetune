"""Pluggable classification backends.

  tfidf (default): scikit-learn TF-IDF + LR, CPU-only, ms latency. Summary is extractive (first sentence).
  hf             : transformers (+ optional PEFT LoRA adapter) - CPU or GPU. Full generative output.
  mlx            : mlx-lm (+ adapter) on Apple Silicon.
If the requested LLM backend fails to load or to parse an answer, requests fall back to tfidf (fallback_used=true).
"""
import os
import re
import time
from pathlib import Path

from src.common import ROOT, messages, parse_prediction


def first_sentence(text: str) -> str:
    body = [l for l in text.splitlines() if l.strip()]
    # drop greeting/closing-ish short lines
    body = [l for l in body if len(l.split()) > 4] or body
    s = re.split(r"(?<=[.!?])\s+", body[0].strip())[0] if body else text.strip()
    return s[:300]


class TfidfBackend:
    name = "tfidf"

    def __init__(self, path=None):
        import joblib
        path = Path(path or os.getenv("TFIDF_PATH", ROOT / "models/tfidf_lr.joblib"))
        self.models = joblib.load(path)

    def classify(self, text):
        return {"kategorie": str(self.models["kategorie"].predict([text])[0]),
                "dringlichkeit": str(self.models["dringlichkeit"].predict([text])[0]),
                "zusammenfassung": first_sentence(text), "summary_method": "extractive"}


class HFBackend:
    name = "hf"

    def __init__(self, model_id, adapter=None):
        from src.predict_hf import load_model
        self.model, self.tok = load_model(model_id, adapter, quant=os.getenv("HF_QUANT", "0") == "1")

    def classify(self, text):
        from src.predict_hf import generate_batch
        p = parse_prediction(generate_batch(self.model, self.tok, [text])[0])
        if not (p["kategorie"] and p["dringlichkeit"]):
            raise ValueError("unparseable model output")
        return {**p, "summary_method": "generated"}


class MLXBackend:
    name = "mlx"

    def __init__(self, model_id, adapter=None):
        from mlx_lm import load
        self.model, self.tok = load(model_id, adapter_path=adapter)

    def classify(self, text):
        from mlx_lm import generate
        prompt = self.tok.apply_chat_template(messages(text), add_generation_prompt=True, tokenize=False)
        p = parse_prediction(generate(self.model, self.tok, prompt=prompt, max_tokens=110))
        if not (p["kategorie"] and p["dringlichkeit"]):
            raise ValueError("unparseable model output")
        return {**p, "summary_method": "generated"}


class Classifier:
    def __init__(self):
        self.requested = os.getenv("CLASSIFIER_BACKEND", "tfidf").lower()
        self.fallback = TfidfBackend()
        self.primary, self.detail = None, None
        if self.requested != "tfidf":
            try:
                cls = {"hf": HFBackend, "mlx": MLXBackend}[self.requested]
                self.primary = cls(os.environ["MODEL_ID"], os.getenv("ADAPTER_PATH") or None)
            except Exception as e:  # noqa: BLE001 - degrade gracefully, report in /health
                self.detail = f"{type(e).__name__}: {e}"

    @property
    def active(self):
        return self.primary or self.fallback

    def classify(self, text):
        t0 = time.perf_counter()
        used_fallback = self.requested != "tfidf" and self.primary is None
        backend = self.active
        try:
            res = backend.classify(text)
        except Exception:  # noqa: BLE001
            backend, used_fallback = self.fallback, True
            res = backend.classify(text)
        return {**res, "backend": backend.name, "fallback_used": used_fallback,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}
