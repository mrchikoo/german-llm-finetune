# Deployment (nothing here has been deployed)

The service is a CPU container. Default backend = TF-IDF+LR (≈ms latency, ~100 MB image). An LLM backend (`hf`/`mlx`) is optional; if it fails to load, `/health` reports `degraded` and `/classify` falls back to TF-IDF.

## Local
```bash
python -m src.baseline_tfidf                     # creates models/tfidf_lr.joblib
uvicorn app.main:app --port 7860
curl -s localhost:7860/classify -H 'content-type: application/json' \
  -d '{"text":"Guten Tag, meine Rechnung 4711 ist falsch. Bitte dringend heute melden."}'
```

## Docker
```bash
docker build -t ticket-classifier .
docker run --rm -p 7860:7860 ticket-classifier
```

## Hugging Face Space (Docker SDK, free CPU)
Fastest: `HF_USER=<you> scripts/deploy_space.sh` (needs `huggingface-cli login`; asks to confirm before pushing). The README front matter already contains the Space config. Manual steps:
1. Create a Space with SDK = Docker. 2. Push this repo; the Space's `README.md` needs this front matter (put it at the top of the README in the Space repo):
```
---
title: German Ticket Classifier
sdk: docker
app_port: 7860
---
```
3. The Space builds the Dockerfile; no secrets needed for the TF-IDF backend.

## Render / Fly.io
Render: New Web Service -> Docker -> point at the repo, port 7860, health check `/health`. Fly: `fly launch --dockerfile Dockerfile --internal-port 7860`.

## Serving the fine-tuned LoRA model (optional)
Copy `adapters/qlora` (Colab output) next to the app and run with env
`CLASSIFIER_BACKEND=hf MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct ADAPTER_PATH=adapters/qlora` (install `requirements-gpu.txt` minus bitsandbytes). On free CPU instances a 1.5B fp32 model needs ~6 GB RAM and several seconds per request, so a free Space will likely not fit it; use the TF-IDF backend there, or a GPU Space. On a Mac: `CLASSIFIER_BACKEND=mlx MODEL_ID=mlx-community/Qwen2.5-1.5B-Instruct-4bit ADAPTER_PATH=adapters/mlx`.
Note: the hosted model must keep the same `SYSTEM_PROMPT` (it is in `src/common.py`, shared by training and serving).
