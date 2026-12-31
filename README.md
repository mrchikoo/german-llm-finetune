---
title: German Ticket Triage
emoji: 🎫
sdk: docker
app_port: 7860
pinned: false
short_description: LoRA fine-tune vs baselines for German support tickets (demo serves TF-IDF baseline)
---

# German support-ticket triage with a LoRA-fine-tuned LLM

Fine-tune a small open-weight LLM (LoRA on a 4-bit base, i.e. QLoRA-style) to turn a German customer-support ticket into
`{"kategorie": ..., "dringlichkeit": ..., "zusammenfassung": ...}`, then compare it honestly against prompting the same base model and a TF-IDF + logistic-regression baseline, and serve it behind a FastAPI app.

> **Read this first (honesty box).**
> * The data is **100 % synthetic** (generated from hand-written templates, see [docs/DATA_CARD.md](docs/DATA_CARD.md)). Absolute numbers do **not** transfer to real tickets.
> * Every number in the tables below was computed by the scripts in this repo on the 252-ticket held-out test set, from the **local Apple-Silicon (MLX) run** with **Qwen2.5-1.5B-Instruct (4-bit)**. One training run, one seed, no tuning on test.
> * The **full QLoRA run on a free T4 (Llama 3.2 3B) has NOT been executed** - this machine has no CUDA GPU. The script/notebook exist and the PEFT code path was smoke-tested for 3 steps on a tiny model (CPU/MPS, no 4-bit); the 4-bit/CUDA parts are untested. That column is intentionally empty.

## 1. Problem and task choice
Support teams triage incoming tickets by *topic* (who handles it), *urgency* (what is handled first) and need a one-line summary for the agent. I chose **category + urgency + one-sentence summary** because it is (a) a realistic, easily explained German NLP task, (b) has crisp labels so a classification report is meaningful, (c) gives the LLM a structured-output job where fine-tuning plausibly beats prompting, and (d) the summary part shows that generation, not only classification, is learned. It is also cheap enough to train on a laptop/free GPU.

## 2. Data (details: [docs/DATA_CARD.md](docs/DATA_CARD.md))
Synthetic, 7 categories (Rechnung, Technik, Lieferung, Retoure, Vertrag, Konto, Produktberatung) x 3 urgency levels. 1400 train / 100 val / **252 test**. The test set is **template-disjoint**: its core sentences, most greetings/closings and urgency cues never appear in train/val (enforced by `tests/test_core.py`), so it measures robustness to unseen wording. I did not find/adopt a suitable open German ticket dataset (not a deep licence review).

## 3. Method
| | |
|---|---|
| Base model (run here) | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` (Apache-2.0, ungated) |
| Adaptation | LoRA rank 16, scale 20, dropout 0.05, last 16 layers, 10.6 M trainable params (0.68 %) on the frozen 4-bit base |
| Training | MLX-LM, 400 iterations x batch 4 (~1.1 epochs), lr 1e-4, loss on the assistant JSON only (prompt masked), roughly 30 min on a 16 GB Apple-Silicon Mac |
| Inference | greedy, same system prompt for every method; JSON parsed strictly - unparseable/unknown labels count as errors |
| Full run (not executed) | `src/train_qlora.py` + `configs/qlora_t4.yaml`: HF transformers + PEFT + bitsandbytes NF4, Llama 3.2 3B, fp16 on a T4; `notebooks/colab_qlora.ipynb` |

Compared systems: **zero-shot** and **7-shot** prompting of the same base model; **TF-IDF (word 1-2gram + char 2-5gram) + logistic regression** (trained on train+val; classification only); **LoRA fine-tuned** model.

## 4. Results (test set, n = 252, MLX run on a Mac)
| System | Kategorie acc | Kategorie macro-F1 | Kategorie weighted-F1 | Dringlichkeit acc | Dringlichkeit macro-F1 | Dringlichkeit weighted-F1 | Summary ROUGE-L (F) |
|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 0.631 | 0.613 | 0.619 | 0.456 | 0.376 | 0.377 | n/a |
| Qwen2.5-1.5B zero-shot | 0.567 | 0.578 | 0.574 | 0.639 | 0.623 | 0.617 | 0.160 |
| Qwen2.5-1.5B 7-shot | 0.734 | 0.739 | 0.737 | 0.583 | 0.501 | 0.490 | 0.320 |
| **Qwen2.5-1.5B + LoRA (this repo, MLX)** | **0.877** | **0.875** | **0.873** | **0.694** | **0.664** | **0.660** | **0.406** |
| Llama 3.2 3B + QLoRA (Colab T4) | *not run* | | | | | | |

Invalid/unparseable outputs: 0.8 % zero-shot, 0 % for the others. Full per-class precision/recall/F1 (macro + weighted), all runs: [results/results.md](results/results.md), raw numbers [results/metrics.json](results/metrics.json), predictions `results/preds_*.jsonl`, confusion matrices `results/confusion_*.png`.
With n = 252 a 95 % binomial interval on accuracy is roughly ±4 pp (category) and ±6 pp (urgency); differences of a few points between systems (e.g. LoRA vs zero-shot on urgency: 0.694 vs 0.639) are **not** significant, differences like 0.877 vs 0.734 on category probably are. No repeated seeds were run.
ROUGE-L here is a crude whitespace-token LCS F-score against *one* template-written reference; treat it as a sanity signal, not summary quality.

### What the numbers actually say
* **Fine-tuning helped most on category** (+14 pp accuracy over few-shot, +25 pp over TF-IDF). All remaining errors come from two unseen test templates (Technik "WLAN/Passwort" -> Konto, 13 cases; Retoure "Widerruf" -> Vertrag, 13 cases): the model learned the training phrasing and partly keyword associations, and does not fully generalise to novel wording. Per-class F1 for Rechnung and Produktberatung is 1.0, for Technik/Retoure 0.77/0.78.
* **Urgency is much weaker** and fine-tuning is only marginally better than zero-shot: recall for `niedrig` is 0.31 (precision 1.0) - the model rarely recognises *unseen* "no hurry" phrasings and over-predicts mittel/hoch. Urgency labels were assigned by cue sentences, so this is a cue-generalisation test; the fine-tuned model has memorised the training cue phrases more than the concept.
* **TF-IDF is a fair baseline, not a straw man**, and on this template-disjoint split it is weak because the vocabulary of unseen templates differs (it would look far better on a random split - which is exactly why I did not use one).
* Validation loss reached ~0.000 within 400 iterations: val shares templates with train, so it says nothing about generalisation. Only the test set does.

## 5. Limitations
* Synthetic, template-based, LLM-authored data; limited diversity (70 core sentences), no human-labelled noise, German written by an LLM and only checked by script/me, not by a native-speaker reviewer.
* Single run, single seed, small test set; no hyper-parameter search; the MLX run uses a smaller model than the Colab target.
* Summary quality only measured by ROUGE-L against one reference; the TF-IDF API fallback returns an *extractive* first sentence (flagged `summary_method: extractive`).
* Not evaluated: real tickets, long/multi-topic tickets, other languages, latency/throughput of the LLM backend, calibration, PII handling. Do not use for real triage without a human-labelled evaluation.

## 6. Reproduce
```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt   # Apple Silicon / Python 3.10 used here
python data/generate_dataset.py            # deterministic (seed 1234) -> data/{train,val,test}.jsonl
python -m src.baseline_tfidf               # TF-IDF + LR baseline, also writes models/tfidf_lr.joblib (API fallback)
M=mlx-community/Qwen2.5-1.5B-Instruct-4bit
python -m src.predict_mlx --model $M --name qwen1.5b_zeroshot                 # ~4 min
python -m src.predict_mlx --model $M --few-shot 7 --name qwen1.5b_fewshot7    # ~9 min
python -m src.prepare_mlx_data && python -m mlx_lm lora --config configs/mlx_lora.yaml   # ~30 min, writes adapters/mlx
python -m src.predict_mlx --model $M --adapter adapters/mlx --name qwen1.5b_lora_mlx     # ~5 min
python -m src.evaluate                     # -> results/{metrics.json,results.md,confusion_*.png}
pytest -q                                  # 14 tests
```
**Full QLoRA run (you must do this; free T4):** open `notebooks/colab_qlora.ipynb` in Colab (GPU runtime), set the repo URL, add an `HF_TOKEN` secret (Llama 3.2 is gated; or set `MODEL_ID` to `Qwen/Qwen2.5-1.5B-Instruct`), run all cells; it trains, evaluates base zero/few-shot + fine-tuned on the same test set and zips `results/` and the adapter. Then add the numbers to the empty table row. Expect 20-40 min of training - an estimate, not measured.

## 7. Serving
**Web demo:** `GET /` serves a small page (paste a ticket -> category / urgency / summary). It states which backend answered; the hosted image runs the **TF-IDF baseline, not the fine-tuned LLM**, and the page says so.
**Why the Space does not serve the fine-tuned model:** the LoRA adapter was trained with MLX (Apple-only) on a 4-bit base; it is not loadable by PEFT on Linux. Serving the LLM on a free CPU Space would need a PEFT-trained (Colab) adapter merged into the base and hosted on the Hub (a public upload, so left to the owner) and ~6 GB RAM with multi-second latency. The `hf` backend supports this via `CLASSIFIER_BACKEND/MODEL_ID/ADAPTER_PATH` once such an adapter exists.
```bash
python -m src.baseline_tfidf && uvicorn app.main:app --port 7860
curl -s localhost:7860/classify -H 'content-type: application/json' -d '{"text":"Meine Rechnung 4711 ist falsch, bitte heute noch melden."}'
docker build -t german-ticket-classifier . && docker run -p 7860:7860 german-ticket-classifier
```
`POST /classify` (pydantic-validated, 5-5000 chars) and `GET /health`. Backends via `CLASSIFIER_BACKEND`: `tfidf` (default, CPU, ms latency, extractive summary), `hf` or `mlx` (LoRA model, generated summary). If an LLM backend can't load or returns unparseable JSON, the API falls back to TF-IDF, sets `fallback_used: true`, and `/health` reports `degraded` (tested). The Docker image (CPU) was built and answered `/health` and `/classify` locally. **Nothing has been deployed or pushed anywhere**; hosting steps for a Hugging Face Space / Render / Fly are in [docs/DEPLOY.md](docs/DEPLOY.md); the README front matter above is the Space config (Docker SDK, port 7860) and `scripts/deploy_space.sh` is the one-command deploy (asks for confirmation; never run by me). `pytest -q`: 14 tests. The shipped Docker image serves the TF-IDF model, not the fine-tuned LLM (a free CPU host cannot comfortably run a 1.5B model).

## 8. Interview talking points
* **Why fine-tune rather than prompt?** I measured it: same base model, 7-shot -> LoRA improved category accuracy 0.73 -> 0.88 and summary ROUGE-L 0.32 -> 0.41, with 0 % invalid JSON, and with a much shorter prompt at inference (no few-shot tokens: ~2x faster per request in my runs, 255 s vs 519 s per 252 tickets, though other jobs shared the machine). Urgency barely improved - and I can say why.
* **Evaluation design:** template-disjoint test set to catch memorisation, strict output parsing (invalid = wrong), macro *and* weighted F1, confusion matrices, a classical baseline, test never touched during training. Val loss ~0 was a red flag I explicitly did not trust.
* **What went wrong / what I'd do next:** errors concentrate on two unseen templates -> need more diverse and, ideally, real human-labelled data; I'd add paraphrase augmentation, a human-reviewed subset, multiple seeds with confidence intervals, and calibration/abstention for low-confidence tickets.
* **QLoRA vs LoRA:** QLoRA = LoRA on a 4-bit NF4-quantised frozen base (+ double quantisation, paged 8-bit optimiser) so a 3B model trains in 16 GB. The local MLX run is LoRA on a 4-bit base - same idea, different library; the CUDA/bitsandbytes script is written but unexecuted, and I say so.
* **Engineering:** shared prompt/parse code between training, eval and serving (no train/serve skew), typed API with graceful degradation, Dockerised CPU service, tests including a data-leakage test.
* **Honest caveats I'd volunteer:** synthetic data, single seed, one model size run locally.

## Repo layout
`data/` generator + splits + [data card](docs/DATA_CARD.md) - `src/` (common, baseline, MLX/HF predict, train_qlora, evaluate) - `configs/` - `notebooks/colab_qlora.ipynb` - `app/` FastAPI - `tests/` - `results/` - `Dockerfile` - `docs/DEPLOY.md`. Large artefacts (`adapters/`, `models/`) are git-ignored; regenerate with the commands above.

## License
MIT (code and synthetic data). Base models keep their own licences (Qwen2.5-1.5B: Apache-2.0; Llama 3.2: Meta community licence).
