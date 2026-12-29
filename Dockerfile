# CPU-only image. Default backend = TF-IDF+LR (trained at build time from the committed data; ~1 s).
# To serve a fine-tuned LLM on CPU instead, see README ("Serving a LoRA model").
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /srv
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
COPY src ./src
COPY app ./app
COPY data/train.jsonl data/val.jsonl data/test.jsonl ./data/
RUN python -m src.baseline_tfidf
EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:7860/health')" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
