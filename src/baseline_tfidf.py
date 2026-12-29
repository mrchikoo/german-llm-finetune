"""TF-IDF + logistic regression baseline (also serves as the CPU fallback in the API).
Classification only; it cannot summarise (summary left empty)."""
import json
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from src.common import ROOT, load_jsonl


def fit(rows, key):
    pipe = make_pipeline(
        make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, lowercase=True),
                   TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=3)),
        LogisticRegression(max_iter=2000, C=10.0))
    pipe.fit([r["text"] for r in rows], [r[key] for r in rows])
    return pipe


def main():
    train = load_jsonl(ROOT / "data/train.jsonl") + load_jsonl(ROOT / "data/val.jsonl")
    test = load_jsonl(ROOT / "data/test.jsonl")
    models = {k: fit(train, k) for k in ("kategorie", "dringlichkeit")}
    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(models, ROOT / "models/tfidf_lr.joblib")
    texts = [r["text"] for r in test]
    pc, pu = models["kategorie"].predict(texts), models["dringlichkeit"].predict(texts)
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results/preds_tfidf_lr.jsonl", "w", encoding="utf-8") as f:
        for r, c, u in zip(test, pc, pu):
            f.write(json.dumps({"id": r["id"], "kategorie": c, "dringlichkeit": u, "zusammenfassung": "", "raw": ""}, ensure_ascii=False) + "\n")
    print("wrote results/preds_tfidf_lr.jsonl and models/tfidf_lr.joblib")


if __name__ == "__main__":
    main()
