import json

from src.common import ROOT, CATEGORIES, URGENCIES, load_jsonl, parse_prediction
from src.evaluate import rouge_l, task_metrics


def test_no_template_or_text_leakage():
    tr = load_jsonl(ROOT / "data/train.jsonl") + load_jsonl(ROOT / "data/val.jsonl")
    te = load_jsonl(ROOT / "data/test.jsonl")
    assert not ({e["template"] for e in tr} & {e["template"] for e in te})
    assert not ({e["text"] for e in tr} & {e["text"] for e in te})
    assert 200 <= len(te) <= 300


def test_labels_valid():
    for s in ("train", "val", "test"):
        for e in load_jsonl(ROOT / f"data/{s}.jsonl"):
            assert e["kategorie"] in CATEGORIES and e["dringlichkeit"] in URGENCIES and e["zusammenfassung"]


def test_parse_prediction_variants():
    ok = parse_prediction('```json\n{"kategorie": "konto", "dringlichkeit": "Hoch", "zusammenfassung": "x."}\n```')
    assert ok["kategorie"] == "Konto" and ok["dringlichkeit"] == "hoch"
    trunc = parse_prediction('{"kategorie": "Rechnung", "dringlichkeit": "mittel", "zusammenfassung": "Der Kunde')
    assert trunc["kategorie"] == "Rechnung" and trunc["dringlichkeit"] == "mittel"
    bad = parse_prediction("Ich weiß es nicht")
    assert bad["kategorie"] is None and bad["dringlichkeit"] is None
    assert parse_prediction('{"kategorie": "Sonstiges", "dringlichkeit": "mittel"}')["kategorie"] is None


def test_metrics_counts_invalid_as_error():
    m, cm = task_metrics(["a", "a", "b", "b"], ["a", None, "b", "a"], ["a", "b"])
    assert m["accuracy"] == 0.5 and m["invalid_rate"] == 0.25
    assert abs(m["per_class"]["a"]["precision"] - 0.5) < 1e-9 and abs(m["per_class"]["a"]["recall"] - 0.5) < 1e-9
    assert cm.sum() == 4


def test_rouge_l():
    assert rouge_l("der Kunde fragt", "der Kunde fragt") == 1.0
    assert rouge_l("", "x") == 0.0
