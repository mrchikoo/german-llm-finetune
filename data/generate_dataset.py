"""Generate the SYNTHETIC German support-ticket dataset (template-disjoint train/test).

    python data/generate_dataset.py            # writes data/{train,val,test}.jsonl

Provenance: all tickets are compositionally generated from hand-written (LLM-authored)
core sentences + random slot fillers + greeting/closing/urgency/distractor/noise pools.
Nothing here is real customer data. The test split uses core templates, greetings,
closings and urgency phrases that never occur in train/val (the last 3 cores/category;
the "test" pools), so the test measures generalisation to unseen wording, not memorisation.
"""
import json, random, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import cores as C

HOLDOUT = 3  # last N cores per category are test-only
URG_P = {"hoch": 0.3, "mittel": 0.4, "niedrig": 0.3}
OUT = Path(__file__).parent


def fill(t, rng):
    return t.format(
        produkt=rng.choice(C.PRODUKTE), dienst=rng.choice(C.DIENSTE),
        nr=str(rng.randint(100000, 99999999)), betrag=f"{rng.randint(9, 899)},{rng.choice(['00','49','90','95'])}",
        datum=f"{rng.randint(1, 28)}.{rng.randint(1, 12)}.", tage=rng.randint(2, 21))


def fill_pair(text, summ, rng):
    # same slot values in text and summary: seed-based formatting
    st = rng.getstate()
    a = fill(text, rng)
    rng.setstate(st)
    b = fill(summ, rng)
    rng.random()  # advance
    return a, b


def make(rng, split):
    cat = rng.choice(list(C.CORES))
    pool = C.CORES[cat]
    idx = rng.choice(range(len(pool) - HOLDOUT, len(pool))) if split == "test" else rng.choice(range(len(pool) - HOLDOUT))
    text, summ = fill_pair(*pool[idx], rng)
    urg = rng.choices(list(URG_P), weights=URG_P.values())[0]
    key = "test" if split == "test" else "train"
    cue = rng.choice(C.URGENCY[urg][key])
    greet = rng.choice(C.GREETINGS_TEST if split == "test" else C.GREETINGS_TRAIN)
    close = rng.choice(C.CLOSERS_TEST if split == "test" else C.CLOSERS_TRAIN).format(name=rng.choice(C.NAMES))
    body = [text[0].upper() + text[1:]]
    if rng.random() < 0.35:  # cross-category distractor
        other = rng.choice([c for c in C.CORES if c != cat])
        body.append(rng.choice(C.DISTRACTORS[other]))
    if cue:
        body.append(cue)
    msg = " ".join(body)
    parts = [p for p in (greet, msg, close) if p]
    t = "\n".join(parts)
    if rng.random() < 0.15:  # casual / sloppy writing style
        t = t.lower()
        if rng.random() < 0.5:
            t = t.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    return {"text": t, "kategorie": cat, "dringlichkeit": urg, "zusammenfassung": summ, "template": f"{cat}:{idx}"}


def build(n, split, rng, seen):
    out = []
    while len(out) < n:
        ex = make(rng, split)
        if ex["text"] in seen:
            continue
        seen.add(ex["text"])
        ex["split"] = split
        out.append(ex)
    return out


def main():
    rng = random.Random(1234)
    seen = set()
    data = {"train": build(1400, "train", rng, seen), "val": build(100, "val", rng, seen), "test": build(252, "test", rng, seen)}
    train_tpl = {e["template"] for s in ("train", "val") for e in data[s]}
    test_tpl = {e["template"] for e in data["test"]}
    assert not (train_tpl & test_tpl), "template leak"
    for s, rows in data.items():
        for i, e in enumerate(rows):
            e["id"] = f"{s}-{i:04d}"
            assert "{" not in e["text"] and "{" not in e["zusammenfassung"]
        with open(OUT / f"{s}.jsonl", "w", encoding="utf-8") as f:
            for e in rows:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(s, len(rows))


if __name__ == "__main__":
    main()
