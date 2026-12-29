"""Shared constants, prompt format and output parsing (used by training, eval and serving)."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CATEGORIES = ["Rechnung", "Technik", "Lieferung", "Retoure", "Vertrag", "Konto", "Produktberatung"]
URGENCIES = ["niedrig", "mittel", "hoch"]

SYSTEM_PROMPT = (
    "Du bist ein Assistent für den Kundensupport. Lies das deutsche Support-Ticket und antworte NUR mit einem JSON-Objekt "
    'mit den Schlüsseln "kategorie", "dringlichkeit" und "zusammenfassung".\n'
    f"kategorie: eine von {', '.join(CATEGORIES)}.\n"
    "dringlichkeit: niedrig (keine Eile / reine Information), mittel (normales Anliegen) oder hoch "
    "(explizite Frist, Geschäfts-/Rechtsfolgen, Eskalation).\n"
    "zusammenfassung: genau ein deutscher Satz."
)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def target_json(ex):
    return json.dumps({"kategorie": ex["kategorie"], "dringlichkeit": ex["dringlichkeit"],
                       "zusammenfassung": ex["zusammenfassung"]}, ensure_ascii=False)


def messages(text, few_shot=None):
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in few_shot or []:
        msgs.append({"role": "user", "content": ex["text"]})
        msgs.append({"role": "assistant", "content": target_json(ex)})
    msgs.append({"role": "user", "content": text})
    return msgs


def parse_prediction(raw):
    """Parse model output into {'kategorie','dringlichkeit','zusammenfassung'}.
    Invalid / unknown labels become None (counted as errors in evaluation)."""
    out = {"kategorie": None, "dringlichkeit": None, "zusammenfassung": ""}
    m = re.search(r"\{.*?\}", raw, flags=re.S)
    obj = None
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            obj = None
    if obj is None:  # tolerate truncated JSON: regex the fields
        obj = {}
        for k in out:
            mm = re.search(rf'"{k}"\s*:\s*"([^"]*)', raw)
            if mm:
                obj[k] = mm.group(1)
    cat = str(obj.get("kategorie", "")).strip()
    urg = str(obj.get("dringlichkeit", "")).strip().lower()
    cmap = {c.lower(): c for c in CATEGORIES}
    out["kategorie"] = cmap.get(cat.lower())
    out["dringlichkeit"] = urg if urg in URGENCIES else None
    out["zusammenfassung"] = str(obj.get("zusammenfassung", "")).strip()
    return out
