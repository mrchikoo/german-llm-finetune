"""Compute per-class P/R/F1 (macro + weighted), accuracy, confusion matrices, summary ROUGE-L.

    python -m src.evaluate [--preds results/preds_a.jsonl ...]   # default: every results/preds_*.jsonl
Writes results/metrics.json, results/results.md, results/confusion_<run>_<task>.png.
Unparseable / invalid predictions count as an extra '<invalid>' class => lower recall, never ignored.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.common import CATEGORIES, ROOT, URGENCIES, load_jsonl

INVALID = "<invalid>"
TASKS = {"kategorie": CATEGORIES, "dringlichkeit": URGENCIES}


def lcs(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def rouge_l(pred, ref):
    p, r = pred.lower().split(), ref.lower().split()
    if not p or not r:
        return 0.0
    l = lcs(p, r)
    if l == 0:
        return 0.0
    pr, rc = l / len(p), l / len(r)
    return 2 * pr * rc / (pr + rc)


def task_metrics(y_true, y_pred, labels):
    y_pred = [p if p in labels else INVALID for p in y_pred]
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    out = {"accuracy": float(np.mean([a == b for a, b in zip(y_true, y_pred)])),
           "invalid_rate": float(np.mean([p_ == INVALID for p_ in y_pred])),
           "per_class": {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])} for i, l in enumerate(labels)}}
    for avg in ("macro", "weighted"):
        pp, rr, ff, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=avg, zero_division=0)
        out[avg] = {"precision": float(pp), "recall": float(rr), "f1": float(ff)}
    cm = confusion_matrix(y_true, y_pred, labels=labels + [INVALID])
    return out, cm


def plot_cm(cm, labels, title, path):
    labs = labels + [INVALID]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labs)), labs, rotation=45, ha="right")
    ax.set_yticks(range(len(labs)), labs)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    for i in range(len(labs)):
        for j in range(len(labs)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="*")
    ap.add_argument("--test", default=str(ROOT / "data/test.jsonl"))
    a = ap.parse_args()
    res_dir = ROOT / "results"
    files = [Path(p) for p in a.preds] if a.preds else sorted(res_dir.glob("preds_*.jsonl"))
    test = {r["id"]: r for r in load_jsonl(a.test)}
    metrics = {}
    for fp in files:
        run = fp.stem.replace("preds_", "")
        preds = {r["id"]: r for r in load_jsonl(fp)}
        ids = [i for i in test if i in preds]
        entry = {"n": len(ids)}
        for task, labels in TASKS.items():
            m, cm = task_metrics([test[i][task] for i in ids], [preds[i][task] for i in ids], labels)
            entry[task] = m
            plot_cm(cm, labels, f"{run} - {task} (n={len(ids)})", res_dir / f"confusion_{run}_{task}.png")
        if any(preds[i].get("zusammenfassung") for i in ids):
            entry["summary_rougeL"] = float(np.mean([rouge_l(preds[i].get("zusammenfassung", ""), test[i]["zusammenfassung"]) for i in ids]))
        metrics[run] = entry
    (res_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["| Run | n | Kategorie acc | Kategorie macro-F1 | Kategorie weighted-F1 | Dringlichkeit acc | Dringlichkeit macro-F1 | Dringlichkeit weighted-F1 | invalid output | Summary ROUGE-L |", "|---|---|---|---|---|---|---|---|---|---|"]
    for run, e in metrics.items():
        k, d = e["kategorie"], e["dringlichkeit"]
        inv = max(k["invalid_rate"], d["invalid_rate"])
        rl = f"{e['summary_rougeL']:.3f}" if "summary_rougeL" in e else "n/a"
        lines.append(f"| {run} | {e['n']} | {k['accuracy']:.3f} | {k['macro']['f1']:.3f} | {k['weighted']['f1']:.3f} | {d['accuracy']:.3f} | {d['macro']['f1']:.3f} | {d['weighted']['f1']:.3f} | {inv:.1%} | {rl} |")
    md = ["# Results (held-out synthetic test set, template-disjoint)", "", *lines, ""]
    for run, e in metrics.items():
        for task in TASKS:
            md += [f"## {run} - per-class {task}", "", "| class | precision | recall | F1 | support |", "|---|---|---|---|---|"]
            for l, v in e[task]["per_class"].items():
                md.append(f"| {l} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']} |")
            md += [f"| **macro** | {e[task]['macro']['precision']:.3f} | {e[task]['macro']['recall']:.3f} | {e[task]['macro']['f1']:.3f} | |",
                   f"| **weighted** | {e[task]['weighted']['precision']:.3f} | {e[task]['weighted']['recall']:.3f} | {e[task]['weighted']['f1']:.3f} | |", ""]
    (res_dir / "results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
