# Data card - synthetic German support tickets

**This dataset is 100 % synthetic.** No real customer data, no external dataset. I looked for a suitable open German support-ticket dataset with a clear licence for category + urgency labels and did not adopt one (the public German datasets I know of are sentiment/news/intent corpora, not ticket category+urgency+summary), so I generated one. I did not verify licences of candidate datasets in depth - this is a scoping decision, not a licence review.

## How it was made (`data/generate_dataset.py`, `data/cores.py`)
Each ticket = greeting + **core sentence** + optional cross-category **distractor** + **urgency cue** + closing, with random slot values (product, contract type, invoice number, amount, date). 7 categories x 10 hand-written core sentences (written by Claude, an LLM, not by a customer-support domain expert), each paired with a reference one-sentence summary. 15 % of tickets get "sloppy" style (all lowercase, ae/oe/ue instead of umlauts). 35 % contain a distractor sentence mentioning another category's keyword ("Kündigen möchte ich den Vertrag nicht.") so pure keyword matching is harder.

## Labels
- `kategorie`: Rechnung, Technik, Lieferung, Retoure, Vertrag, Konto, Produktberatung. Determined by the core template.
- `dringlichkeit` (sampled independently of category: 30 % hoch / 40 % mittel / 30 % niedrig):
  *hoch* = explicit deadline, business/legal/financial consequence, repeated escalation; *mittel* = normal request / mild wish for timely reply / no cue; *niedrig* = explicitly no hurry or purely informational.
  Urgency is therefore defined by the cue sentence, which makes the labels clean but also makes it a *phrase-recognition* task, much easier than real-world urgency judgement.
- `zusammenfassung`: reference summary written with the core template (same slot values).

## Splits
| split | n | purpose |
|---|---|---|
| train | 1400 | fine-tuning, TF-IDF baseline, few-shot example pool |
| val | 100 | monitoring loss, TF-IDF baseline training |
| **test** | **252** | **never trained on or tuned against** |

**Test is template-disjoint:** the last 3 core sentences of every category, 5 of the 6 greetings, 4 of the 5 closings, and 4+4+3 urgency cues exist *only* in the test split (the empty greeting/closing/neutral cue is shared). `tests/test_core.py` asserts that no template and no exact text is shared between train/val and test. The 7 few-shot examples used for the base-model few-shot baseline come from train.

## Hand-check
I (the model that wrote the templates) read a sample of generated tickets and fixed grammar problems found (noun genders/genitives with slot words, e.g. "Das Smartwatch"). A human native speaker has **not** reviewed the data; remaining unnatural phrasing is likely.

## What this does and does not show
Good for demonstrating the pipeline and the *relative* effect of fine-tuning vs prompting vs TF-IDF on unseen wording. **Absolute numbers do not transfer to real tickets.** Real tickets are longer, multi-topic, noisier, and labelled by humans with disagreement.
