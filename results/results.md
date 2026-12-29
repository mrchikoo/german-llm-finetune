# Results (held-out synthetic test set, template-disjoint)

| Run | n | Kategorie acc | Kategorie macro-F1 | Kategorie weighted-F1 | Dringlichkeit acc | Dringlichkeit macro-F1 | Dringlichkeit weighted-F1 | invalid output | Summary ROUGE-L |
|---|---|---|---|---|---|---|---|---|---|
| qwen1.5b_fewshot7 | 252 | 0.734 | 0.739 | 0.737 | 0.583 | 0.501 | 0.490 | 0.0% | 0.320 |
| qwen1.5b_lora_mlx | 252 | 0.877 | 0.875 | 0.873 | 0.694 | 0.664 | 0.660 | 0.0% | 0.406 |
| qwen1.5b_zeroshot | 252 | 0.567 | 0.578 | 0.574 | 0.639 | 0.623 | 0.617 | 0.8% | 0.160 |
| tfidf_lr | 252 | 0.631 | 0.613 | 0.619 | 0.456 | 0.376 | 0.377 | 0.0% | n/a |

## qwen1.5b_fewshot7 - per-class kategorie

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| Rechnung | 0.880 | 0.611 | 0.721 | 36 |
| Technik | 0.600 | 0.600 | 0.600 | 35 |
| Lieferung | 0.812 | 0.765 | 0.788 | 34 |
| Retoure | 0.903 | 0.778 | 0.836 | 36 |
| Vertrag | 0.652 | 0.714 | 0.682 | 42 |
| Konto | 0.882 | 0.882 | 0.882 | 34 |
| Produktberatung | 0.571 | 0.800 | 0.667 | 35 |
| **macro** | 0.757 | 0.736 | 0.739 | |
| **weighted** | 0.755 | 0.734 | 0.737 | |

## qwen1.5b_fewshot7 - per-class dringlichkeit

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| niedrig | 1.000 | 0.012 | 0.023 | 86 |
| mittel | 0.458 | 0.989 | 0.626 | 89 |
| hoch | 0.983 | 0.753 | 0.853 | 77 |
| **macro** | 0.814 | 0.585 | 0.501 | |
| **weighted** | 0.804 | 0.583 | 0.490 | |

## qwen1.5b_lora_mlx - per-class kategorie

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| Rechnung | 1.000 | 1.000 | 1.000 | 36 |
| Technik | 1.000 | 0.629 | 0.772 | 35 |
| Lieferung | 0.872 | 1.000 | 0.932 | 34 |
| Retoure | 1.000 | 0.639 | 0.780 | 36 |
| Vertrag | 0.740 | 0.881 | 0.804 | 42 |
| Konto | 0.723 | 1.000 | 0.840 | 34 |
| Produktberatung | 1.000 | 1.000 | 1.000 | 35 |
| **macro** | 0.905 | 0.878 | 0.875 | |
| **weighted** | 0.902 | 0.877 | 0.873 | |

## qwen1.5b_lora_mlx - per-class dringlichkeit

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| niedrig | 1.000 | 0.314 | 0.478 | 86 |
| mittel | 0.670 | 0.798 | 0.728 | 89 |
| hoch | 0.647 | 1.000 | 0.786 | 77 |
| **macro** | 0.772 | 0.704 | 0.664 | |
| **weighted** | 0.776 | 0.694 | 0.660 | |

## qwen1.5b_zeroshot - per-class kategorie

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| Rechnung | 0.969 | 0.861 | 0.912 | 36 |
| Technik | 0.500 | 0.371 | 0.426 | 35 |
| Lieferung | 1.000 | 0.618 | 0.764 | 34 |
| Retoure | 0.400 | 0.278 | 0.328 | 36 |
| Vertrag | 0.778 | 0.333 | 0.467 | 42 |
| Konto | 0.632 | 0.706 | 0.667 | 34 |
| Produktberatung | 0.333 | 0.857 | 0.480 | 35 |
| **macro** | 0.659 | 0.575 | 0.578 | |
| **weighted** | 0.661 | 0.567 | 0.574 | |

## qwen1.5b_zeroshot - per-class dringlichkeit

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| niedrig | 0.920 | 0.267 | 0.414 | 86 |
| mittel | 0.494 | 0.944 | 0.649 | 89 |
| hoch | 0.947 | 0.701 | 0.806 | 77 |
| **macro** | 0.787 | 0.638 | 0.623 | |
| **weighted** | 0.778 | 0.639 | 0.617 | |

## tfidf_lr - per-class kategorie

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| Rechnung | 0.862 | 0.694 | 0.769 | 36 |
| Technik | 0.733 | 0.314 | 0.440 | 35 |
| Lieferung | 0.393 | 0.324 | 0.355 | 34 |
| Retoure | 0.548 | 0.639 | 0.590 | 36 |
| Vertrag | 0.720 | 0.857 | 0.783 | 42 |
| Konto | 0.667 | 0.765 | 0.712 | 34 |
| Produktberatung | 0.551 | 0.771 | 0.643 | 35 |
| **macro** | 0.639 | 0.623 | 0.613 | |
| **weighted** | 0.643 | 0.631 | 0.619 | |

## tfidf_lr - per-class dringlichkeit

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| niedrig | 0.778 | 0.081 | 0.147 | 86 |
| mittel | 0.397 | 0.978 | 0.565 | 89 |
| hoch | 0.875 | 0.273 | 0.416 | 77 |
| **macro** | 0.683 | 0.444 | 0.376 | |
| **weighted** | 0.673 | 0.456 | 0.377 | |
