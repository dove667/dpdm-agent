# Which features help tool decisions?

We ran five feature sets on the same 369 queries, holding the historical cases, feature projections and classifier settings fixed within each task, budget and seed. All 108 counts for C matched the [original run](scores.csv). The [protocol](../PROTOCOL.md#feature-ablation) lists the exact columns.

**Semantic features carried most of the signal.** With 128 examples, semantic features alone scored 77.84% across tasks, lexical features alone scored 51.67%, and the combination scored 77.61%. The small macro difference masks a gain on ToolACE and losses on both pairwise tasks.

**The highest mean depended on the history budget.** Semantic plus structured features reached 81.96% at 128 rows. All three blocks reached 75.57% at 32 rows. At four rows the original combination scored 56.28%, only 0.22 points above semantic features alone. These are descriptive comparisons across three seeds.

## A shortcut in ToolSandbox

At 128 historical examples, adding structured features to the semantic vector increased ToolSandbox accuracy from 73.33% to 84.62%. One simple feature explains much of the change. When the candidates had different argument counts, the preferred action used fewer arguments in 169 of 179 cases in the history pool and 97 of 109 test cases.

Always choosing the action with fewer arguments and breaking ties uniformly gives an expected **82.69%** on all 130 queries, including 21 ties. A text-only reply has zero tool arguments. On BFCL the same rule gives just 36.49%. The direction of the association depends on the dataset.

We followed up by removing the two explicit argument counts from D and E at 128 historical examples. The prompts, embeddings and other columns stayed fixed. This check was motivated by the observed results and uses the same test set.

| DPDM features | Task | With counts | Without counts |
|:--|:--|--:|--:|
| D · Semantic + structured | BFCL | 67.27 | 66.37 |
| E · All three | BFCL | 65.17 | 64.56 |
| D · Semantic + structured | ToolSandbox | 84.62 | 69.74 |
| E · All three | ToolSandbox | 83.08 | 72.56 |

The gain on ToolSandbox depends heavily on exposing argument counts. It offers limited evidence of better task reasoning. A useful follow-up would evaluate pairs with equal argument counts separately or rebalance which action has more arguments.

## Tables

Each first table shows DPDM accuracy in percent. The second compares classifiers using the same feature sets. We average task accuracies within each seed, then report the mean and sample standard deviation over seeds 11, 23 and 47. Four-row histories can lack a class. For ToolSandbox seed 47 only one class is present, so every predictor returns it without fitting.

[All 540 counts](ablation.csv) · [48 follow-up counts](no_arguments.csv) · [Reproduction commands](../README.md#reproduce-the-feature-ablation)

### 128 historical examples

| Features | BFCL | ToolSandbox | ToolACE | Macro ± SD |
|:--|--:|--:|--:|--:|
| A · Semantic | 66.97 | 73.33 | 93.23 | 77.84 ± 1.15 |
| B · Lexical | 51.35 | 50.00 | 53.65 | 51.67 ± 0.87 |
| C · Semantic + lexical | 65.47 | 72.82 | 94.53 | 77.61 ± 1.67 |
| D · Semantic + structured | 67.27 | 84.62 | 94.01 | 81.96 ± 0.96 |
| E · All three | 65.17 | 83.08 | 94.27 | 80.84 ± 0.78 |

| Macro accuracy | KNN | Logistic regression | XGBoost | DPDM |
|:--|--:|--:|--:|--:|
| A · Semantic | 72.18 | 73.93 | 70.97 | 77.84 |
| B · Lexical | 47.23 | 52.74 | 50.69 | 51.67 |
| C · Semantic + lexical | 65.58 | 74.10 | 73.12 | 77.61 |
| D · Semantic + structured | 73.81 | 80.13 | 78.68 | 81.96 |
| E · All three | 67.49 | 78.80 | 78.87 | 80.84 |

### 32 historical examples

| Features | BFCL | ToolSandbox | ToolACE | Macro ± SD |
|:--|--:|--:|--:|--:|
| A · Semantic | 55.26 | 54.10 | 87.50 | 65.62 ± 3.32 |
| B · Lexical | 51.35 | 48.21 | 42.19 | 47.25 ± 3.47 |
| C · Semantic + lexical | 55.26 | 51.28 | 89.32 | 65.29 ± 4.74 |
| D · Semantic + structured | 57.36 | 78.46 | 89.32 | 75.05 ± 1.13 |
| E · All three | 57.66 | 80.51 | 88.54 | 75.57 ± 1.00 |

| Macro accuracy | KNN | Logistic regression | XGBoost | DPDM |
|:--|--:|--:|--:|--:|
| A · Semantic | 61.70 | 64.83 | 64.53 | 65.62 |
| B · Lexical | 47.86 | 49.80 | 48.69 | 47.25 |
| C · Semantic + lexical | 56.43 | 61.49 | 62.77 | 65.29 |
| D · Semantic + structured | 59.77 | 62.62 | 69.48 | 75.05 |
| E · All three | 57.70 | 59.84 | 70.38 | 75.57 |

### 4 historical examples

| Features | BFCL | ToolSandbox | ToolACE | Macro ± SD |
|:--|--:|--:|--:|--:|
| A · Semantic | 50.75 | 51.79 | 65.62 | 56.06 ± 4.33 |
| B · Lexical | 53.45 | 50.77 | 46.88 | 50.37 ± 1.17 |
| C · Semantic + lexical | 53.75 | 50.26 | 64.84 | 56.28 ± 1.33 |
| D · Semantic + structured | 52.85 | 55.90 | 56.77 | 55.17 ± 1.71 |
| E · All three | 52.25 | 55.38 | 56.51 | 54.72 ± 1.18 |

| Macro accuracy | KNN | Logistic regression | XGBoost | DPDM |
|:--|--:|--:|--:|--:|
| A · Semantic | 49.19 | 57.65 | 49.19 | 56.06 |
| B · Lexical | 49.19 | 49.86 | 49.19 | 50.37 |
| C · Semantic + lexical | 49.19 | 54.29 | 49.19 | 56.28 |
| D · Semantic + structured | 49.19 | 54.15 | 49.19 | 55.17 |
| E · All three | 49.19 | 53.56 | 49.19 | 54.72 |
