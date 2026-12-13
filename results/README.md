# Tool decision results

Run `python -m dpdm.report results/scores.csv` from the repository root to rebuild these tables using only the Python standard library. [scores.csv](scores.csv) contains all 141 aggregate counts, including 47 conditions per task. Parentheses give the number of labeled history rows. Accuracy is in percent.

We ran the [evaluation code](https://github.com/dove667/dpdm-agent/tree/923f8c7/dpdm) on a single NVIDIA RTX PRO 5000 72 GB with Python 3.12, PyTorch 2.10.0 (CUDA 12.8) and the [pinned packages](../requirements.txt). Qwen used BF16, SDPA and the PyTorch implementation of linear attention. The encoder processed all 1,116 individual records and 369 four-shot prompts without truncation.

## Reading the results

- **ToolSandbox** showed the largest gain over logistic regression at 128 cases. At 32 cases the DPDM score varied substantially by history sample. The [feature ablation](ablation.md) exposed an argument-count shortcut that should be controlled in future memory experiments.
- **BFCL** zero-shot accuracy fell below chance. All 111 reference positions were checked against the original action pairs. In a separate check on every tenth query starting at index zero, the full Qwen forward pass and the restricted candidate scorer agreed on all 12 choices. Prompt sensitivity remains an open question.
- **ToolACE** four-shot prompting got 122 of 128 decisions right. DPDM got 121 right in each 128-case run. The four examples for seed 11 lack a text-only reply, so history-based classifiers cannot predict that class for the 14 text-only queries. Prompting can still select it.

The [sampling protocol](../PROTOCOL.md) keeps queries fixed. The standard deviations below measure variation from sampling history. For the macro column we average the three tasks within each seed before computing the sample standard deviation.

### Same four examples (seed 11)

| Method | BFCL | ToolSandbox | ToolACE | Macro |
|:--|--:|--:|--:|--:|
| zero (0) | 30.63 | 46.92 | 75.00 | 50.85 |
| few (4) | 39.64 | 54.62 | 95.31 | 63.19 |
| majority (4) | 52.25 | 50.00 | 46.88 | 49.71 |
| knn (4) | 52.25 | 50.00 | 46.88 | 49.71 |
| logistic (4) | 55.86 | 50.00 | 52.34 | 52.73 |
| xgboost (4) | 52.25 | 50.00 | 46.88 | 49.71 |
| dpdm (4) | 55.86 | 50.00 | 60.94 | 55.60 |

### History size (mean ± sample SD across three seeds)

| Method | BFCL | ToolSandbox | ToolACE | Macro |
|:--|--:|--:|--:|--:|
| majority (4) | 52.25 ± 0.00 | 50.00 ± 0.00 | 45.31 ± 2.71 | 49.19 ± 0.90 |
| knn (4) | 52.25 ± 0.00 | 50.00 ± 0.00 | 45.31 ± 2.71 | 49.19 ± 0.90 |
| logistic (4) | 53.75 ± 1.88 | 50.00 ± 0.00 | 59.11 ± 13.10 | 54.29 ± 3.99 |
| xgboost (4) | 52.25 ± 0.00 | 50.00 ± 0.00 | 45.31 ± 2.71 | 49.19 ± 0.90 |
| dpdm (4) | 53.75 ± 1.88 | 50.26 ± 0.44 | 64.84 ± 4.35 | 56.28 ± 1.33 |
| majority (32) | 52.25 ± 0.00 | 50.00 ± 0.00 | 45.31 ± 2.71 | 49.19 ± 0.90 |
| knn (32) | 52.55 ± 1.88 | 45.13 ± 2.91 | 71.61 ± 5.20 | 56.43 ± 2.29 |
| logistic (32) | 51.95 ± 4.53 | 51.54 ± 10.35 | 80.99 ± 8.02 | 61.49 ± 4.78 |
| xgboost (32) | 54.95 ± 2.70 | 48.21 ± 1.18 | 85.16 ± 9.76 | 62.77 ± 2.30 |
| dpdm (32) | 55.26 ± 2.08 | 51.28 ± 8.15 | 89.32 ± 4.44 | 65.29 ± 4.74 |
| majority (128) | 52.25 ± 0.00 | 50.00 ± 0.00 | 45.31 ± 2.71 | 49.19 ± 0.90 |
| knn (128) | 61.26 ± 5.02 | 62.56 ± 2.70 | 72.92 ± 1.19 | 65.58 ± 2.07 |
| logistic (128) | 65.47 ± 3.16 | 63.33 ± 1.94 | 93.49 ± 1.63 | 74.10 ± 1.52 |
| xgboost (128) | 61.56 ± 2.27 | 67.18 ± 5.40 | 90.62 ± 2.07 | 73.12 ± 2.04 |
| dpdm (128) | 65.47 ± 2.75 | 72.82 ± 3.20 | 94.53 ± 0.00 | 77.61 ± 1.67 |
