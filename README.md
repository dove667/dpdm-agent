# DPDM for tool-using agents

Can a frozen tabular model use past decisions to choose an agent's next action? This repository reproduces the core method of [Decoupled Predictive Decision Making](https://arxiv.org/abs/2611.02075) on three tool-use tasks. Qwen3.5-4B encodes each case once. LimiX-2 uses a table of labeled cases to predict the answer. Both checkpoints stay frozen.

## What matters in the feature table?

With 128 examples, the frozen Qwen representation alone reached **77.84%** macro accuracy with LimiX-2. Adding TF-IDF gave **77.61%**. Adding structured counts to the semantic representation instead gave **81.96%**, but most of that gain came from a shortcut in ToolSandbox. Removing the two argument counts dropped its task score from 84.62% to 69.74%.

[Five feature sets and the argument-count check](results/ablation.md) · [Reproduce this comparison](#reproduce-the-feature-ablation)

## Original semantic + lexical baseline

**With 128 labeled cases per task, DPDM reached 77.61% macro accuracy across 369 held-out decisions.** Logistic regression reached 74.10% on the same features. Most of the gap came from ToolSandbox, where DPDM gained 9.49 percentage points. The two methods tied on BFCL.

| Method | History | BFCL | ToolSandbox | ToolACE | Macro |
|:--|--:|--:|--:|--:|--:|
| Qwen zero-shot | 0 | 30.63 | 46.92 | 75.00 | 50.85 |
| Qwen few-shot | 4 | 39.64 | 54.62 | **95.31** | 63.19 |
| DPDM, matched examples | 4 | 55.86 | 50.00 | 60.94 | 55.60 |
| Majority | 128 | 52.25 | 50.00 | 45.31 | 49.19 |
| KNN | 128 | 61.26 | 62.56 | 72.92 | 65.58 |
| Logistic regression | 128 | **65.47** | 63.33 | 93.49 | 74.10 |
| XGBoost | 128 | 61.56 | 67.18 | 90.62 | 73.12 |
| DPDM | 128 | **65.47** | **72.82** | 94.53 | **77.61** |

Accuracy in percent. The four-example rows use the same demonstrations (seed 11). The 128-example rows average three history samples. Each task contributes equally to the macro score.

**History size changes the outcome.** With the same four examples, prompting beat DPDM overall. Across three seeds, DPDM rose from 56.28% at 4 examples to 65.29% at 32 and 77.61% at 128. We did not test 128-shot prompting.

[Full tables and variation across seeds](results/README.md) · [Correct counts](results/scores.csv) · [Protocol and differences from the paper](PROTOCOL.md)

## Tasks

| Decision | Source | History pool | Queries |
|---|---|---:|---:|
| Which next action better advances the task? | ToolPRMBench / BFCL | 243 | 111 |
| Which action fits a simulated assistant's state? | ToolPRMBench / ToolSandbox | 248 | 130 |
| Reply in text, call one tool or call multiple tools? | ToolACE | 256 | 128 |

These are offline judgments. The experiments do not execute tools or measure end-to-end task success.

## Run

Use Linux, Python 3.12 and a CUDA GPU with BF16 support. Review the [Qwen](https://huggingface.co/Qwen/Qwen3.5-4B) and [LimiX-2](https://huggingface.co/stable-ai/LimiX-2) model terms before downloading. LimiX-2 weights are distributed under Stable AI's non-commercial license.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir models/qwen
hf download stable-ai/LimiX-2 LimiX-2.ckpt --revision de07b679e74a41b50b9de18251a8fa245e537440 --local-dir models
python -m dpdm.data
python -m dpdm.encode
python -m dpdm.evaluate
python -m dpdm.report
```

For a smaller run, append `--tasks bfcl` to both the encoding and evaluation commands. Inspect `artifacts/scores.csv` directly for a single task. The report expects all three. Lower `--budget` to reduce padded tokens per batch. A single prompt always runs intact.

The encoder and evaluator run in separate processes so only one checkpoint needs to reside on the GPU at a time. Re-run encoding after changing the checkpoint, prompts, split or demonstration policy. To try another classifier on cached features, edit [predict.py](dpdm/predict.py) and run evaluation again.

Run CPU tests with `python -m unittest discover -s tests`. Generated data, model files and intermediate representations stay local.

## Sources

- Mo et al., [Decoupled Predictive Decision Making](https://arxiv.org/pdf/2611.02075), especially Appendices A, B, C and F.
- Stable AI, [LimiX](https://github.com/limix-ldm-ai/LimiX). This independent implementation uses the published inference package.
- [ToolPRMBench](https://github.com/David-Li0406/ToolPRMBench/tree/b43164fbb2cd2963e1906a6fe62a86e7ce05973e/data) and [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE). The data loader pins both revisions.

## Reproduce the feature ablation

The [ablation study](results/ablation.md) compares five feature sets on the same decisions. To rebuild its tables from the published counts, run `python -m dpdm.ablation_report results/ablation.csv`. To rerun inference after the encoding step above, use the cached Qwen representations.

```bash
python -m dpdm.ablate
python -m dpdm.ablation_report
python -m dpdm.argument_audit
python -m dpdm.ablate --drop-argument-counts
```

The two evaluation runs write `artifacts/ablation.csv` and `artifacts/no_arguments.csv`. The latter removes only the explicit counts of candidate arguments. The candidate text is unchanged.
