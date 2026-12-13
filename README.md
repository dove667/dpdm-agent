# DPDM for tool-using agents

Can a frozen tabular model use past decisions to choose an agent's next action? This repository reproduces the core method of [Decoupled Predictive Decision Making](https://arxiv.org/abs/2611.02075) on three tool-use tasks. Qwen3.5-4B encodes each case once. LimiX-2 uses a table of labeled cases to predict the answer. Both checkpoints stay frozen.

| Decision | Source | History pool | Queries |
|---|---|---:|---:|
| Which of two actions better advances the task? | ToolPRMBench / BFCL | 243 | 111 |
| Which action fits a simulated assistant's state? | ToolPRMBench / ToolSandbox | 248 | 130 |
| Reply in text, call one tool or call multiple tools? | ToolACE | 256 | 128 |

These are offline judgments. The experiments do not execute tools or measure end-to-end task success. [Protocol and differences from the paper](PROTOCOL.md)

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
