"""Cache final-token representations and direct candidate predictions."""

import argparse
import time

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from .data import ROOT, TASKS, load
from .protocol import SHOTS, fingerprint, sample, select

LETTERS = "ABC"


def render(tokenizer, row, demos):
    messages = []
    for example in demos:
        messages.extend(
            [
                {"role": "user", "content": example.prompt},
                {"role": "assistant", "content": LETTERS[example.label]},
            ]
        )
    messages.append({"role": "user", "content": row.prompt})
    return tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, enable_thinking=False, tokenize=False
    )


@torch.inference_mode()
def encode(model, tokenizer, prompts, classes, budget):
    tokens = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    order = sorted(range(len(tokens)), key=lambda i: len(tokens[i]), reverse=True)
    labels = tokenizer(list(LETTERS[:classes]), add_special_tokens=False)["input_ids"]
    if any(len(ids) != 1 for ids in labels):
        raise ValueError("Each answer must map to one token")
    weights = model.lm_head.weight[[ids[0] for ids in labels]]
    vectors = []
    scores = []
    start = time.monotonic()
    pos = 0
    print(f"{len(tokens)} prompts, max length {len(tokens[order[0]])}")
    while pos < len(order):
        width = len(tokens[order[pos]])
        batch = order[pos : pos + max(1, min(32, budget // width))]
        inputs = tokenizer.pad(
            {"input_ids": [tokens[i] for i in batch]}, return_tensors="pt"
        ).to("cuda")
        hidden = model.model(**inputs, use_cache=False).last_hidden_state[:, -1]
        vectors.append(hidden.float().cpu().numpy())
        scores.append((hidden.float() @ weights.float().T).cpu().numpy())
        pos += len(batch)
        if pos == len(batch) or pos == len(order) or pos % 32 < len(batch):
            print(
                f"{pos}/{len(order)} | {pos / (time.monotonic() - start):.2f} rows/s | "
                f"peak {torch.cuda.max_memory_reserved() / 2**30:.1f} GiB"
            )
    restore = np.argsort(order)
    vectors = np.concatenate(vectors)[restore]
    scores = np.concatenate(scores)[restore]
    if not np.isfinite(vectors).all() or not np.isfinite(scores).all():
        raise ValueError("Non-finite encoder output")
    return vectors, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/qwen")
    parser.add_argument(
        "--budget",
        type=int,
        default=8192,
        help="Padded tokens per batch, at least one row",
    )
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = (
        Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .to("cuda")
    )
    for task in args.tasks:
        rows = load(task)
        classes = 3 if task == "ToolACE" else 2
        print(task, "independent records")
        vectors, zero = encode(
            model,
            tokenizer,
            [render(tokenizer, r, []) for r in rows],
            classes,
            args.budget,
        )
        demos = [rows[i] for i in sample(rows, 11)[:SHOTS]]
        queries = [rows[i] for i in select(rows, "query")]
        print(task, "few-shot")
        _, few = encode(
            model,
            tokenizer,
            [render(tokenizer, r, demos) for r in queries],
            classes,
            args.budget,
        )
        np.savez(
            ROOT / f"{task}.npz",
            vectors=vectors,
            zero=zero,
            few=few,
            fingerprint=fingerprint(rows),
        )


if __name__ == "__main__":
    main()
