"""Build decision records without exposing reference answers to the encoder."""

import hashlib
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.request import urlopen

ROOT = Path("artifacts")
TASKS = ("bfcl", "ToolSandbox", "ToolACE")
PRM = "https://raw.githubusercontent.com/David-Li0406/ToolPRMBench/b43164fbb2cd2963e1906a6fe62a86e7ce05973e/data"
ACE = "https://huggingface.co/datasets/Team-ACE/ToolACE/resolve/6bda777c88d21e5a204703c1ee45597a8fa4f734"


@dataclass(frozen=True)
class Record:
    prompt: str
    label: int
    group: str
    split: str


def fetch(base, name):
    path = ROOT / "raw" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(f"{base}/{name}", timeout=120) as response:
            path.write_bytes(response.read())
    return path.read_text()


def compact(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def signatures(functions):
    """Keep names, parameters and short descriptions in the prompt budget."""
    lines = []
    for item in functions:
        f = item.get("function", item)
        name = f.get("name") or f["api_names"][0]
        params = f.get("parameters", {}).get("properties", {})
        description = f.get("description", "").split("Tool description: ")[-1]
        lines.append(f"{name}({', '.join(params)}) {description[:96]}")
    return "\n".join(lines)


def pairs(task):
    test = json.loads(fetch(PRM, f"prmbench_{task}.json"))
    train = list(
        map(json.loads, fetch(PRM, f"prmbench_{task}_train.json").splitlines())
    )
    histories = {compact(x["history"]) for x in test}
    rng = random.Random(42)
    for split, rows in [("history", train), ("query", test)]:
        for row in rows:
            history = compact(row["history"])
            if split == "history" and history in histories:
                continue
            actions = [
                compact(row[key]) for key in ("action_chosen", "action_rejected")
            ]
            label = rng.randrange(2)
            if label:
                actions.reverse()
            prompt = (
                f"Available tools:\n{signatures(row['functions'])}\nConversation: {history}\n"
                f"Which next assistant action better advances the user request?\n"
                f"A: {actions[0]}\nB: {actions[1]}\nAnswer with A or B."
            )
            yield Record(prompt, label, row["sample_id"].split("/")[0], split)


def mode(answer):
    answer = answer.strip()
    if not answer.startswith("["):
        return 0
    if not answer.endswith(")]") or "(" not in answer:
        raise ValueError(f"Unexpected call syntax: {answer[:60]}")
    return 2 if re.search(r"\)\s*,\s*[^(),]+\(", answer) else 1


def toolace():
    rows = json.loads(fetch(ACE, "data.json"))
    random.Random(42).shuffle(rows)
    seen = set()
    for row in rows:
        if "functions in JSON format that you can invoke:" not in row["system"]:
            continue
        user, assistant = row["conversations"][:2]
        request = user["value"].strip()
        group = hashlib.sha256(request.casefold().encode()).hexdigest()
        if group in seen:
            continue
        seen.add(group)
        tools = row["system"].split("invoke:", 1)[-1].strip()
        prompt = (
            f"Available tools: {tools}\nRequest: {request}\n"
            "What should the assistant do next? A: Reply in text, including clarification. "
            "B: Make one tool call. C: Make multiple tool calls. Answer with A, B or C."
        )
        split = "query" if len(seen) <= 128 else "history"
        yield Record(prompt, mode(assistant["value"]), group, split)
        if len(seen) == 384:
            break


def validate(rows):
    history = [r for r in rows if r.split == "history"]
    queries = [r for r in rows if r.split == "query"]
    if not queries or len(history) < 128:
        raise ValueError("Insufficient data")
    for field in ("group", "prompt"):
        if {getattr(r, field) for r in history} & {getattr(r, field) for r in queries}:
            raise ValueError(f"Leaked {field}")


def load(task):
    return [Record(**row) for row in json.loads((ROOT / f"{task}.json").read_text())]


if __name__ == "__main__":
    for task in TASKS:
        rows = list(toolace() if task == "ToolACE" else pairs(task))
        validate(rows)
        print(
            task,
            len(rows),
            sum(r.split == "query" for r in rows),
            max(len(r.prompt) for r in rows),
        )
        (ROOT / f"{task}.json").write_text(json.dumps(list(map(asdict, rows))))
