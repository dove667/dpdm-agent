"""Measure how often the preferred action has fewer arguments in each split."""

from .data import load
from .structure import ARGUMENT_COLUMNS, pair_counts


def audit(rows):
    smaller = larger = ties = 0
    for row in rows:
        counts = pair_counts(row.prompt)
        a, b = (counts[i] for i in ARGUMENT_COLUMNS)
        if a == b:
            ties += 1
        elif (a > b) == row.label:
            smaller += 1
        else:
            larger += 1
    return smaller, larger, ties


if __name__ == "__main__":
    for task in ("bfcl", "ToolSandbox"):
        for split in ("history", "query"):
            rows = [row for row in load(task) if row.split == split]
            smaller, larger, ties = audit(rows)
            expected = (smaller + 0.5 * ties) / len(rows)
            print(
                f"{task} {split}: fewer={smaller}, more={larger}, ties={ties}, "
                f"expected accuracy with random ties={expected:.2%}"
            )
