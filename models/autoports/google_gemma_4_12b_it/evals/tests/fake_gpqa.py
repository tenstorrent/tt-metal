"""Synthetic stand-in for gpqa_diamond.csv (same columns, 198 rows, the tasks.json record ids at their rows).

Used only to test the tooling: the real dataset is gated. Questions are arithmetic puzzles, not GPQA content.
"""

import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

LEVELS = ["Easy undergraduate level", "Hard undergraduate level", "Hard graduate level"]
DOMAINS = ["Chemistry", "Physics", "Biology"]


def write(path):
    t = common.load_tasks_json()["gpqa"]["gpqa10"]
    ids = {g["row"]: (g["record_id"], g["level"]) for g in t}
    rng = random.Random(1)
    cols = [
        "Record ID",
        "Question",
        "Correct Answer",
        "Incorrect Answer 1",
        "Incorrect Answer 2",
        "Incorrect Answer 3",
        "High-level domain",
        "Subdomain",
        "Question Difficulty_EV_1",
        "Question Difficulty_EV_2",
    ]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(198):
            rid, lvl = ids.get(i, (f"recFAKE{i:04d}", rng.choice(LEVELS)))
            a, b = rng.randint(2, 99), rng.randint(2, 99)
            ans = a * b
            w.writerow(
                [
                    rid,
                    f"Synthetic question {i}: what is {a} times {b}?",
                    str(ans),
                    str(ans + 1),
                    str(ans - 7),
                    str(ans + 10),
                    rng.choice(DOMAINS),
                    "synthetic",
                    lvl,
                    lvl,
                ]
            )


if __name__ == "__main__":
    write(sys.argv[1])
