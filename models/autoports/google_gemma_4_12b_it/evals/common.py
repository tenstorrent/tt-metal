import json
import math
import os

TASKS = "/home/ttuser/bringup-gemma4-12b-p300/runs/gemma4-12b-p300/kit/skills/evals/tasks.json"
DATA = "/home/ttuser/bringup-gemma4-12b-p300/evals"
CARD_SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=64)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))


def write_result(path, d):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(d, open(path, "w"), indent=2)
    print("wrote", path)
