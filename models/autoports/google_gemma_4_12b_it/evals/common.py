"""Shared pins and helpers for the evals (no ttnn, no vLLM import).

Everything that changes a score is pinned here and written next to each result
(flags.json) by run_eval.py; results from different pins are not comparable.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

EVALS_DIR = Path(__file__).resolve().parent
MODEL_DIR = EVALS_DIR.parent
WORK = Path(os.environ.get("EVALS_WORK", "/home/ttuser/bringup-gemma4-12b-p150/work/evals"))
KIT_TASKS = Path(
    os.environ.get(
        "EVALS_TASKS_JSON",
        "/home/ttuser/bringup-gemma4-12b-p150/runs/gemma4-12b-p150/kit/skills/evals/tasks.json",
    )
)
SERVED_MODEL_NAME = "google/gemma-4-12B-it"
HF_SNAPSHOT = (
    "/home/ttuser/bringup-gemma4-12b-p150/hf/hub/models--google--gemma-4-12B-it/snapshots/"
    "43c9d014b231474fa7212dbb48a762566c2b255d"
)

# Card sampling (README "Best Practices" and generation_config.json): the card gives no other.
CARD_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
# Thinking: Gemma 4 turns thinking on with `<|think|>` at the start of the system turn; the chat template
# does it for enable_thinking=true. Technical report Table 5: "All models are in thinking mode unless
# explicitly stated" (GPQA Diamond and Tau2 are not marked non-thinking).
THINKING_ON = {"enable_thinking": True}
THINKING_OFF = {"enable_thinking": False}


def load_tasks_json() -> dict:
    return json.loads(KIT_TASKS.read_text())


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (returns fractions)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fmt_ci(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    if n == 0:
        return "n=0"
    return f"{100 * k / n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] (k={k}, n={n})"


def endpoint_base(endpoint: str) -> str:
    """Normalise to the OpenAI base URL ending in /v1."""
    e = endpoint.rstrip("/")
    for suffix in ("/chat/completions", "/completions"):
        if e.endswith(suffix):
            e = e[: -len(suffix)]
    if not e.endswith("/v1"):
        e += "/v1"
    return e


def api_key() -> str:
    return os.environ.get("OPENAI_API_KEY", "EMPTY")
