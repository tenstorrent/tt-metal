"""Data and reporting shared by the NemoChonk evals."""

import json
import math
import os
import unicodedata
import urllib.request
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = json.loads((HERE / "tasks.json").read_text())
SAMPLING = {"reasoning_effort": "max", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005}


def snapshot(section, repo, filename):
    default_cache = Path("~/.cache/huggingface/hub").expanduser()
    config_cache = Path(
        os.environ.get("HF_HUB_CACHE", Path(os.environ.get("HF_HOME", default_cache.parent)) / "hub")
    ).expanduser()
    relative = Path(f"datasets--{repo.replace('/', '--')}") / "snapshots" / TASKS[section]["revision"] / filename
    chosen = config_cache / relative
    if not chosen.exists() and (default_cache / relative).exists():
        return default_cache / relative
    return chosen


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def score(rows, key="correct"):
    levels = defaultdict(list)
    for row in rows:
        levels[row["level"]].append(row)
    return {"overall": interval(rows, key), "by_difficulty": {k: interval(v, key) for k, v in levels.items()}}


def interval(rows, key):
    n = len(rows)
    if not n:
        return {"correct": 0, "n": 0, "rate": None, "wilson_95": None}
    k = sum(row[key] for row in rows)
    p = k / n
    z = 1.95996398454
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    width = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return {
        "correct": k,
        "n": n,
        "rate": p,
        "wilson_95": [0.0 if k == 0 else max(0.0, center - width), 1.0 if k == n else min(1.0, center + width)],
    }


def anomaly_flags(text):
    """Conservative candidates for inspection of content or reasoning."""
    flags = []
    if "\ufffd" in text or any(ord(char) < 32 and char not in "\n\r\t" for char in text):
        flags.append("invalid_characters")
    if any(marker in text for marker in ("[THINK]", "[/THINK]", "<|assistant|>", "<|endoftext|>")):
        flags.append("literal_control_marker")
    non_ascii_letters = sum(
        char.isalpha() and not char.isascii() and "LATIN" not in unicodedata.name(char, "") for char in text
    )
    if non_ascii_letters >= 24 and non_ascii_letters / sum(char.isalpha() for char in text) >= 0.2:
        flags.append("non_latin_text")
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= 24]
    if any(lines[i] == lines[i - 1] == lines[i - 2] for i in range(2, len(lines))):
        flags.append("consecutive_repeated_lines")
    return flags


def collect_metrics(api_base, path):
    url = api_base.rstrip("/").removesuffix("/v1") + "/metrics"
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            raw = response.read().decode()
    except OSError:
        return {}
    path.write_text(raw)
    counters = defaultdict(float)
    for line in raw.splitlines():
        if not line.startswith("vllm:"):
            continue
        # Labels may contain spaces in quoted model names. rsplit separates the
        # value from the entire metric and label expression.
        metric, value = line.rsplit(maxsplit=1)
        counters[metric.partition("{")[0]] += float(value)
    return counters


def counter_delta(before, after, counter):
    if counter in before and counter in after and after[counter] >= before[counter]:
        return after[counter] - before[counter]
    return None


def token_counts(usages):
    cached_detail = [(usage.get("prompt_tokens_details") or {}).get("cached_tokens") for usage in usages]
    return {
        "prompt_tokens": sum(usage.get("prompt_tokens") or 0 for usage in usages),
        "output_tokens": sum(usage.get("completion_tokens") or 0 for usage in usages),
        "cached_prompt_tokens": sum(cached_detail) if usages and None not in cached_detail else None,
    }
