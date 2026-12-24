# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""FDC model tier config: load and strictly validate, all errors at once, before any device work."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from tests.fdc.model_tier.load_plan import PATTERNS, STAGES, TESTS

TOP_FIELDS = ("version", "stage", "half", "load", "hang_secs", "reset", "modes", "thresholds", "kv_cache_rows", "tests")
LOAD_FIELDS = ("pattern", "hot_chip", "hot_ubb", "hot_bias", "seed")
RESET_FIELDS = ("cmd", "tries", "timeout_s")
MODE_FIELDS = {
    "collect": ("timeout_s",),
    "smoke": ("duration_s", "timeout_s", "determinism_reps"),
    "soak": ("duration_s", "timeout_s", "progress_s"),
}
THRESHOLD_FIELDS = ("pcc_min", "hot_share_min", "avg_max_over_mean")
TEST_FIELDS = ("id", "indexer")
HALVES = ("top", "bottom")

# The indexer control each layer allows: GLM-5.3-L7 is a shared layer (no own indexer, takes injected picks);
# Kimi-K3.1 refuses injected indices; Kimi-K3.1-L1 has no indexer.
INDEXER = {"glm-5.3-l6": "crafted", "glm-5.3-l7": "injected", "kimi-k3.1-l1": "none", "kimi-k3.1-l3": "crafted"}
# sparse_kv_full_layers_from of the model (glm_5_3_config.py, kimi_k3_1_config.py): a full indexer layer dispatches
# only from a chunk start at or past it. Shared layers dispatch from any start. The test asserts the model's value.
DISPATCH_FROM = {"glm-5.3-l6": 165 * 1024, "kimi-k3.1-l3": 256000}
# top-k 2,048 picks all on one 8x4 chip need >= 2,048 prefix rows there: 2,048 x 32 chips.
MIN_PREFIX = 2048 * 32
# Cache rows: a multiple of chips x KV stripe on 8x4 (5,120) and 4x4 (2,560), of 8,192 and of the dispatch plan
# chunk (512): lcm = 40,960.
KV_CACHE_ROWS_MULTIPLE = 40960
TBD_ID = "<node id, TBD>"


class ConfigError(Exception):
    def __init__(self, errors: list[str]):
        super().__init__("\n".join(errors))
        self.errors = errors


@dataclass
class Config:
    path: Path
    sha256: str
    data: dict

    def mode(self, name: str) -> dict:
        return self.data["modes"][name]

    def test(self, key: str) -> dict:
        return self.data["tests"][key]


def _fields(where: str, obj, required: tuple, optional: tuple = ()) -> list[str]:
    if not isinstance(obj, dict):
        return [f"{where}: must be an object"]
    errors = [f"{where}: unknown field {k!r}" for k in obj if k not in required + optional]
    return errors + [f"{where}: missing field {k!r}" for k in required if k not in obj]


def _int(where: str, v, minimum: int = 1) -> list[str]:
    if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
        return [f"{where}: must be an integer >= {minimum}, got {v!r}"]
    return []


def _num(where: str, v, low: float, high: float | None = None, low_open: bool = False) -> list[str]:
    ok = not isinstance(v, bool) and isinstance(v, (int, float))
    ok = ok and (v > low if low_open else v >= low) and (high is None or v <= high)
    if not ok:
        span = f"{'(' if low_open else '['}{low}, {high if high is not None else 'inf'}]"
        return [f"{where}: must be a number in {span}, got {v!r}"]
    return []


def _check_load(raw: dict, stage) -> list[str]:
    load = raw.get("load")
    errors = _fields("load", load, LOAD_FIELDS)
    if errors:
        return errors
    if load["pattern"] not in PATTERNS:
        errors.append(f"load.pattern: {load['pattern']!r} is not one of {', '.join(PATTERNS)}")
    hc = load["hot_chip"]
    if not (isinstance(hc, list) and len(hc) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in hc)):
        errors.append(f"load.hot_chip: must be [row, col], got {hc!r}")
    elif stage and not (0 <= hc[0] < stage.rows and 0 <= hc[1] < stage.cols):
        errors.append(f"load.hot_chip: {hc} is outside the {stage.name} mesh")
    errors += _int("load.hot_ubb", load["hot_ubb"], 0)
    errors += _num("load.hot_bias", load["hot_bias"], 0, low_open=True)
    errors += _int("load.seed", load["seed"], 0)
    return errors


def _check_modes(modes) -> list[str]:
    errors = _fields("modes", modes, tuple(MODE_FIELDS))
    if errors:
        return errors
    for name, fields in MODE_FIELDS.items():
        where = f"modes.{name}"
        m = modes[name]
        sub = _fields(where, m, fields)
        if sub:
            errors += sub
            continue
        for f in fields:
            errors += _int(f"{where}.{f}", m[f])
        valid = not any(_int(f, m[f]) for f in fields)
        if valid and "duration_s" in m and m["timeout_s"] <= m["duration_s"]:
            errors.append(f"{where}: timeout_s {m['timeout_s']} must be > duration_s {m['duration_s']}")
    return errors


def _check_tests(tests, kv_rows) -> list[str]:
    errors = _fields("tests", tests, tuple(TESTS))
    if errors:
        return errors
    max_chunk = max(s.chunk for s in STAGES.values())
    for key in TESTS:
        where = f"tests.{key}"
        t = tests[key]
        steered = INDEXER[key] != "none"
        sub = _fields(where, t, TEST_FIELDS + (("prefix_tokens",) if steered else ()))
        if sub:
            errors += sub
            continue
        tid = t["id"]
        # exact node ids only: -k / -m substring selection picks wrong params
        if not isinstance(tid, str) or tid == TBD_ID or "::" not in tid or any(c.isspace() for c in tid):
            errors.append(f"{where}.id: must be an exact pytest node id 'path.py::name[param]', got {tid!r}")
        elif not tid.split("::")[0].endswith(".py"):
            errors.append(f"{where}.id: {tid!r} does not name a .py file")
        if t["indexer"] != INDEXER[key]:
            errors.append(f"{where}.indexer: must be {INDEXER[key]!r} for this layer, got {t['indexer']!r}")
        if not steered:
            continue
        p = t["prefix_tokens"]
        sub = _int(f"{where}.prefix_tokens", p, MIN_PREFIX)
        if sub:
            errors += sub
            continue
        chunks = sorted({s.chunk for s in STAGES.values()})
        if any(p % c for c in chunks):
            errors.append(f"{where}.prefix_tokens: {p} must be a multiple of every stage chunk {chunks}")
        if key in DISPATCH_FROM and p < DISPATCH_FROM[key]:
            errors.append(
                f"{where}.prefix_tokens: {p} is below the dispatch start {DISPATCH_FROM[key]}: picks would not drive dispatch"
            )
        if isinstance(kv_rows, int) and p + max_chunk > kv_rows:
            errors.append(f"{where}.prefix_tokens: {p} + chunk {max_chunk} exceeds kv_cache_rows {kv_rows}")
    return errors


def _validate(raw) -> list[str]:
    errors = _fields("config", raw, TOP_FIELDS)
    if errors:
        return errors
    if raw["version"] != 1:
        errors.append(f"version: must be 1, got {raw['version']!r}")
    stage = STAGES.get(raw["stage"])
    if stage is None:
        errors.append(f"stage: {raw['stage']!r} is not one of {', '.join(STAGES)}")
    if raw["half"] not in HALVES:
        errors.append(f"half: {raw['half']!r} is not one of {', '.join(HALVES)}")
    errors += _check_load(raw, stage)
    errors += _int("hang_secs", raw["hang_secs"])
    reset = raw["reset"]
    sub = _fields("reset", reset, RESET_FIELDS)
    if sub:
        errors += sub
    else:
        if not isinstance(reset["cmd"], str) or not reset["cmd"].strip():
            errors.append("reset.cmd: must be a non-empty string")
        errors += _int("reset.tries", reset["tries"])
        errors += _int("reset.timeout_s", reset["timeout_s"])
    errors += _check_modes(raw["modes"])
    th = raw["thresholds"]
    sub = _fields("thresholds", th, THRESHOLD_FIELDS)
    if sub:
        errors += sub
    else:
        errors += _num("thresholds.pcc_min", th["pcc_min"], 0, 1, low_open=True)
        errors += _num("thresholds.hot_share_min", th["hot_share_min"], 0, 1, low_open=True)
        errors += _num("thresholds.avg_max_over_mean", th["avg_max_over_mean"], 1)
    kv = raw["kv_cache_rows"]
    sub = _int("kv_cache_rows", kv)
    errors += sub
    if not sub and kv % KV_CACHE_ROWS_MULTIPLE:
        errors.append(f"kv_cache_rows: {kv} must be a multiple of {KV_CACHE_ROWS_MULTIPLE}")
    errors += _check_tests(raw["tests"], kv if not sub else None)
    return errors


def load(path: Path) -> Config:
    path = Path(path)
    data = path.read_bytes()
    try:
        raw = json.loads(data)
    except json.JSONDecodeError as e:
        raise ConfigError([f"{path}: {e}"]) from e
    errors = _validate(raw)
    if errors:
        raise ConfigError(errors)
    return Config(path=path, sha256=hashlib.sha256(data).hexdigest(), data=raw)
