# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Release comparison after request retirement. Cache positions are absolute token offsets."""

import math
from collections.abc import Callable

from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import Bar, check
from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.glm_5_4.golden import Glm54Golden, products

# Screening limits until independent release prompts establish the error distribution.
# An exact scale doubling or an empty/unwritten history must fail even with perfect PCC.
TRUNK = Bar(pcc=0.82, nrmse=0.65, gain=0.35)
MTP = Bar(pcc=0.93, nrmse=0.42, gain=0.25)


def slices(start: int, end: int) -> dict[str, slice]:
    if end <= start:
        raise ValueError("empty comparison")
    result = {"all": slice(None), "first": slice(0, 1), "last": slice(-1, None)}
    for boundary in range((start // 5120 + 1) * 5120, end, 5120):
        i = boundary - start
        result[f"before-{boundary}"] = slice(i - 1, i)
        result[f"after-{boundary}"] = slice(i, i + 1)
    return result


def score(ref: Glm54Golden, config, read: Callable, token: int) -> dict:
    """Read one field at a time. Return diagnostics even when a numerical gate fails."""
    fields = products(config, ref.rows)
    failures, metrics = [], {}
    if token != ref.manifest["lookahead"]:
        failures.append(
            f"greedy {token} != {ref.manifest['lookahead']}, CPU top two "
            f"{ref.manifest['top2_ids']} / {ref.manifest['top2_logits']}"
        )
    for name, (start, width) in fields.items():
        actual = read(name, start, ref.rows)
        if actual.shape != (ref.rows - start, width) or not actual.is_floating_point() or not actual.isfinite().all():
            raise ValueError(f"invalid readback for {name}: {actual.shape}, {actual.dtype}")
        expected = ref.field(name, start)
        if not expected.isfinite().all():
            raise ValueError(f"nonfinite CPU field {name}")
        bar = MTP if name.startswith("mtp.") else TRUNK
        latent = config.kv_lora_rank
        parts = (
            {"": slice(None)}
            if name.endswith(".index")
            else {".latent": slice(None, latent), ".rope": slice(latent, None)}
        )
        for part, cols in parts.items():
            for label, rows in slices(start, ref.rows).items():
                key = f"{name}{part}.{label}"
                want, got = expected[rows, cols], actual[rows, cols]
                values, errors = check(key, want, got, bar)
                if not values or not all(math.isfinite(v) for v in values.values()):
                    errors.append(f"{key} missing or nonfinite metric")
                metrics[key] = dict(values, elements=want.numel())
                failures.extend(errors)
    return dict(metrics=metrics, failures=failures, token=token, rows=ref.rows, golden_id=ref.golden_id)


def require_report(report: dict, ref: Glm54Golden, config, trace: bool) -> None:
    """A missing rank, cache, metric, interval or threshold breach cannot count as a pass."""
    failures = report.get("failures")
    if isinstance(failures, list) and failures:
        raise ValueError(f"GLM54 rank 0 accuracy failed ({len(failures)} checks), first error {failures[0]}")
    for key, expected in dict(
        rank=0,
        slot=0,
        golden_id=ref.golden_id,
        identity=ref.identity,
        rows=ref.rows,
        trace=trace,
        token=ref.manifest["lookahead"],
        failures=[],
    ).items():
        if report.get(key) != expected:
            raise ValueError(f"invalid {key} in rank 0 report")
    for name, (start, width) in products(config, ref.rows).items():
        parts = (
            {"": width}
            if name.endswith(".index")
            else {".latent": config.kv_lora_rank, ".rope": config.qk_rope_head_dim}
        )
        bar = MTP if name.startswith("mtp.") else TRUNK
        for part, size in parts.items():
            for label in slices(start, ref.rows):
                key = f"{name}{part}.{label}"
                metrics = report.get("metrics", {}).get(key, {})
                if metrics.get("elements") != size * (ref.rows - start if label == "all" else 1):
                    raise ValueError(f"wrong sample count for {key}")
                if (
                    not all(math.isfinite(metrics.get(metric, math.nan)) for metric in ("pcc", "nrmse", "gain", "linf"))
                    or not bar.pcc <= metrics["pcc"] <= 1.00000000000001
                    or not 0 <= metrics["nrmse"] <= bar.nrmse
                    or abs(metrics["gain"] - 1) > bar.gain
                ):
                    raise ValueError(f"missing or failing metric for {key}")
