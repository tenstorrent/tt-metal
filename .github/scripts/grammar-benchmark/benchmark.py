# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Replay frozen JSON requests against a running vLLM chat server.

Run benchmark.py --help for client options. The server owns sampling placement.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import TypeAlias

import httpx
from jsonschema import Draft202012Validator, ValidationError
from openai import AsyncOpenAI, OpenAIError

DATA = Path(__file__).with_name("dataset")
EVENT = b"TT device grammar sampling active count="
Metrics: TypeAlias = dict[str, float | int | None]


@dataclass(frozen=True)
class Case:
    """One indexed request, with a validator shared across its schema."""

    index: int
    schema_id: str
    prompt: str
    validator: Draft202012Validator


@dataclass
class Result:
    """Observations for one stream, including partial output on failure."""

    index: int
    schema_id: str
    content: str = ""
    finish_reason: str | None = None
    error: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    itl_ms: list[float] = field(default_factory=list)
    e2e_ms: float = 0


async def main(argv: list[str] | None = None) -> int:
    """Write all observations and return nonzero for any failed request."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--grammar",
        required=True,
        choices=["host", "device"],
        help="Expected server placement, used only as a label",
    )
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--server-log", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    for name in ("concurrency", "repetitions", "max_tokens"):
        if (value := getattr(args, name)) < 1:
            parser.error(f"{name} must be positive, got {value}")

    cases, dataset_hash = _load()
    first_by_schema: dict[str, Case] = {}
    for case in cases:
        first_by_schema.setdefault(case.schema_id, case)
    warmup = list(first_by_schema.values())
    sampling = {
        "temperature": 0,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "max_completion_tokens": args.max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "extra_body": {
            "repetition_penalty": 1.0,
            "ignore_eos": False,
            "return_token_ids": True,
        },
    }
    config = {
        "model": args.model,
        "concurrency": args.concurrency,
        "repetitions": args.repetitions,
        "sampling": sampling,
        "requests": len(cases),
        "dataset_sha256": dataset_hash,
        "prompts_sha256": hashlib.sha256(json.dumps([c.prompt for c in cases]).encode()).hexdigest(),
    }
    runs = []
    async with AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY") or "unused",
        base_url=args.base_url.rstrip("/") + "/v1",
        max_retries=0,
    ) as client:

        async def submit(batch: list[Case]) -> list[Result]:
            """Keep at most concurrency requests live, retaining submission order."""
            pending = iter(batch)
            completed: list[Result] = []

            async def worker() -> None:
                """Claim another case immediately when a stream ends."""
                for case in pending:
                    completed.append(await _request(client, args.model, sampling, case))

            await asyncio.gather(*(worker() for _ in range(min(args.concurrency, len(batch)))))
            return sorted(completed, key=lambda x: x.index)

        primed = await submit(warmup)
        _validate(warmup, primed)
        for _ in range(args.repetitions):
            try:
                before = args.server_log.stat() if args.server_log else None
            except OSError:
                before = None
            start = perf_counter()
            results = await submit(cases)
            elapsed = perf_counter() - start
            events = _events(args.server_log, before) if before else None
            _validate(cases, results)
            metrics = _metrics(results, elapsed, events)
            placement = "unverified"
            if events:
                placement = "device observed" if args.grammar == "device" else "host label contradicted"
            runs.append(
                {
                    "metrics": metrics,
                    "placement": placement,
                    "requests": [asdict(result) for result in results],
                }
            )
            print(f"Run {len(runs)} ({placement}): {json.dumps(metrics)}")

    summary = {}
    for key in runs[0]["metrics"]:
        values = [r["metrics"][key] for r in runs if r["metrics"][key] is not None]
        summary[key] = {
            "mean": statistics.fmean(values) if values else None,
            "stddev": statistics.pstdev(values) if values else None,
        }
    report = {
        "config": config,
        "grammar": args.grammar,
        "warmup": [asdict(r) for r in primed],
        "runs": runs,
        "summary": summary,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return int(any(r.error for r in primed) or any(r["metrics"]["failures"] for r in runs))


def _load() -> tuple[list[Case], str]:
    """Hash both frozen files and render each schema into the user message."""
    source = (DATA / "schemas.json").read_bytes()
    rows = (DATA / "prompts.jsonl").read_bytes()
    validators = {}
    for name, entry in json.loads(source).items():
        schema = entry["schema"]
        Draft202012Validator.check_schema(schema)
        validators[name] = Draft202012Validator(schema)
    cases = []
    for index, line in enumerate(rows.splitlines()):
        row = json.loads(line)
        name = row["schema_id"]
        validator = validators[name]
        validator.validate(row["reference"])
        schema = json.dumps(validator.schema, separators=(",", ":"))
        prompt = f"Return only JSON matching this schema: {schema}\n{row['prompt']}"
        cases.append(Case(index, name, prompt, validator))
    return cases, hashlib.sha256(source + b"\0" + rows).hexdigest()


async def _request(client: AsyncOpenAI, model: str, sampling: dict, case: Case) -> Result:
    """Time token-bearing events independently from role and usage frames.

    Notes
    -----
    A bundled delta provides one arrival time. Omit unobservable gaps.
    """
    result = Result(case.index, case.schema_id)
    first = last = None
    first_count = 0
    token_count = 0
    content = []
    options = {
        **sampling["extra_body"],
        "structured_outputs": {"json": case.validator.schema},
    }
    start = perf_counter()
    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": case.prompt}],
            **{**sampling, "extra_body": options},
        )
        async with stream:
            async for chunk in stream:
                if chunk.usage:
                    counts = (chunk.usage.prompt_tokens, chunk.usage.completion_tokens)
                    if not all(type(n) is int and n > 0 for n in counts):
                        raise ValueError(f"Invalid usage counts {counts}")
                    result.input_tokens, result.output_tokens = counts
                for choice in chunk.choices:
                    if choice.index != 0 or result.finish_reason:
                        raise ValueError(f"Choice {choice.index} after {result.finish_reason}")
                    ids = getattr(choice, "token_ids", None)
                    if ids:
                        now = perf_counter()
                        if not isinstance(ids, list) or not all(type(token) is int for token in ids):
                            raise ValueError(f"Invalid token IDs {ids!r}")
                        token_count += len(ids)
                        if first is None:
                            first = now
                            first_count = len(ids)
                            result.ttft_ms = (now - start) * 1000
                        elif len(ids) == 1:
                            result.itl_ms.append((now - last) * 1000)
                        last = now
                    if choice.delta.content is not None:
                        if not isinstance(choice.delta.content, str):
                            raise ValueError("Expected a text delta")
                        content.append(choice.delta.content)
                    result.finish_reason = choice.finish_reason
    except (OpenAIError, httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    result.e2e_ms = (perf_counter() - start) * 1000
    result.content = "".join(content)
    if token_count > first_count:
        result.tpot_ms = (last - first) * 1000 / (token_count - first_count)
    if result.error is None:
        if result.finish_reason != "stop":
            result.error = f"Unexpected finish reason: {result.finish_reason}"
        elif result.output_tokens is None:
            result.error = "Missing or empty token usage"
        elif token_count != result.output_tokens:
            result.error = f"Received {token_count} IDs for {result.output_tokens} tokens"
    return result


def _reject_constant(value: str) -> None:
    """Reject the non-JSON NaN and infinity extensions of json.loads."""
    raise ValueError(f"Invalid JSON number {value}")


def _validate(cases: list[Case], results: list[Result]) -> None:
    """Check the complete JSON document outside the timed interval."""
    for case, result in zip(cases, results, strict=True):
        if result.error is None:
            try:
                case.validator.validate(json.loads(result.content, parse_constant=_reject_constant))
            except (ValueError, ValidationError, RecursionError) as exc:
                result.error = f"{type(exc).__name__}: {exc}"


def _events(path: Path, before: os.stat_result) -> int | None:
    """Count new lines, discarding evidence after log rotation or truncation."""
    try:
        with path.open("rb") as log:
            after = os.fstat(log.fileno())
            if not os.path.samestat(before, after) or after.st_size < before.st_size:
                return None
            log.seek(before.st_size)
            return log.read(after.st_size - before.st_size).count(EVENT)
    except OSError:
        return None


def _metrics(results: list[Result], elapsed: float, events: int | None) -> Metrics:
    """Pool observed token gaps and compute nearest-rank percentiles per run."""
    valid = sum(r.error is None for r in results)
    metrics: Metrics = {
        "elapsed_s": elapsed,
        "valid_pct": 100 * valid / len(results),
        "failures": len(results) - valid,
        "truncations": sum(r.finish_reason == "length" for r in results),
        "device_events": events,
        "output_tokens_per_s": sum(r.output_tokens or 0 for r in results) / elapsed,
        "valid_requests_per_s": valid / elapsed,
    }
    for key in (
        "input_tokens",
        "output_tokens",
        "ttft_ms",
        "tpot_ms",
        "e2e_ms",
        "itl_ms",
    ):
        if key == "itl_ms":
            values = sorted(t for r in results for t in r.itl_ms)
        else:
            values = sorted(v for r in results if (v := getattr(r, key)) is not None)
            metrics[key + "_mean"] = statistics.fmean(values) if values else None
        for p in (50, 95):
            metrics[f"{key}_p{p}"] = values[math.ceil(p * len(values) / 100) - 1] if values else None
    return metrics


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
