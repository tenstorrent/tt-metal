# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CI-only route checks and aggregate timings. No request or response content is written."""

import asyncio
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
import time

import aiohttp


def observe():
    """Add passive route logging to the ephemeral CI checkout."""
    directory = Path(os.environ["PLUGIN_DIR"]) / "src/vllm_tt_plugin"
    # Apply the same prefill warmup correction to this 32-candidate baseline.
    runner = directory / "model_runner.py"
    source = runner.read_text()
    before = 'if hasattr(self.model, "already_warmed_up_prefill"):'
    assert source.count(before) == 1
    runner.write_text(source.replace(before,'if trace_prefill_mode and hasattr(self.model, "already_warmed_up_prefill"):'))
    for filename, anchor, code in (
        (
            "async_decode.py",
            "        self.count_decode_submission(model_input)",
            """
        _ks = [runner.requests[r].sampling_params.top_k for r in model_input.row_req_ids or []]
        if _ks:
            print(f"PATHB_DECODE {int(perform_device_sampling)} {len(_ks)} {min(_ks)} {max(_ks)}", flush=True)""",
        ),
        (
            "model_runner.py",
            '        synchronous extraction path.\n        """',
            """
        print(f"PATHB_PREFILL {int(model_input.perform_device_sampling)} {sum(batch_size_per_dp)}", flush=True)""",
        ),
    ):
        path = directory / filename
        source = path.read_text()
        assert source.count(anchor) == 1, (path, "missing or ambiguous observation location")
        patched = source.replace(anchor, anchor + code)
        compile(patched, str(path), "exec")
        path.write_text(patched)


async def request(client, model, rng, tokens, params):
    body = dict(
        model=model,
        prompt=[rng.randrange(1000, 30000) for _ in range(128)],
        add_special_tokens=False,
        max_tokens=tokens,
        ignore_eos=True,
        stream=True,
        stream_options={"include_usage": True},
        return_token_ids=True,
        **{"temperature": 1.0, "top_p": 1.0, **params},
    )
    times = []
    usage = finish = None
    async with client.post("http://localhost:8000/v1/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.content:
            line = line.strip()
            if not line:
                continue
            assert line.startswith(b"data:")
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            assert "error" not in event and "choices" in event
            usage = event.get("usage") or usage
            for choice in event["choices"]:
                assert choice["index"] == 0 and finish is None
                finish = choice.get("finish_reason")
                ids = choice["token_ids"]
                assert len(ids) <= 1, "Multiple tokens in one streaming frame"
                for token_id in ids:
                    assert 0 <= token_id < 262144, ("INVALID_ID", len(times), token_id)
                    times.append(time.monotonic())
        else:
            raise RuntimeError("Missing completion marker")
    assert finish == "length" and len(times) == usage["completion_tokens"] == tokens
    return times


def audit(log, n, tokens, expected_k, device):
    import re
    # The API and the model worker share stdout. Access lines can begin
    # immediately after a complete route record and before its newline.
    prefills = [tuple(map(int, row)) for row in re.findall(r"PATHB_PREFILL ([01]) (\d+)", log)]
    decodes = [tuple(map(int, row)) for row in re.findall(r"PATHB_DECODE ([01]) (\d+) (-?\d+) (-?\d+)", log)]
    assert sum(count for _, count in prefills) == n and all(bool(route) == device for route, _ in prefills), prefills
    assert sum(count for _, count, _, _ in decodes) == n * (tokens - 1), decodes
    for route, count, lo, hi in decodes:
        assert bool(route) == device, (device, route, lo, hi)
        assert 0 < count <= n
        if expected_k is not None:
            assert lo == hi and (lo == expected_k or (expected_k == 0 and lo in (0, -1))), (lo, hi, expected_k)
    return dict(
        host_prefill_steps=sum(1 - step[0] for step in prefills), device_prefill_steps=sum(step[0] for step in prefills),
        host_decode_steps=sum(1 - step[0] for step in decodes),
        device_decode_steps=sum(step[0] for step in decodes),
        peak_decode_rows=max(step[1] for step in decodes),
        observed_k=sorted({step[2] for step in decodes}),
    )


async def exercise(model, default, mode):
    server_log = Path(os.environ["FILE_SERVER_LOG"])
    rng = random.Random(421)
    assert mode in ("stock", "bounded")
    cases = [
        ("default", {}),
        ("greedy", {"temperature": 0.0}),
        ("k32", {"top_k": 32}),
        ("k33", {"top_k": 33}),
        ("k64", {"top_k": 64, "top_p": 0.95}),
        ("k65", {"top_k": 65}),
        ("p90", {"top_k": 0, "top_p": 0.9}),
        ("unfiltered", {"top_k": 0}),
        ("min_p", {"top_k": 32, "min_p": 0.05}),
    ]
    n = 8
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=180)) as client:
        for case, params in cases:
            print("G4_LAYOUT_CASE",case,flush=True)
            expected_k = params.get("top_k", default) if case != "greedy" else None
            device = case != "min_p" and (mode == "stock" or expected_k is None or 1 <= expected_k <= 32)
            for rep, tokens in enumerate((4, 32, 32, 32)):
                start = server_log.stat().st_size
                t0 = time.monotonic()
                results = await asyncio.gather(*(request(client, model, rng, tokens, params) for _ in range(n)))
                elapsed = time.monotonic() - t0
                with server_log.open("rb") as f:
                    f.seek(start)
                    lines = f.read().decode(errors="replace")
                    observed = audit(lines, n, tokens, expected_k, device)
                if rep:
                    result = dict(
                        model=model,
                        mode=mode,
                        server_k=default,
                        case=case,
                        rep=rep,
                        clients=n,
                        tokens=n * tokens,
                        output_tps=round(n * tokens / elapsed, 3),
                        tpot_ms=round(median([(x[-1] - x[0]) * 1000 / (tokens - 1) for x in results]), 3),
                        itl_ms=round(median([(b - a) * 1000 for x in results for a, b in zip(x, x[1:])]), 3),
                        **observed,
                    )
                    print("PATHB_RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "observe":
        observe()
    else:
        asyncio.run(exercise(sys.argv[1], int(sys.argv[2]), sys.argv[3]))
