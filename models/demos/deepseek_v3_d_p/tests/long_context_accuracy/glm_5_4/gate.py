# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Validate the SC1 producer's actual retirements and the rank's post-request GLM-5.4 report."""

import argparse
import json
import re
from pathlib import Path


def check_retirements(log: str, rows: int) -> None:
    pattern = r"CHUNK_RETIRE slot=(\d+) start=(\d+) end=(\d+) first=\S+ retire=\S+ warmup=0 acks=(\d+) layers=(\S+)"
    seen = []
    for slot, start, end, count, spans in re.findall(pattern, log):
        seen.append((int(slot), int(start), int(end)))
        intervals = re.findall(r"(\d+)-(\d+)@", spans)
        if int(count) != 110 or sorted((int(a), int(b)) for a, b in intervals) != [(i, i + 1) for i in range(110)]:
            raise ValueError(f"invalid completion IDs for {start}..{end}")
    expected = [(0, x, min(x + 5120, rows)) for x in range(0, rows, 5120)]
    if not expected or seen != expected:
        raise ValueError(
            f"expected {len(expected)} ordered retirements on slot zero, saw {seen[:5]} ({len(seen)} total)"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("rows", type=int)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--golden-id")
    parser.add_argument("--trace", type=int, choices=(0, 1))
    args = parser.parse_args()
    log = args.log.read_text()
    check_retirements(log, args.rows)
    print(f"GLM54 COMPLETION GATE PASS chunks={(args.rows+5119)//5120} ids=0..109")
    if args.golden_id:
        from models.demos.common.prefill.long_context_accuracy import fp64_golden as registry
        from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.glm_5_4.golden import open_reference
        from models.demos.deepseek_v3_d_p.tests.long_context_accuracy.glm_5_4.score import require_report
        from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter

        adapter = GLM54Adapter()
        cache = adapter.weight_cache_path((8, 4))
        config = adapter.load_hf_config()
        ids = registry.open_golden(args.golden_id).token_ids()
        ref = open_reference(args.golden_id, config, json.loads((cache / "source.json").read_text()), ids)
        if len(ids) != args.rows or f"GLM54_PROMPT {ref.identity['token_source']}" not in log:
            raise ValueError("request disagrees with golden")
        if list(args.report.glob("rank*.json")) != [args.report / "rank0.json"]:
            raise ValueError("expected exactly the rank-0 verdict")
        require_report(json.loads((args.report / "rank0.json").read_text()), ref, config, bool(args.trace))
        print(f"GLM54 ACCURACY GATE PASS {ref.golden_id} rows={args.rows}")


if __name__ == "__main__":
    main()
