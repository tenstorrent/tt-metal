# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU measurements of page table handling for the pinned front-packed runner."""

import argparse
import ast
import json
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from ..tt.hybrid_layout import GROUPS, VISIT_COUNT, check_pages, group_tables

CAPACITY = 16
LOCAL = 50016
VOCAB = 200058


def method(path, cls, name):
    # These pure methods live alongside TT imports. Select just their source
    # to keep the benchmark independent of device initialization.
    module = ast.parse(path.read_text())
    owner = next(x for x in module.body if isinstance(x, ast.ClassDef) and x.name == cls)
    target = next(x for x in owner.body if isinstance(x, ast.FunctionDef) and x.name == name)
    target.decorator_list = []
    code = "from __future__ import annotations\n" + ast.unparse(target)
    scope = dict(np=np, torch=torch, GROUPS=GROUPS)
    exec(compile(code, str(path), "exec"), scope)
    return scope[name]


def methods():
    plugin = Path(__file__).resolve().parents[5] / "vllm-tt-plugin/src/vllm_tt_plugin"
    decoder = Path(__file__).resolve().parents[1] / "tt/decoder/graph.py"
    return SimpleNamespace(
        rows=method(plugin / "input_batch.py", "InputBatch", "block_tables_for_rows"),
        expand=method(plugin / "model_runner.py", "TTModelRunner", "_block_tables_per_layer"),
        changed=method(plugin / "async_decode.py", "TTAsyncDecodeController", "_page_tables_changed"),
        clone=method(plugin / "async_decode.py", "TTAsyncDecodeController", "_clone_page_tables"),
        update=method(decoder, "Plan", "update_pages"),
    )


def measure(fn, count):
    for _ in range(5):
        fn()
    samples = []
    for _ in range(count):
        begin = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - begin) / 1000)
    return round(statistics.median(samples), 2)


def table_cost(api, width, n, count):
    live = min(width, 257)
    arrays = []
    for g in range(GROUPS):
        data = torch.full((CAPACITY, width), -1, dtype=torch.int32)
        # Full group shares a complete 32K prefix, all tail IDs distinct.
        # Each local group keeps nine pages per row, with null old entries.
        if g < GROUPS - 1:
            data[:, : live - 9] = 0
            begin = live + CAPACITY + g * 9 * CAPACITY
            data[:, live - 9 : live] = torch.arange(begin, begin + 9 * CAPACITY).reshape(CAPACITY, 9)
        else:
            data[:, : live - 1] = torch.arange(1, live)
            data[:, live - 1] = torch.arange(live, live + CAPACITY)
        arrays.append(
            SimpleNamespace(get_cpu_tensor=lambda data=data: data, num_blocks_per_row=np.full(CAPACITY, live))
        )
    batch = SimpleNamespace(block_table=SimpleNamespace(block_tables=arrays))
    runner = SimpleNamespace(
        _layer_to_group_idx=[i % GROUPS for i in range(VISIT_COUNT)],
        tt_max_batch_size=CAPACITY,
        max_num_blocks_per_req=width,
    )
    active = list(range(n))

    def build(padded):
        groups = api.rows(batch, active, width)
        if padded and n < CAPACITY:
            groups = [torch.cat([bt, torch.zeros(CAPACITY - n, width, dtype=bt.dtype)], dim=0) for bt in groups]
        return SimpleNamespace(block_tables_per_group=groups, block_tables_per_layer=api.expand(runner, groups))

    wire = build(True)
    state = SimpleNamespace(_submitted_page_tables=api.clone(wire))

    def resident():
        current = build(True)
        return api.changed(state, current)

    assert not resident()
    assert len({t.data_ptr() for t in wire.block_tables_per_layer}) == GROUPS
    # A change limited to a single local group must still trigger a refresh.
    changed = build(True)
    changed.block_tables_per_group[3][0, live - 1] = 1101
    assert api.changed(state, changed)
    pos = torch.full((n,), 128 * (live - 1), dtype=torch.int32)
    plan = SimpleNamespace(
        hybrid=True, tables=list(range(GROUPS)), table_shape=(1 if n == 1 else CAPACITY, width), _copy=lambda a, b: None
    )

    def refresh():
        packed = group_tables(wire.block_tables_per_layer, CAPACITY)[active]
        check_pages(packed, pos, 1552)
        api.update(plan, packed)

    def short():
        current = build(False)
        return api.changed(narrow_state, current)

    narrow = build(False)
    narrow_state = SimpleNamespace(_submitted_page_tables=api.clone(narrow))
    assert not short()
    return dict(
        width=width,
        active=n,
        wire_us=measure(resident, count),
        short_us=measure(short, count),
        refresh_us=measure(refresh, count),
        expand_us=measure(lambda: api.expand(runner, narrow.block_tables_per_group), count),
        clone_us=measure(lambda: api.clone(wire), count),
        short_tables=len({t.data_ptr() for t in narrow.block_tables_per_layer}),
    )


def host_logits(rows, count):
    data = torch.randn((4 * rows, LOCAL), generator=torch.Generator().manual_seed(312))

    def current():
        return data.reshape(4, rows, LOCAL).transpose(0, 1).reshape(rows, -1)[:, :VOCAB].contiguous()

    def trim_first():
        parts = list(data.reshape(4, rows, LOCAL).unbind())
        parts[-1] = parts[-1][:, : VOCAB - 3 * LOCAL]
        return torch.cat(parts, dim=1)

    assert torch.equal(current(), trim_first())
    full = current()[:, None, :]
    active = torch.arange(rows, dtype=torch.long)
    return dict(
        rows=rows,
        current_us=measure(current, count),
        trim_first_us=measure(trim_first, count),
        select_us=measure(lambda: full[active, -1, :], count),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, default=51)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    api = methods()
    print(json.dumps(dict(threads=args.threads, count=args.count, torch=torch.__version__)), flush=True)
    for width in (512, 2048, 8192):
        for n in (1, 4, 16):
            print(json.dumps(table_cost(api, width, n, args.count)), flush=True)
    for rows in (1, 4, 16):
        print(json.dumps(host_logits(rows, args.count)), flush=True)


if __name__ == "__main__":
    main()
