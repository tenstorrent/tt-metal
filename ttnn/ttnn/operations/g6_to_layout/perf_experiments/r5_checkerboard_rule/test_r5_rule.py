# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""r5_checkerboard_rule bench: R5/R6 (ROW_MAJOR bf16 -> TILE) NoC checkerboard x L1 pacing variants.

One process per run; every cell's variants are launched round-robin (order reversed every other round,
round 0 = compile/warm-up, discarded) and each launch is read back from the device profiler in-process.

    R5_CELLS=c49,c30 R5_VARIANTS=op,cbon-c780-grid-b32,cboff-c780-grid-b32 R5_ROUNDS=6 \
        scripts/run_safe_pytest.sh <this file> -k bench

    op      the op at HEAD (ttnn.operations.g6_to_layout), unpatched: the baseline
    stock   ttnn.to_layout (timed only)
    other   variant_program.Cfg names (see variant_program.py)

Gate: R5 (bf16 out) every variant's output is bit-identical to the input (input = uniform random 16-bit
patterns, NaN payloads, -0.0 and subnormals included); R6 (bf8b out) every variant's output is
bit-identical to the op's.
"""

import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("TT_METAL_DEVICE_PROFILER", "1")
os.environ.setdefault("TT_METAL_PROFILER_MID_RUN_DUMP", "1")
os.environ.setdefault("TT_METAL_PROFILER_CPP_POST_PROCESS", "1")
os.environ.setdefault("TT_METAL_LOGGER_LEVEL", "error")

import pytest

torch = pytest.importorskip("torch")
import ttnn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import variant_program as vp  # noqa: E402

import importlib  # noqa: E402

importlib.import_module("ttnn.operations.g6_to_layout")
op_mod = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
from ttnn.operations.g6_to_layout import g6_to_layout  # noqa: E402

from eval.golden_tests.g6_to_layout import feature_spec as spec  # noqa: E402
from eval.golden_tests.g6_to_layout import helpers  # noqa: E402

RUN_DIR = HERE / "runs"

_KEYS = {
    "kernel": "DEVICE KERNEL DURATION [ns]",
    "ncrisc": "DEVICE NCRISC KERNEL DURATION [ns]",
    "brisc": "DEVICE BRISC KERNEL DURATION [ns]",
    "trisc1": "DEVICE TRISC1 KERNEL DURATION [ns]",
}


def _read_programs(device):
    ttnn.ReadDeviceProfiler(device)
    per_chip = ttnn.get_latest_programs_perf_data()
    out = []
    for programs in (per_chip or {}).values():
        for program in programs:
            results = getattr(program, "program_analyses_results", None) or {}
            rec = {}
            for name, key in _KEYS.items():
                entry = results.get(key)
                if entry is not None:
                    rec[name] = float(entry.duration)
            if "kernel" in rec:
                out.append(rec)
    return out


def _scenario(case_id):
    # Synthetic cell: s<d0>x<d1>x...-<L1|DRAM>, an RM bf16 -> TILE call with the output in the input's buffer.
    if case_id.startswith("s"):
        # -L1, -DRAM: output in the input's buffer; -L1toDRAM, -DRAMtoL1: the other buffer.
        # A trailing -bf8: bfloat8_b output (R6 packer_tilize).
        parts = case_id[1:].split("-")
        dims, buf = parts[0], parts[1]
        src = buf.split("to")[0]
        base = dict(_scenario("c49" if src == "L1" else "c277"))
        base["shape"] = tuple(int(d) for d in dims.split("x"))
        base["case"] = case_id
        if "to" in buf:
            base["memory_config"] = ttnn.L1_MEMORY_CONFIG if buf.endswith("L1") else ttnn.DRAM_MEMORY_CONFIG
        if parts[2:] == ["bf8"]:
            base["out_dtype"] = ttnn.bfloat8_b
        return base
    want = int(case_id.lstrip("c"))
    for entry in spec.INPUTS:
        if entry[0]["case"] == want:
            return entry[0]
    raise KeyError(case_id)


def _bits(t):
    return t.contiguous().view(torch.int16)


def _random_bits(shape, seed):
    g = torch.Generator().manual_seed(seed)
    n = 1
    for d in shape:
        n *= d
    return (
        torch.randint(-32768, 32768, (n,), generator=g, dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
        .reshape(shape)
    )


_PROGRAMS = {}


def _run_variant(tt_x, cfg, key, kwargs):
    layout = ttnn.TILE_LAYOUT
    op_mod.validate(tt_x, layout, **kwargs)
    out_dtype = op_mod._output_dtype(tt_x, layout, kwargs.get("dtype"))
    out_mem = op_mod._output_memory_config(tt_x, kwargs.get("memory_config"))
    _, plan = op_mod._plan(tt_x, layout, out_dtype, out_mem)
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(tt_x.shape)), out_dtype, layout, tt_x.device(), out_mem)
    prog = _PROGRAMS.get(key)
    if prog is None:
        prog = vp.VariantProgram(plan, tt_x, out, cfg)
        _PROGRAMS[key] = prog
    return ttnn.generic_op([tt_x, out], prog.descriptor_for(tt_x, out)), prog.info


def _env_list(name, default):
    return [c.strip() for c in os.environ.get(name, default).split(",") if c.strip()]


@pytest.mark.parametrize("case_id", _env_list("R5_CELLS", "c49"))
def test_bench(device, case_id):
    scenario = _scenario(case_id)
    shape = tuple(scenario["shape"])
    assert scenario["layout"] == ttnn.ROW_MAJOR_LAYOUT and scenario["dtype"] == ttnn.bfloat16
    variants = _env_list("R5_VARIANTS", "op,cbon-c780-grid-b32,cboff-c780-grid-b32")
    rounds = int(os.environ.get("R5_ROUNDS", "6"))
    kwargs = helpers.op_kwargs(scenario)
    bf8_out = kwargs.get("dtype") == ttnn.bfloat8_b
    x = (
        torch.randn(shape, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(5))
        if bf8_out
        else _random_bits(shape, 5)
    )
    tt_x = helpers.create_ttnn_input_tensor(
        x,
        device,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=helpers.input_memory_config(scenario, device),
    )
    plan = op_mod.select_plan(tt_x, ttnn.TILE_LAYOUT, **kwargs)
    counts = [c["num_tiles"] for c in plan["cores"]]
    plan_s = (
        f"{plan['regime']} cores={plan['num_cores']} block={plan['block_rows_tiles']}x{plan['block_cols_tiles']} "
        f"tiles/core={min(counts)}..{max(counts)} in={scenario['buffer']} out={kwargs.get('memory_config', 'same')}"
    )
    print(f"\nR5PLAN {case_id} {shape} {plan_s}", flush=True)

    times = {v: [] for v in variants}
    spans = {v: [] for v in variants}
    infos = {}
    exact = {}
    for r in range(rounds + 1):
        order = variants if r % 2 == 0 else list(reversed(variants))
        for v in order:
            ttnn.synchronize_device(device)
            _read_programs(device)
            if v == "op":
                out = g6_to_layout(tt_x, ttnn.TILE_LAYOUT, **kwargs)
                info = {"op": True}
            elif v == "stock":
                out = ttnn.to_layout(tt_x, ttnn.TILE_LAYOUT, **kwargs)
                info = {"stock": True}
            else:
                out, info = _run_variant(tt_x, vp.Cfg.parse(v), (case_id, v), kwargs)
            ttnn.synchronize_device(device)
            progs = _read_programs(device)
            infos[v] = info
            if r > 0:
                times[v].append(sum(p["kernel"] for p in progs))
                if len(progs) == 1:
                    spans[v].append(progs[0])
            if r == 1 and v != "stock":
                got = ttnn.to_torch(out)
                if bf8_out:
                    exact[v] = _bits(got.to(torch.bfloat16).reshape(shape))
                else:
                    exact[v] = int((_bits(got.reshape(shape)) != _bits(x)).sum())
            ttnn.deallocate(out)
    if bf8_out:
        # R6: every variant against the op (or the first variant) bit for bit.
        ref = exact.get("op", exact.get(variants[0]))
        for v in list(exact):
            exact[v] = int((exact[v] != ref).sum())
    ttnn.deallocate(tt_x)

    RUN_DIR.mkdir(exist_ok=True)
    log = RUN_DIR / os.environ.get("R5_LOG", "bench.jsonl")
    lines = []
    base = statistics.median(times[variants[0]]) if times[variants[0]] else None
    for v in variants:
        med = statistics.median(times[v]) if times[v] else float("nan")
        sp = spans[v]
        nc = statistics.median([p.get("ncrisc", 0) for p in sp]) if sp else 0
        br = statistics.median([p.get("brisc", 0) for p in sp]) if sp else 0
        rec = {
            "t": time.time(),
            "case": case_id,
            "shape": shape,
            "variant": v,
            "median_ns": med,
            "ns": times[v],
            "ncrisc": nc,
            "brisc": br,
            "mismatch": exact.get(v),
            "info": infos.get(v),
            "plan": plan_s,
        }
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        rel = f"{med / base:.3f}" if base else "-"
        lines.append(
            f"R5RES {case_id:6s} {v:24s} med={med:10.0f} rel={rel} min={min(times[v]) if times[v] else 0:10.0f} "
            f"max={max(times[v]) if times[v] else 0:10.0f} nc={nc:8.0f} br={br:8.0f} mism={exact.get(v)} info={infos.get(v)}"
        )
    print("\n" + "\n".join(lines), flush=True)
    for v in variants:
        if v != "stock":
            assert exact.get(v) == 0, f"{v} not bit-exact on {case_id}: {exact.get(v)}"
