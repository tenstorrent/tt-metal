# bf8b_dm_decode exactness: every (shared exponent, datum byte) pair of bfloat8_b, through the DM decode.
#
# The host packer emits only the byte patterns real values round to, so the crafted tensor is written raw:
# 64 bfp8 tiles whose 4096 groups cover all 256 exponents x all 256 datum bytes (group G: exponent G // 16,
# datums (G % 16) * 16 + 0..15), copied byte for byte into a bfloat8_b TILE tensor by kernels/raw_copy.cpp.
# The reference is the host's rendering of that tensor: ttnn.to_torch (unpack_bfp8_tiles_into_float_vec)
# then .to(torch.bfloat16), exactly helpers.host_bf8_rendering's read-back. A python model of the decode
# (decode_model) is checked against it too, so a host quirk shows up as such.
#
#   DM_EXACT_VARIANTS  JSON list {"name", "pd": "op"|"dm", "knobs"} (default: the op and the DM variants below)
# Run: scripts/run_safe_pytest.sh --run-all <this file> --import-mode=prepend
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import ttnn

importlib.import_module("ttnn.operations.g6_to_layout")
op_mod = sys.modules["ttnn.operations.g6_to_layout.g6_to_layout"]
import ttnn.operations.g6_to_layout.g6_to_layout_program_descriptor as op_pd

HERE = Path(__file__).resolve().parent
TILE_BYTES = 1088
FORCE = {"DM_DECODE_MAX_LIVE_DATUMS": 1 << 30}
DEFAULT_VARIANTS = [
    {"name": "op", "pd": "op"},
    {"name": "z3_split", "knobs": {**FORCE, "DM_DECODE_IMPL": 3, "DM_DECODE_DST": 2}},
    {"name": "z3_brisc", "knobs": {**FORCE, "DM_DECODE_IMPL": 3, "DM_DECODE_DST": 2, "DM_DECODE_SPLIT": False}},
    {
        "name": "lutl1_split",
        "knobs": {**FORCE, "DM_DECODE_IMPL": 0, "DM_DECODE_DST": 2, "DM_DEFINES": ["G6_DM_LUT_IN_L1"]},
    },
    {
        "name": "lutl1_brisc_d0",
        "knobs": {
            **FORCE,
            "DM_DECODE_IMPL": 0,
            "DM_DECODE_DST": 0,
            "DM_DECODE_SPLIT": False,
            "DM_DEFINES": ["G6_DM_LUT_IN_L1"],
        },
    },
    {"name": "clz_split_d1", "knobs": {**FORCE, "DM_DECODE_IMPL": 2, "DM_DECODE_DST": 1}},
    {"name": "arith_split", "knobs": {**FORCE, "DM_DECODE_IMPL": 1, "DM_DECODE_DST": 2}},
    {"name": "z3_r3", "knobs": {**FORCE, "DM_DECODE_IMPL": 3, "DM_DECODE_DST": 2, "DM_DECODE_R3": True}},
]
VARIANTS = json.loads(os.environ["DM_EXACT_VARIANTS"]) if os.environ.get("DM_EXACT_VARIANTS") else DEFAULT_VARIANTS

# (id, logical shape, placement): placement None = L1 interleaved (R3), else (layout, grid, shard shape).
PLACEMENTS = [
    ("block8x8_1tile", (1, 1, 256, 256), ("BLOCK", ((0, 0), (7, 7)), (32, 32))),
    ("height4_2x8", (1, 1, 256, 256), ("HEIGHT", ((0, 0), (3, 0)), (64, 256))),
    ("block8x8_ragged", (1, 1, 250, 250), ("BLOCK", ((0, 0), (7, 7)), (32, 32))),
    ("height2_4x8_n2", (2, 1, 128, 256), ("HEIGHT", ((0, 0), (1, 0)), (128, 256))),
    ("l1_interleaved", (1, 1, 256, 256), None),
]

_PD = {}


def _load_pd(kind):
    if kind == "op":
        return op_pd
    if "dm" not in _PD:
        name = "g6_dm_exact_pd"
        spec = importlib.util.spec_from_file_location(name, HERE / "dm_program_descriptor.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        _PD["dm"] = module
    return _PD["dm"]


def crafted_tiles(num_tiles=64):
    """uint8 [num_tiles, 1088]: group G = 64 t + g has exponent (G // 16) % 256 and datums (G % 16) * 16 + c."""
    out = torch.zeros(num_tiles, TILE_BYTES, dtype=torch.uint8)
    for t in range(num_tiles):
        for g in range(64):
            G = 64 * t + g
            out[t, g] = (G // 16) % 256
            out[t, 64 + 16 * g : 64 + 16 * g + 16] = torch.arange(16, dtype=torch.uint8) + (G % 16) * 16
    return out


def decode_model(b, e):
    m = b & 0x7F
    sign = (b & 0x80) << 8
    if m == 0:
        return sign
    s = 0
    while (m << s) < 0x40:
        s += 1
    if s > e:
        return 0
    mant = ((m << s) << 1) & 0x7F
    ex = e - s
    if ex == 0xFF and mant:
        return 0xFFFF
    return sign | (ex << 7) | mant


def model_rendering(tiles, shape):
    """bf16 bits [N*H', W'] of the crafted tiles in row-major tile order over the padded 2-D view, cut to shape."""
    lead = 1
    for d in shape[:-2]:
        lead *= d
    H, W = shape[-2], shape[-1]
    Hp, Wp = -(-H // 32) * 32, -(-W // 32) * 32
    tr, tc = Hp // 32, Wp // 32
    full = torch.zeros(lead, Hp, Wp, dtype=torch.int32)
    k = 0
    for n in range(lead):
        for i in range(tr):
            for j in range(tc):
                raw = tiles[k].tolist()
                k += 1
                for r in range(32):
                    for c in range(32):
                        face = (r // 16) * 2 + (c // 16)
                        g = face * 16 + (r % 16)
                        full[n, i * 32 + r, j * 32 + c] = decode_model(raw[64 + 16 * g + (c % 16)], raw[g])
    return full[:, :H, :W].reshape(shape)


def raw_bfp8_tensor(device, tiles, shape):
    """A bfloat8_b TILE tensor in DRAM whose pages are `tiles` byte for byte."""
    words = tiles.contiguous().view(torch.int32)  # [n, 272]
    src = ttnn.from_torch(
        words, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    dst = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(shape)), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    core = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    rt = ttnn.RuntimeArgs()
    rt[0][0] = [src.buffer_address(), dst.buffer_address(), tiles.shape[0]]
    ct = (
        [0, TILE_BYTES]
        + ttnn.TensorAccessorArgs(src).get_compile_time_args()
        + ttnn.TensorAccessorArgs(dst).get_compile_time_args()
    )
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(HERE / "kernels" / "raw_copy.cpp"),
        core_ranges=core,
        compile_time_args=ct,
        runtime_args=rt,
        config=ttnn.ReaderConfigDescriptor(),
    )
    cb = ttnn.CBDescriptor(
        total_size=TILE_BYTES,
        core_ranges=core,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.bfloat16, page_size=TILE_BYTES)],
    )
    ttnn.generic_op([src, dst], ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[cb]))
    return dst


def _bits(t):
    return t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def _placed(device, dram, placement):
    if placement is None:
        return ttnn.to_memory_config(dram, ttnn.L1_MEMORY_CONFIG)
    layout, ((x0, y0), (x1, y1)), shard = placement
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])
    mem_layout = ttnn.TensorMemoryLayout.BLOCK_SHARDED if layout == "BLOCK" else ttnn.TensorMemoryLayout.HEIGHT_SHARDED
    spec = ttnn.ShardSpec(grid, list(shard), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.to_memory_config(dram, ttnn.MemoryConfig(mem_layout, ttnn.BufferType.L1, spec))


@pytest.mark.parametrize("pid,shape,placement", PLACEMENTS, ids=[p[0] for p in PLACEMENTS])
def test_dm_exact(device, monkeypatch, pid, shape, placement):
    tiles = crafted_tiles(64)
    dram = raw_bfp8_tensor(device, tiles, shape)
    host = ttnn.to_torch(dram).to(torch.bfloat16)
    host_bits = _bits(host).reshape(shape)
    model_bits = model_rendering(tiles, shape)
    differ = int((host_bits != model_bits).sum())
    print(f"\nEXACT {pid}: host rendering vs decode model: {differ} of {host_bits.numel()} differ")
    if differ:
        idx = (host_bits != model_bits).nonzero()[:5].tolist()
        print("   first:", [(i, hex(int(host_bits[tuple(i)])), hex(int(model_bits[tuple(i)]))) for i in idx])
    placed = _placed(device, dram, placement)
    placed_bits = _bits(ttnn.to_torch(placed).to(torch.bfloat16)).reshape(shape)
    assert int((placed_bits != host_bits).sum()) == 0, "the placement copy changed the bytes"
    nan_count = int((host_bits == 0xFFFF).sum())
    failures = []
    for variant in VARIANTS:
        with monkeypatch.context() as m:
            pd = _load_pd(variant.get("pd", "dm"))
            for key, value in variant.get("knobs", {}).items():
                m.setattr(pd, key, value)
            m.setattr(op_mod, "G6ToLayoutProgram", pd.G6ToLayoutProgram)
            m.setattr(op_mod, "compute_plan", pd.compute_plan)
            op_mod._PLAN_CACHE.clear()
            op_mod._PROGRAM_CACHE.clear()
            out = op_mod.g6_to_layout(placed, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
            plan = list(op_mod._PLAN_CACHE.values())[-1]
            got = _bits(ttnn.to_torch(out).to(torch.bfloat16)).reshape(shape)
            bad = got != host_bits
            count = int(bad.sum())
            where = ""
            if count:
                first = bad.nonzero()[:3].tolist()
                where = " first " + ", ".join(
                    f"{tuple(i)} got 0x{int(got[tuple(i)]):04X} want 0x{int(host_bits[tuple(i)]):04X}" for i in first
                )
            print(
                f"EXACT {pid} {variant['name']}: regime={plan.regime} dm_decode={getattr(plan, 'dm_decode', False)} "
                f"mismatches={count} of {got.numel()} (host NaNs {nan_count}){where}"
            )
            # Only a program that took the DM decode is held to every byte pattern (the packer path is exact on
            # the host packer's patterns only; the suite gates those).
            if count and getattr(plan, "dm_decode", False):
                failures.append(variant["name"])
            ttnn.deallocate(out)
        op_mod._PLAN_CACHE.clear()
        op_mod._PROGRAM_CACHE.clear()
    assert not failures, f"DM variants not bit-exact: {failures}"
