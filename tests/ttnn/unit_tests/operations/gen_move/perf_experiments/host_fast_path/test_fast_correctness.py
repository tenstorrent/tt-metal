"""Correctness of the host_fast_path candidate (gen_move_fast.gen_move) vs the op and the golden runner."""
import importlib
import os
import sys

import pytest
import torch
import ttnn

from eval.golden_tests.gen_move import helpers as H
from eval.golden_tests.gen_move import feature_spec as FS

sys.path.insert(0, os.path.dirname(__file__))
import gen_move_fast as F  # noqa: E402

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
PD = importlib.import_module("ttnn.operations.gen_move.gen_move_program_descriptor")

VARIANTS = [(False, False, False), (True, False, False), (False, True, False), (True, True, False), (True, True, True)]


def _set(variant):
    F.PREBUILT_DESC, F.RAW_BINDINGS = variant[:2]
    F.LEAN_KEY = variant[2] if len(variant) > 2 else True
    F._FAST.clear()


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: f"pre{int(v[0])}_raw{int(v[1])}_lean{int(v[2])}")
@pytest.mark.parametrize("case", range(len(FS.LOOSE_CASES)))
def test_golden_runner(case, variant, device, monkeypatch):
    """The golden runner's own exact checks (values, release, address, dtype/layout/mc) on the candidate."""
    _set(variant)
    c = FS.LOOSE_CASES[case]
    monkeypatch.setattr(H, "gen_move", F.gen_move)
    torch.manual_seed(case)
    H.run_gen_move(c["inputs"], dtype=c["dtype"], layout=c["layout"], device=device, extras=c["extras"])


def _bits(t):
    return t.to(torch.float32).contiguous().view(torch.int32)


def _one(fn, make, device):
    x, keep = make()
    ref = ttnn.to_torch(x)
    out = fn(x)
    assert not x.is_allocated()
    got = ttnn.to_torch(out)
    assert torch.equal(_bits(got), _bits(ref)), "values differ"
    res = (
        dict(G.last_plan()),
        str(out.tensor_topology()),
        out.buffer_address(),
        str(out.memory_config()),
        out.dtype,
        out.layout,
    )
    ttnn.deallocate(out)
    for k in keep:
        ttnn.deallocate(k)
    ttnn.synchronize_device(device)
    return res


def _sharded(shape, shard, layout, dtype, device, mem=ttnn.TensorMemoryLayout.BLOCK_SHARDED, grid=(8, 8)):
    from eval.sharding import shard_config

    mc = shard_config(
        shard,
        grid,
        mem,
        layout=layout,
        dtype=dtype,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        buffer_type=ttnn.BufferType.L1,
        device=device,
    )
    return ttnn.from_torch(
        torch.randn(shape).to(torch.bfloat16), dtype=dtype, layout=layout, device=device, memory_config=mc
    )


def _makers(device):
    bf8, tile = ttnn.bfloat8_b, ttnn.TILE_LAYOUT
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    m = {}
    for hole in ("none", "above_half", "above_full", "lowest"):
        m[f"c1_{hole}"] = lambda hole=hole: H.build_setup(hole, tin, device, dtype=bf8, layout=tile)

    def stage():  # long chain: region 34816 B, d = +4352 -> l1_stage
        h = _sharded((1, 1, 1024, 256), (128, 32), tile, bf8, device)
        x = _sharded((1, 1, 8192, 256), (1024, 32), tile, bf8, device)
        g = _sharded((1, 1, 1024, 256), (128, 32), tile, bf8, device)
        ttnn.deallocate(h)
        return x, [g]

    m["l1_stage_chain"] = stage

    def dram_hole():
        h = ttnn.from_torch(
            torch.zeros((1, 1, 256, 256)),
            dtype=ttnn.bfloat16,
            layout=tile,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        x = ttnn.from_torch(
            torch.randn((1, 1, 1024, 512)),
            dtype=ttnn.bfloat16,
            layout=tile,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ttnn.deallocate(h)
        return x, []

    m["dram_interleaved_hole"] = dram_hole

    def l1_inter_hole():
        h = ttnn.from_torch(
            torch.zeros((1, 1, 256, 256)),
            dtype=ttnn.bfloat16,
            layout=tile,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        x = ttnn.from_torch(
            torch.randn((1, 1, 1024, 512)),
            dtype=ttnn.float32,
            layout=tile,
            device=device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
        )
        ttnn.deallocate(h)
        return x, []

    m["l1_interleaved_hole"] = l1_inter_hole

    def rm_height():
        h = _sharded(
            (1, 1, 512, 64),
            (8, 64),
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.bfloat16,
            device,
            mem=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        )
        x = _sharded(
            (1, 1, 1024, 64),
            (16, 64),
            ttnn.ROW_MAJOR_LAYOUT,
            ttnn.bfloat16,
            device,
            mem=ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        )
        ttnn.deallocate(h)
        return x, []

    m["rm_height_sharded_hole"] = rm_height
    return m


@pytest.mark.parametrize(
    "variant",
    [(False, False, False), (True, True, False), (True, True, True)],
    ids=["pre0_raw0", "pre1_raw1", "pre1_raw1_lean1"],
)
def test_parity_with_op(variant, device):
    """Same values, last_plan, topology, address, memory config as the op on every placement it moves in place."""
    _set(variant)
    makers = _makers(device)
    for name, make in makers.items():
        for rep in range(2):  # rep 1 = fast-path hit
            slow = _one(lambda x: G.gen_move(x), make, device)
            fast = _one(lambda x: F.gen_move(x), make, device)
            print(f"\nPARITY {name} rep={rep} slow={slow[0]} fast={fast[0]}")
            assert slow == fast, f"{name}: {slow} != {fast}"


def test_relayout_delegates(device):
    _set((True, True))
    make = _makers(device)["l1_interleaved_hole"]
    for _ in range(2):
        slow = _one(lambda x: G.gen_move(x, memory_config=ttnn.DRAM_MEMORY_CONFIG), make, device)
        fast = _one(lambda x: F.gen_move(x, memory_config=ttnn.DRAM_MEMORY_CONFIG), make, device)
        assert slow == fast
        assert fast[0]["kind"] == "relayout"


def test_knob_change_rekeys(device):
    _set((True, True))
    make = _makers(device)["c1_above_half"]
    flat = []
    for v in F._knobs():
        flat.extend(v if isinstance(v, tuple) else (v,))
    assert tuple(flat) == F._knobs_inline()
    a = _one(F.gen_move, make, device)
    old = PD.NUM_MOVERS
    try:
        PD.NUM_MOVERS = 1
        b = _one(F.gen_move, make, device)
        ents = [e for k, b in F._FAST.items() if k[-1][2] == 1 for e in b]
        assert len(ents) == 1 and len(ents[0].main.desc.kernels) == 1
        PD.MAX_CHUNK_BYTES = 1024
        c = _one(F.gen_move, make, device)
        assert len(F._FAST) == 3
    finally:
        PD.NUM_MOVERS = old
        PD.MAX_CHUNK_BYTES = None
    d = _one(F.gen_move, make, device)
    assert a[0] == b[0] == c[0] == d[0]


def _err(fn, *a, **k):
    try:
        fn(*a, **k)
    except Exception as e:  # noqa: BLE001
        return type(e), str(e)
    return None


def test_errors_same(device):
    _set((True, True))
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    assert _err(F.gen_move, 3) == _err(G.gen_move, 3)
    x, keep = H.build_setup("none", tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    assert _err(F.gen_move, x, memory_config=7) == _err(G.gen_move, x, memory_config=7) != None
    host = ttnn.from_torch(tin, dtype=ttnn.bfloat16)
    assert _err(F.gen_move, host) == _err(G.gen_move, host) != None
    out = F.gen_move(x)  # warm the entry, x released
    assert _err(F.gen_move, x) == _err(G.gen_move, x) != None
    # sharded -> interleaved: validate error, raised before any release
    y, keep2 = (
        H.build_setup("none", tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT) if False else (None, [])
    )
    ttnn.deallocate(out)
    x, keep3 = H.build_setup("none", tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    e1 = _err(F.gen_move, x, memory_config=ttnn.L1_MEMORY_CONFIG)
    assert x.is_allocated()
    e2 = _err(G.gen_move, x, memory_config=ttnn.L1_MEMORY_CONFIG)
    assert e1 == e2 != None and x.is_allocated()
    # SUPPORTED mutated after the entry exists -> same refusal as the op
    out = F.gen_move(x)
    ttnn.deallocate(out)
    x, keep4 = H.build_setup("none", tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    saved = list(G.SUPPORTED["dtype"])
    try:
        G.SUPPORTED["dtype"].remove(ttnn.bfloat8_b)
        e1 = _err(F.gen_move, x)
        e2 = _err(G.gen_move, x)
        assert e1 == e2 != None, (e1, e2)
    finally:
        G.SUPPORTED["dtype"][:] = saved
    ttnn.deallocate(x)
    for k in keep + keep3 + keep4:
        ttnn.deallocate(k)
