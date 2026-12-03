# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DS.4 (rule 21, OWNER 2026-12-03): the four Python ProgramDescriptor programs ported to native C++ ops give the same
bytes as the Python routes (tests/ds4_python_routes.py, the pre-DS.4 code unchanged) on DeepSeek-V4.1's shapes, on
every chip of the model's mesh (resident runner, mesh only, no model):

  ckv_bfp4   ttnn.bringup.ds41.ckv_bfp4 (bfp_pack): bfloat4_b row records (+ rounded bf16, compact, prefix) and
             bfloat8_b window blocks at row0 (CKV_FORMAT=bfp4_rows, WINDOW_KV_FORMAT=bfp8_blocks)
  bfp_round  ttnn.bringup.ds41.bfp_round (bfp_pack): bfloat4_b / bfloat8_b, new and in place at row0, compact
             (INDEX_K_SOURCE=private, the index-key bfp8 copy)
  tail_send  tt/tail_send.TailSend on ttnn.bringup.ds41.layer_send kind TAIL (DECODER_SKIP=replay128): the streams
             (bf16) and pre (fp32) tail rows [a, a + n) of a 5120 chunk into the 1024-row tail layout
  chip_rows  tt/packed_glued.ChipRows on ttnn.bringup.ds41.layer_send kind CHIP_ROWS (PACKED_GLUED_DYNAMIC=off)

Each case: the Python route and the native op on the same inputs into separate outputs (every chip compared byte for
byte: native_mismatch_<case> = chips / outputs that differ), the native op run again on fresh buffers
(native_repeat_<case>), and the program cache's growth over the repeat (native_cache_growth_<case>: 0, the new
addresses and row offsets are runtime args).

    PYTHONPATH=$PWD scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/test_ds4_native_ports.py
"""

import pytest
import torch

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True
BATCH_LAYERS = "none"

_FILL = 0xAB


def _host(t):
    import ttnn

    return [ttnn.to_torch(d).contiguous().view(-1).view(torch.uint8) for d in ttnn.get_device_tensors(t)]


def _differ(a, b) -> int:
    return sum(int(not torch.equal(x, y)) for x, y in zip(_host(a), _host(b)))


def _rep(mesh, x, dtype, layout):
    import ttnn

    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _per_chip(mesh, x, dtype, layout):
    import ttnn

    sp, tp = tuple(mesh.shape)
    return ttnn.from_torch(
        x,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(sp, tp), dims=(0, 1)),
    )


def _kv(n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 512, generator=g) * torch.pow(2.0, torch.randint(-12, 6, (n, 1), generator=g).float())
    x[:, :16] *= 50.0
    x[2] = 0.0
    return x.bfloat16().reshape(1, 1, n, 512)


def _programs(mesh) -> int:
    return int(mesh.num_program_cache_entries())


def _ckv_cases():
    import ttnn

    # (name, rows n, prefix rows m, row0, table rows, kwargs)
    return [
        ("bf4_r160", 160, 0, 0, 320, dict()),
        ("bf4_r1280_row96_rounded", 1280, 0, 96, 1408, dict(rounded=True)),
        ("bf4_r1280_compact", 1280, 0, 0, 1280, dict(compact=True)),
        ("bf4_r2560_compact_rounded", 2560, 0, 128, 2688, dict(rounded=True, compact=True)),
        ("bf8_blocks_r5120", 5120, 0, 0, 5120, dict(dtype=ttnn.bfloat8_b, blocks=True)),
        ("bf8_blocks_r160_row128_compact", 160, 0, 128, 320, dict(dtype=ttnn.bfloat8_b, blocks=True, compact=True)),
        ("bf8_blocks_prefix", 5120, 128, 0, 5248, dict(dtype=ttnn.bfloat8_b, blocks=True, compact=True)),
    ]


def check_ckv_bfp4(mesh) -> dict:
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests import ds4_python_routes as py

    out = {}
    for name, n, m, row0, table_rows, kw in _ckv_cases():
        blocks = kw.get("blocks", False)
        rb = py.BLOCK_BYTES if blocks else py._fmt(kw.get("dtype") or ttnn.bfloat4_b)[0]
        shape = [1, 1, table_rows // 32, rb] if blocks else [1, 1, table_rows, rb]
        ckv = _rep(mesh, _kv(n, n + row0), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        prefix = _rep(mesh, _kv(m, 7 + m), ttnn.bfloat16, ttnn.TILE_LAYOUT) if m else None
        tabs = [
            _rep(mesh, torch.full(shape, _FILL, dtype=torch.uint8), ttnn.uint8, ttnn.ROW_MAJOR_LAYOUT) for _ in range(3)
        ]
        extra = dict(kw, prefix=prefix) if prefix is not None else kw
        r_py = py.ckv_bfp4_py(ckv, tabs[0], row0, memory_config=ttnn.DRAM_MEMORY_CONFIG, **extra)
        r_nat = ttnn.bringup.ds41.ckv_bfp4(ckv, tabs[1], row0, memory_config=ttnn.DRAM_MEMORY_CONFIG, **extra)
        before = _programs(mesh)
        r_rep = ttnn.bringup.ds41.ckv_bfp4(ckv, tabs[2], row0, memory_config=ttnn.DRAM_MEMORY_CONFIG, **extra)
        ttnn.synchronize_device(mesh)
        out[f"native_cache_growth_ckv_{name}"] = _programs(mesh) - before
        bad = _differ(tabs[0], tabs[1])
        rep = _differ(tabs[1], tabs[2])
        if kw.get("rounded"):
            bad += _differ(r_py, r_nat)
            rep += _differ(r_nat, r_rep)
        else:
            assert r_nat is None and r_py is None, "no rounded output"
        out[f"native_mismatch_ckv_{name}"] = bad
        out[f"native_repeat_ckv_{name}"] = rep
        for t in tabs + [ckv] + [t for t in (prefix, r_py, r_nat, r_rep) if t is not None]:
            ttnn.deallocate(t)
    return out


def check_bfp_round(mesh) -> dict:
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests import ds4_python_routes as py

    out = {}
    g = torch.Generator().manual_seed(3)
    # (name, x rows, width, dtype, out rows (None: new tensor), row0, compact): the indexer's query / keys (hd 128) and
    # the compressor's index-key bfp8 copy
    cases = [
        ("bf4_q", 160 * 64, 128, ttnn.bfloat4_b, None, 0, False),
        ("bf8_k_new", 1280, 128, ttnn.bfloat8_b, None, 0, False),
        ("bf8_k_into_row256", 1280, 128, ttnn.bfloat8_b, 4096, 256, False),
        ("bf4_into_compact", 640, 128, ttnn.bfloat4_b, 1280, 0, True),
    ]
    for name, rows, w, dt, orows, row0, compact in cases:
        x = (torch.randn(1, 1, rows, w, generator=g) * 3).bfloat16()
        xt = _rep(mesh, x, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        if orows is None:
            a = py.bfp_round_py(xt, dt, memory_config=ttnn.DRAM_MEMORY_CONFIG, compact=compact)
            b = ttnn.bringup.ds41.bfp_round(xt, dt, memory_config=ttnn.DRAM_MEMORY_CONFIG, compact=compact)
            before = _programs(mesh)
            c = ttnn.bringup.ds41.bfp_round(xt, dt, memory_config=ttnn.DRAM_MEMORY_CONFIG, compact=compact)
        else:
            z = torch.randn(1, 1, orows, w, generator=g)
            a, b, c = (_rep(mesh, z, dt, ttnn.TILE_LAYOUT) for _ in range(3))
            py.bfp_round_py(xt, out=a, row0=row0, compact=compact)
            ttnn.bringup.ds41.bfp_round(xt, out=b, row0=row0, compact=compact)
            before = _programs(mesh)
            ttnn.bringup.ds41.bfp_round(xt, out=c, row0=row0, compact=compact)
        ttnn.synchronize_device(mesh)
        out[f"native_cache_growth_round_{name}"] = _programs(mesh) - before
        out[f"native_mismatch_round_{name}"] = _differ(a, b)
        out[f"native_repeat_round_{name}"] = _differ(b, c)
        for t in (xt, a, b, c):
            ttnn.deallocate(t)
    return out


def check_tail_send(mesh) -> dict:
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests import ds4_python_routes as py
    from models.demos.deepseek_v41_flash_d_p.tt.tail_send import TailSend

    out = {}
    sp, tp = tuple(mesh.shape)
    n = sp * tp
    src_rows, dst_rows = 5120 // n, 1024 // n  # (the 5120 chunk's own rows a chip; the 1024-row tail chunk's)
    g = torch.Generator().manual_seed(5)
    # (the model's two tail sends: the mHC streams [HC x dim] bf16 and pre fp32)
    for name, w, dt in (("streams", 4 * 4096, ttnn.bfloat16), ("pre", 24, ttnn.float32)):
        sends = (py.TailSendPy(mesh, src_rows, dst_rows, w, dt), TailSend(mesh, src_rows, dst_rows, w, dt))
        x = torch.randn(sp, tp, src_rows, w, generator=g)
        xt = _per_chip(mesh, x, dt, ttnn.TILE_LAYOUT)
        for a, k in ((5120 - 128, 128), (5120 - 96, 96), (4096 + 32, 64)):
            z = torch.randn(1, 1, dst_rows, w, generator=g)
            d = [_rep(mesh, z, dt, ttnn.TILE_LAYOUT) for _ in range(3)]
            # (the Python route's generic_op keys its program on the structure only: a second (a, n) pattern with
            # another piece count hits the first one's program and fails on the runtime-arg count, so its cache is
            # cleared before each pattern; the native op keys a plan per (a, pieces))
            mesh.clear_program_cache()
            sends[0](xt, d[0], a, k)
            sends[1](xt, d[1], a, k)
            before = _programs(mesh)
            sends[1](xt, d[2], a, k)
            ttnn.synchronize_device(mesh)
            key = f"{name}_a{a}_n{k}"
            out[f"native_cache_growth_tail_{key}"] = _programs(mesh) - before
            out[f"native_mismatch_tail_{key}"] = _differ(d[0], d[1])
            out[f"native_repeat_tail_{key}"] = _differ(d[1], d[2])
            for t in d:
                ttnn.deallocate(t)
        ttnn.deallocate(xt)
    return out


def check_chip_rows(mesh) -> dict:
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests import ds4_python_routes as py
    from models.demos.deepseek_v41_flash_d_p.tt.packed_glued import ChipRows, ChipTables

    out = {}
    sp, tp = tuple(mesh.shape)
    n = sp * tp
    R = 8192 // n
    g = torch.Generator().manual_seed(11)
    tables = ChipTables(mesh, n)
    rolls = [32 * (q % 5) for q in range(n)]
    pieces = [([(a, 0, R - a), (0, R - a, a)] if a else [(0, 0, R)]) for a in rolls]
    # (name, per-chip shape, dtype, layout, cbytes): row blocks uint32, a logits row prefix bf16, TILE bf16 / bfloat4_b
    cases = [
        ("u32_blocks", (4, R, 96), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, None),
        ("bf16_prefix", (1, R, 20000), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, 9024 * 2),
        ("tile_bf16", (2, R, 128), ttnn.bfloat16, ttnn.TILE_LAYOUT, None),
        ("tile_bf4", (2, R, 128), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, None),
    ]
    for name, shp, dt, lay, cbytes in cases:
        b, r, w = shp
        if dt == ttnn.uint32:
            x = torch.randint(0, 1 << 30, (sp, tp * b, r, w), dtype=torch.int32, generator=g)
            z = torch.randint(0, 1 << 30, (sp, tp * b, r, w), dtype=torch.int32, generator=g)
        else:
            x = torch.randn(sp, tp * b, r, w, generator=g)
            z = torch.randn(sp, tp * b, r, w, generator=g)
        xt = _per_chip(mesh, x, dt, lay)
        d = [_per_chip(mesh, z, dt, lay) for _ in range(3)]
        t = tables.add(("roll", name), pieces, 32 if lay == ttnn.TILE_LAYOUT else 1)
        cst = tables.tensor()
        rp, rn = py.ChipRowsPy(mesh, xt, d[0], cst), ChipRows(mesh, xt, d[1], cst)
        rp(xt, d[0], cst, t, cbytes)
        rn(xt, d[1], cst, t, cbytes)
        before = _programs(mesh)
        rn(xt, d[2], cst, t, cbytes)
        ttnn.synchronize_device(mesh)
        out[f"native_cache_growth_rows_{name}"] = _programs(mesh) - before
        out[f"native_mismatch_rows_{name}"] = _differ(d[0], d[1])
        out[f"native_repeat_rows_{name}"] = _differ(d[1], d[2])
        for tt_ in [xt] + d:
            ttnn.deallocate(tt_)
    tables.free()
    return out


@mesh_parametrize(timeout_s=1800)
def test_ds4_native_ports(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    res = {}
    for check in (check_ckv_bfp4, check_bfp_round, check_tail_send, check_chip_rows):
        r = check(mesh_device)
        for k, v in r.items():
            print(f"DS4_NATIVE {k} {v}", flush=True)
        res.update(r)
    for k, v in res.items():
        metrics.record(k, v)
    bad = {k: v for k, v in res.items() if v != 0}
    assert not bad, bad
