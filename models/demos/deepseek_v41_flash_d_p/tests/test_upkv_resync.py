# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P1.5a: ttnn.bringup.ds41.update_padded_kv_cache after its re-sync to main d8954a394ca (#64703: one program for the whole
mesh, the chip's block-cyclic position from a fabric-chip-id table) at this model's shapes on the held mesh.

Mesh only (0 model loads; the resident runner's open mesh). Each case runs the fork's own model-case body
(ttnn/ttnn/bringup/ds41/update_padded_kv_cache/tests/test_update_padded_kv_cache.py): the cache in the served layout
(ND-sharded one record per DRAM bank, the model's topology, random prior content per chip), every chip's whole cache
compared exactly with the torch reference (tests/reference.py), then 5 repeats + one other input, bit for bit. The
shapes are the served caches' a chip at chunk 8192 and 5120 on this mesh: the TP-deduped window KV (512 wide, scalar),
the index keys at ratio 1 (128 wide, scalar, no dedup), the TP-deduped ratio-2 compressed KV (metadata path; at 5120 on
4 columns its stripe is 80 rows, the fork's row-granular path, DS41-116), plus one case under max_grid 11 x 10 (the
gather-hide region's grid) and one with several (slot, layer) slabs. Also prints the host time of a cached call.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd \\
        "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_upkv_resync.py"
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import pytest

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True

_FORK_TEST = (
    Path(__file__).resolve().parents[4]
    / "ttnn/ttnn/bringup/ds41/update_padded_kv_cache/tests/test_update_padded_kv_cache.py"
)


def _fork_test():
    spec = importlib.util.spec_from_file_location("p15a_upkv_fork_test", _FORK_TEST)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rm(shape, memory_layout, **kw):
    return {
        "shape": shape,
        "dtype": "BFLOAT16",
        "layout": "ROW_MAJOR",
        "buffer": "DRAM",
        "memory_layout": memory_layout,
        **kw,
    }


def _depth(max_row: int, stripe: int, n: int) -> int:
    """Rows a chip of a block-cyclic cache (n chips, stripe rows a chip) that holds global rows [0, max_row)."""
    return -(-max_row // (stripe * n)) * stripe


def _cases(sp: int, tp: int) -> list[dict]:
    base = {"mesh": [sp, tp], "cluster_axis": 0, "slot_idx": 0, "layer_idx": 0, "num_layers": 1}
    meta = _rm([1, 1], "INTERLEAVED", dtype="UINT32")
    out = []
    for chunk in (8192, 5120):
        w = chunk // sp  # a mesh row's rows of the chunk
        # window KV / compressed KV ratio 1: TP-dedup, 512 wide, scalar path; a chunk-aligned and an in-stripe start
        for kv, valid in ((139264, 139264 + chunk), (53120, 53120 + chunk - 96)):
            stripe = w // tp
            d = _depth(kv + sp * w, stripe, sp * tp)
            out.append(
                {
                    **base,
                    "id": f"c{chunk}-window-kv-tpdedup-w512-scalar-kv{kv}-v{valid}",
                    "cache": _rm([1, 1, d, 512], "ND_SHARDED", shard_rows=32, dedup=True),
                    "input": _rm([1, 1, w, 512], "INTERLEAVED"),
                    "tp_axis": 1,
                    "path": "scalar",
                    "kv_actual_global": kv,
                    "valid_global": valid,
                }
            )
        # index keys ratio 1: no dedup (TP-replicated), 128 wide, scalar path
        kv = 262144
        d = _depth(kv + sp * w, w, sp)
        out.append(
            {
                **base,
                "id": f"c{chunk}-index-k-r1-w128-scalar-kv{kv}",
                "cache": _rm([1, 1, d, 128], "ND_SHARDED", shard_rows=32, dedup=False),
                "input": _rm([1, 1, w, 128], "INTERLEAVED"),
                "tp_axis": None,
                "path": "scalar",
                "kv_actual_global": kv,
                "valid_global": kv + sp * w,
            }
        )
        # compressed KV ratio 2: TP-dedup, metadata path, compressed rows; a start inside a stripe, a partial end
        w2 = w // 2
        stripe = w2 // tp
        kv = 28160 + 16 * 3  # 56320 / 2 + 48: inside a stripe
        valid = kv + sp * w2 - 40  # ends inside a 32-row block (the clamp)
        d = _depth(kv + sp * w2, stripe, sp * tp)
        out.append(
            {
                **base,
                "id": f"c{chunk}-compress-kv-r2-tpdedup-w512-meta-kv{kv}-v{valid}-stripe{stripe}",
                "cache": _rm([1, 1, d, 512], "ND_SHARDED", shard_rows=16, dedup=True),
                "input": _rm([1, 1, w2, 512], "INTERLEAVED"),
                "meta": meta,
                "tp_axis": 1,
                "path": "metadata",
                "kv_actual_global": kv,
                "valid_global": valid,
            }
        )
    # several (slot, layer) slabs: slot 1, layer 2 of 3 (batch row 5 of 6)
    w = 8192 // sp
    d = _depth(8192 + sp * w, w // tp, sp * tp)
    out.append(
        {
            **base,
            "id": "c8192-window-kv-tpdedup-slot1-layer2of3",
            "slot_idx": 1,
            "layer_idx": 2,
            "num_layers": 3,
            "cache": _rm([6, 1, d, 512], "ND_SHARDED", shard_rows=32, dedup=True),
            "input": _rm([1, 1, w, 512], "INTERLEAVED"),
            "tp_axis": 1,
            "path": "scalar",
            "kv_actual_global": 8192,
            "valid_global": 16384,
        }
    )
    for i, c in enumerate(out):
        c["seed"] = 15000 + i
    return out


@mesh_parametrize(timeout_s=1800)
def test_upkv_resync_model_shapes(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn

    mesh = mesh_device
    sp, tp = int(mesh.shape[0]), int(mesh.shape[1])
    ft = _fork_test()
    cases = _cases(sp, tp)
    for c in cases:
        ft.test_update_padded_kv_cache(mesh, None, c)

    # max_grid (a gather-hide region's 11 x 10): the same bytes as the whole grid
    c = dict(cases[0], id="max_grid", seed=16000)
    orig = ttnn.bringup.ds41.update_padded_kv_cache
    try:
        ttnn.bringup.ds41.update_padded_kv_cache = lambda *a, **k: orig(*a, **k, max_grid=ttnn.CoreCoord(11, 10))
        ft.test_update_padded_kv_cache(mesh, None, c)
    finally:
        ttnn.bringup.ds41.update_padded_kv_cache = orig

    # host time of a cached call (the scalar window KV case; program cache warm, no sync inside the timed loop)
    c = cases[0]
    cache = ft._Cache(mesh, c)
    _, x_t = ft._input(mesh, c, c["seed"])
    ft._call(c, cache.t, x_t, None)
    ttnn.synchronize_device(mesh)
    n = 50
    t0 = time.perf_counter()
    for _ in range(n):
        ft._call(c, cache.t, x_t, None)
    host_us = (time.perf_counter() - t0) / n * 1e6
    ttnn.synchronize_device(mesh)
    print(
        f"P1.5a update_padded_kv_cache: {len(cases) + 1} cases exact + deterministic; host {host_us:.1f} us a cached call"
    )
