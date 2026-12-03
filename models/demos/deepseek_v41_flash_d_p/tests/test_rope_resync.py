# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P1.5c: ttnn.bringup.ds41.rotary_embedding_indexed after its re-sync to main d8954a394ca (#64703: one program for the
whole mesh, the chip's SP / subshard index from a fabric-chip-id table; replaces the fork's automatic `uniform`) at
this model's shapes on the held mesh.

Mesh only (0 model loads; the resident runner's open mesh). Runs the fork's own unit-test bodies
(ttnn/ttnn/bringup/ds41/rotary_embedding_indexed/tests/unit/) at the model's per-chip rows for chunk 8192 and 5120:
  * rope_stock sites (attention q with the nope prefix, attention output inverse, window kv, compressor ckv / k,
    indexer q): the fork == the stock op on every chip (miss + hit), the rotated columns vs the torch reference
    (Meta order), the copied columns exact; then 3 repeats + max_grid 11 x 10 + output_tensor, all bit-identical;
  * chain mode (kept by the sync; its own device operation): q -> ROW_MAJOR, indexer q -> bfloat4_b, output ->
    grouped / plain bfloat8_b, TILE grouped + output_tensor, each == the unfused chain bit for bit (miss + hit).
Prints the warm host time a cached call (fork vs stock, q-rope site).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd \\
        "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_rope_resync.py"
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True

_UNIT = Path(__file__).resolve().parents[4] / "ttnn/ttnn/bringup/ds41/rotary_embedding_indexed/tests/unit"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"p15c_rope_{name}", _UNIT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(mesh, chunk: int, mult: int) -> int:
    """The per-chip rows of a chunk (SP over every chip, the model's pre-sliced rope rows); mult 2 = compressor."""
    return chunk // mesh.get_num_devices() * mult


# (row multiple, heads, width, prefix width, inverse): DeepSeek-V4.1's rope_stock sites (test_uniform.CASES)
SITES = [
    ("attn_q_prefix", 1, 64, 64, 448, False),
    ("attn_o_inverse", 1, 64, 512, 0, True),
    ("kv", 1, 1, 512, 0, False),
    ("compressor_ckv", 2, 1, 512, 0, False),
    ("compressor_k", 2, 1, 128, 0, False),
    ("indexer_q_prefix", 1, 32, 64, 64, False),
]


def _same(mesh, U, a, b, what):
    for i, (x, y) in enumerate(zip(U._chips(mesh, a), U._chips(mesh, b))):
        assert torch.equal(x, y), f"{what}: chip {i} differs"


@mesh_parametrize(timeout_s=1800)
def test_rope_resync_model_shapes(mesh_device):
    mesh = mesh_device
    U = _load("test_uniform")
    C = _load("test_chain")
    fork = ttnn.bringup.ds41.rotary_embedding_indexed
    for chunk in (8192, 5120):
        for name, mult, heads, width, prefix_w, inverse in SITES:
            rows = _rows(mesh, chunk, mult)
            if rows % 32:
                continue  # (not a tile multiple on this mesh: the model pads nothing here, so no such call)
            what = f"c{chunk} {name} rows {rows}"
            # fork == stock on every chip (miss + hit), vs torch (rotated within bf16, copied columns exact)
            U.test_uniform_matches_stock(mesh, rows, heads, width, prefix_w, inverse)
            _, d = U._inputs(mesh, rows, heads, width, prefix_w, inverse)
            ref = U._call(fork, d)
            for rep in range(3):
                _same(mesh, U, U._call(fork, d), ref, f"{what} repeat {rep}")
            _same(mesh, U, U._call(fork, d, max_grid=ttnn.CoreCoord(11, 10)), ref, f"{what} max_grid 11x10")
            out = ttnn.allocate_tensor_on_device(ref.shape, ref.dtype, ref.layout, mesh, ttnn.DRAM_MEMORY_CONFIG)
            for rep in range(2):
                r = U._call(fork, d, output_tensor=out)
                assert r.buffer_address() == out.buffer_address()
                _same(mesh, U, out, ref, f"{what} output_tensor {rep}")
            print(f"PASS {what}")
        rows = _rows(mesh, chunk, 1)
        for heads, width in ((64, 512), (32, 128)):
            C.test_chain_q_rm(mesh, rows, heads, width)
        print(f"PASS c{chunk} chain q rows {rows}")
    C.test_chain_indexer_q_bfp4(mesh)
    C.test_chain_out_bfp8(mesh, 8)
    C.test_chain_out_bfp8(mesh, 1)
    C.test_chain_tile_bf16_and_output_tensor(mesh)
    print("PASS chain indexer q bfp4, out bfp8 grouped / plain, tile + output_tensor (160 rows)")

    # warm host time a cached call (q-rope site at 8192), fork vs stock (stock = main's source, also one program)
    _, d = U._inputs(mesh, _rows(mesh, 8192, 1), 64, 64, 448, False)
    res = {}
    for label, op in (("stock", U.STOCK), ("fork", fork), ("stock", U.STOCK), ("fork", fork)):
        outs = [U._call(op, d) for _ in range(5)]
        ttnn.synchronize_device(mesh)
        for o in outs:
            ttnn.deallocate(o)
        n = 50
        t0 = time.perf_counter()
        outs = [U._call(op, d) for _ in range(n)]
        t1 = time.perf_counter()
        ttnn.synchronize_device(mesh)
        for o in outs:
            ttnn.deallocate(o)
        res[label] = (t1 - t0) / n * 1e6
    print(f"rope host us a cached call on {tuple(mesh.shape)}: stock {res['stock']:.1f}, fork {res['fork']:.1f}")
