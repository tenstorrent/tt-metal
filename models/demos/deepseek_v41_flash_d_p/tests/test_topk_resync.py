# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P1.6c: ttnn.bringup.ds41.topk_large_indices after its re-sync to main d8954a394ca (main's LLK instead of the fork's copy,
#63538 fused cross-core join, #66654 physical-width row split) at this model's shapes on the held mesh.

Mesh only (0 model loads; the resident runner's open mesh). Every call goes through the model's own wrapper
(tt/indexer.py topk_large_indices: the fork on the whole grid since CC.1, sub_cores). The input is replicated, so every chip runs
the same rows: chip 0 is checked against torch (the fork's tests/reference.py: the values the ids point at equal the
k largest of the valid columns position by position, ids distinct and in range, sentinels exact), every other chip
must equal chip 0 bit for bit, and 3 more calls (another input between) must repeat it bit for bit.

Cases (rows a chip: 160 at chunk 5120, 256 at 8192): the index top-k 512 over long rows (K' 512 split segmented
body) at full width and with a scalar valid_length of <= 32 chunks (the fused join through the K' 512 split body,
upstream's keep_fused on the fork's path), past one segment and inside a 32-chunk block; the block-select pair (512 of
the block maxes, 512 of the 16384 gathered); a valid_length tensor (the packed paths); the candidate blocks' 2048
(fused join of split rows) and the -inf padded 2048-wide row. Inputs: randn bf16, heavily tied (16 levels), causal.

TOPK_DUMP=<json>: write each case's output hash and device ms a call; TOPK_BASE=<json>: compare with an earlier dump
(the pre-sync build) and print which cases differ (a tie order change shows as a hash difference with the check
passing on both sides).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd \\
        "TOPK_DUMP=/tmp/topk_after.json TOPK_BASE=/tmp/topk_before.json scripts/run_safe_pytest.sh --run-all \\
        --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_topk_resync.py"
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import time
from pathlib import Path

import pytest
import torch

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True

_REF = Path(__file__).resolve().parents[4] / "ttnn/ttnn/bringup/ds41/topk_large_indices/tests/reference.py"


def _ref():
    spec = importlib.util.spec_from_file_location("p16c_topk_reference", _REF)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# (id, rows, width, valid (None: the whole row; int: scalar valid_length; ("t", n): valid_length_tensor), k, kind)
CASES = [
    ("idx-k512-r256-28160", 256, 28160, None, 512, "randn"),
    ("idx-k512-r160-56320-tied", 160, 56320, None, 512, "tied"),
    ("idx-k512-r256-69632-v69632-causal", 256, 69632, 69632, 512, "causal"),
    ("idx-k512-r256-69632-v10240", 256, 69632, 10240, 512, "randn"),
    ("idx-k512-r256-69632-v10240-tied", 256, 69632, 10240, 512, "tied"),
    ("idx-k512-r256-69632-v16384", 256, 69632, 16384, 512, "randn"),
    ("idx-k512-r160-69632-v1536", 160, 69632, 1536, 512, "randn"),
    ("idx-k512-r256-69632-v40000", 256, 69632, 40000, 512, "tied"),
    ("idx-k512-r256-262144-v139264", 256, 262144, 139264, 512, "randn"),
    ("idx-k512-r160-522240", 160, 522240, None, 512, "randn"),
    ("idx-k512-r256-16384", 256, 16384, None, 512, "tied"),
    ("idx-k512-r256-16384-short", 256, 16384, None, 512, "randn"),
    ("idx-k512-r256-32768-vt20000", 256, 32768, ("t", 20000), 512, "randn"),
    ("idx-k512-r256-32768-vt9000-tied", 256, 32768, ("t", 9000), 512, "tied"),
    ("cand-k2048-r256-7040", 256, 7040, None, 2048, "randn"),
    ("cand-k2048-r160-7040-tied", 160, 7040, None, 2048, "tied"),
    ("cand-k2048-r256-17408-v12000", 256, 17408, 12000, 2048, "tied"),
    ("cand-k2048-r256-130560", 256, 130560, None, 2048, "randn"),
    ("cand-k2048-r256-2048-pad", 256, 2048, None, 2048, "pad"),
    ("idx-k512-r256-69632-v10240-same", 256, 69632, 10240, 512, "same"),
    ("idx-k512-r256-69632-v1536-same", 256, 69632, 1536, 512, "same"),
    ("idx-k512-r256-28160-same", 256, 28160, None, 512, "same"),
    ("cand-k2048-r256-7040-same", 256, 7040, None, 2048, "same"),
]


def _scores(kind: str, rows: int, width: int, valid: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, width, generator=g)
    if kind == "tied":  # 16 levels: most of a row ties at the cutoff
        x = (x * 4).round().clamp(-8, 7)
    elif kind == "causal":  # row i sees the first valid - rows + i + 1 keys, the rest -inf (the score op's layout)
        vis = valid - rows + 1 + torch.arange(rows).view(rows, 1)
        x = x.masked_fill(torch.arange(width).view(1, width) >= vis, float("-inf"))
    elif kind == "same":  # every row the same tied values: split rows must list the whole rows' (one core's) ids
        x = (x[:1] * 4).round().clamp(-8, 7).expand(rows, width).clone()
    elif kind == "pad":  # fewer blocks than k: the tail -inf (tt/indexer.py _candidates_glue's ttnn.pad)
        x[:, 1500:] = float("-inf")
    return x.bfloat16().reshape(1, 1, rows, width)


def _put(mesh, x, dtype=None):
    import ttnn

    return ttnn.from_torch(
        x,
        dtype=dtype or ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _ids(t) -> list[torch.Tensor]:
    import ttnn

    return [ttnn.to_torch(d).to(torch.int64) & 0xFFFFFFFF for d in ttnn.get_device_tensors(t)]


@mesh_parametrize(timeout_s=3600)
def test_topk_resync_model_shapes(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tt.cores import sub_cores
    from models.demos.deepseek_v41_flash_d_p.tt.indexer import topk_large_indices

    mesh = mesh_device
    ref = _ref()
    dump, fails = {}, []
    for i, (cid, rows, width, valid, k, kind) in enumerate(CASES):
        n = width if valid is None else (valid[1] if isinstance(valid, tuple) else valid)
        x = _scores(kind, rows, width, n, seed=16000 + i)
        xb = _scores(kind, rows, width, n, seed=17000 + i)
        t, tb = _put(mesh, x), _put(mesh, xb)
        if valid is None:
            kw = {}
        elif isinstance(valid, tuple):
            kw = {"valid_length_tensor": _put(mesh, torch.tensor([[n]], dtype=torch.int32), ttnn.uint32)}
        else:
            kw = {"valid_length": n}
        call = lambda u: topk_large_indices(u, k=k, **kw)  # noqa: E731
        out = call(t)
        got = _ids(out)
        ids0 = got[0].reshape(rows, k)
        err = ref.check(x[0, 0], ids0, k, n)
        same = all(torch.equal(g, got[0]) for g in got[1:])
        reps = []
        for _ in range(3):
            o = call(t)
            reps.append(all(torch.equal(g, got[0]) for g in _ids(o)))
            ttnn.deallocate(o)
            ttnn.deallocate(call(tb))
        # device ms a call: 8 calls between syncs (program cached)
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        outs = [call(t) for _ in range(8)]
        ttnn.synchronize_device(mesh)
        ms = (time.perf_counter() - t0) / 8 * 1e3
        for o in outs:
            ttnn.deallocate(o)
        # rows of one core vs rows split over a core pair (#63538: a split row of <= 32 chunks keeps the one-core
        # tie order); and the stock op on the same input (same values; ids may differ only between tied keys)
        rows_eq = int(sum(torch.equal(ids0[r], ids0[0]) for r in range(rows)))
        st = ttnn.experimental.topk_large_indices(t, k=k, sub_core_grids=sub_cores(t), **kw)
        sid = _ids(st)[0].reshape(rows, k)
        ttnn.deallocate(st)
        stock_rows = int((sid != ids0).any(-1).sum())
        extra = f"; rows = row 0 {rows_eq} / {rows}" if kind == "same" else ""
        print(f"P1.6c topk {cid}: rows with other ids than stock {stock_rows} / {rows}{extra}")
        if kind == "same" and rows_eq != rows:
            fails.append(cid + " (split rows' tie order)")
        h = hashlib.sha256(got[0].numpy().tobytes()).hexdigest()[:16]
        dump[cid] = {"hash": h, "ms": round(ms, 4)}
        ok = err is None and same and all(reps)
        print(
            f"P1.6c topk {cid}: torch {'ok' if err is None else err}; chips equal {same}; repeats {reps}; {ms:.3f} ms"
        )
        if not ok:
            fails.append(cid)
        for u in (out, t, tb):
            ttnn.deallocate(u)

    if os.environ.get("TOPK_DUMP"):
        Path(os.environ["TOPK_DUMP"]).write_text(json.dumps(dump, indent=1))
    if os.environ.get("TOPK_BASE") and Path(os.environ["TOPK_BASE"]).is_file():
        base = json.loads(Path(os.environ["TOPK_BASE"]).read_text())
        diff = [c for c in dump if c in base and base[c]["hash"] != dump[c]["hash"]]
        print(f"P1.6c topk vs base: {len(dump) - len(diff)} of {len(dump)} cases bit-identical; differ: {diff}")
        for c in dump:
            if c in base:
                print(f"P1.6c topk ms {c}: {base[c]['ms']:.3f} -> {dump[c]['ms']:.3f}")
    assert not fails, f"failed: {fails}"
