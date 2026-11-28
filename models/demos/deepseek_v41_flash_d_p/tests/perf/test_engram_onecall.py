# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""MB.EH (OWNER 2026-11-28; the batching branch's EH.1 test, single cases only): the single path's engram rows staged
in upload pieces (ENGRAM_SINGLE_PIECES, TtEngramRows.stage_tp(pieces=p)) equal fill_tp's one-upload staging (one
fill_job into the chips' whole shares) bit for bit: each chip's bytes = its pieces back to back. Host only: no device
op, no model; the staging is the model's own mesh host tensor (TtEngramRows._staging_tp) for every box's mesh shape.

Chunks: 5120 (the shipped chunk; upload_pieces = 1 there: 33.42 MB, under the 32 MiB pinned threshold) and 8192 (the
model takes 2 pieces). Cases per (mesh, chunk): a steady chunk (the previous chunk's tail), a request start (32 real ids
then the engine's pad, the new tail), a padded last chunk (ids past ``valid`` outside the vocabulary); pieces 2 and 4
where a chip's share splits into whole tiles, and the model's own count (upload_pieces under ENGRAM_SINGLE_PIECES=on,
the call fill_tp makes). Staging cache (MB.EH): the one-upload and the pieces stagings of a q are kept side by side
(alternating does not rebuild them: the same buffers on the second call).

Rows: layer 1's hasher from the spec's checkpoint and the canonical prompt when this host has them (else a synthetic
hasher and random ids), a sparse anonymous table of the hashed rows' range with only the rows the chunks read written.
Records engram_onecall_mismatch (gated == 0: differing bytes + staging rebuilds over every case),
engram_onecall_mismatch_<mesh>_<chunk>_<case>_p<p>, engram_onecall_cases, engram_single_pieces_<chunk> (upload_pieces
on; not gated).

    scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_engram_onecall.py
"""

from __future__ import annotations

import mmap
import os
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import torch

import ttnn
from models.demos.common.bringup.core.metrics import record
from models.demos.deepseek_v41_flash_d_p.tt import engram_host_cpp as cpp
from models.demos.deepseek_v41_flash_d_p.tt.engram import TtEngramRows
from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

BATCH_SHARED = True  # (host only: no device op; shares the resident runner's process)
BATCH_LAYERS = "none"  # (F309: no model)
CHUNKS = (5120, 8192)  # (the shipped chunk; a chunk the pieces engage at)
MESHES = ((8, 4), (4, 4), (2, 4), (2, 2))  # (the spec's boxes: galaxy_8x4, galaxy_4x4, loudbox_2x4, quietbox_2x2)
JUNK = 0xA5
THREADS = 24


@contextmanager
def _switch(key: str, value: str):
    """A setting = value inside (the environment and a frozen snapshot's entry, as packed_common.switch)."""
    name = settings.env_name(key)
    old_env, snap = os.environ.get(name), settings.snap
    old_snap = None if snap is None else snap.get(key)
    os.environ[name] = value
    if snap is not None:
        snap[key] = value
    try:
        yield
    finally:
        if old_env is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = old_env
        if snap is not None and settings.snap is snap:
            snap[key] = old_snap


class _Mesh:
    """The mesh shape and chip count, all _staging_tp / upload_pieces read (host tensors only)."""

    def __init__(self, r: int, c: int):
        self.shape = ttnn.MeshShape(r, c)
        self.n = r * c

    def get_num_devices(self) -> int:
        return self.n


def _inputs():
    """(hasher, layer, ids [>= 4 x 8192] int64, kind): real when this host has the checkpoint and prompt."""
    from models.demos.deepseek_v41_flash_d_p.tests.test_engram_host_cpp import real, synthetic_hasher

    r = real()
    if r is not None and r[1].numel() >= 2 * max(CHUNKS):
        hs, prompt = r[0], r[1].reshape(-1).long()
        kind = "real"
    else:
        hs = r[0] if r is not None else synthetic_hasher(0)
        n = 4 * max(CHUNKS)
        prompt = torch.randint(0, int(hs.token_map.shape[0]), (n,), generator=torch.Generator().manual_seed(0))
        kind = "random ids"
    ids = prompt
    while ids.numel() < 4 * max(CHUNKS):
        ids = torch.cat([ids, prompt])
    return hs, hs.layer_ids[0], ids.contiguous(), kind


def _rows(hs, layer: int, prompt: torch.Tensor):
    """A sparse anonymous map over the hashed rows' range (the resident bfp8 rows, 272 B a row), the rows the prompt
    reads written with fixed random bytes."""
    li = hs.layer_ids.index(layer)
    n_rows = int((hs.offsets[li] + hs.primes[li].reshape(-1)).max()) + 1
    buf = mmap.mmap(
        -1, n_rows * 272, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | getattr(mmap, "MAP_NORESERVE", 0x4000)
    )
    packed = np.frombuffer(buf, dtype=np.uint8).reshape(n_rows, 272)
    h, _ = cpp.ngram_hashes(hs, prompt, layer, hs.new_tail().long(), 16)
    u = torch.unique(h).numpy()
    packed[u] = np.random.default_rng(1).integers(0, 256, (u.size, 272), dtype=np.uint8)
    return packed, buf


def _make(hs, layer, packed, mesh) -> TtEngramRows:
    """A TtEngramRows without a checkpoint table (resident bfp8 rows = ``packed``)."""
    r = TtEngramRows.__new__(TtEngramRows)
    r.mesh, r.hasher, r.layer = mesh, hs, layer
    r.table = SimpleNamespace(dim=256, num_rows=packed.shape[0])
    r.width = hs.tail_len * hs.n_heads * 256
    r.vocab = int(hs.token_map.shape[0])
    r.mode, r.format, r.threads = "resident", "bfp8", THREADS
    r._packed, r._staged, r._staged_tp, r.pool = packed, None, {}, None
    return r


def _cases(rows, ids: torch.Tensor, chunk: int) -> dict:
    """name -> (ids [chunk] int64, tail before them, want tail) as _begin_engram_async hands them to fill_tp."""
    new = rows.new_tail().long().contiguous()

    def case(tok: torch.Tensor, tail: torch.Tensor):
        tok = tok.contiguous()
        return tok, tail, rows.next_tail(tok, tail).long().contiguous()

    out = {}
    prev = ids[:chunk]
    out["steady"] = case(ids[chunk : 2 * chunk], rows.next_tail(prev, new).long().contiguous())
    start = torch.full((chunk,), rows.vocab, dtype=torch.int64)  # (the engine's pad: an id outside the vocabulary)
    start[:32] = ids[:32]
    out["start0_short"] = case(start, new)
    last = ids[2 * chunk : 3 * chunk].clone()
    last[chunk - 1000 :] = rows.vocab
    out["padded_last"] = case(last, rows.next_tail(ids[: 2 * chunk], new).long().contiguous())
    return out


def _fill(views):
    for v in views:
        v.fill_(JUNK)


def test_engram_onecall():
    assert settings.get("ENGRAM_HOST_IMPL") == "cpp", "the shipped host path (the C++ fill_job)"
    hs, layer, ids, kind = _inputs()
    packed, buf = _rows(hs, layer, ids[: 4 * max(CHUNKS)])
    print(f"[MB.EH] inputs: {kind}; layer {layer}; table range {packed.shape[0]} rows x 272 B (sparse)", flush=True)
    total, cases = 0, 0
    try:
        for chunk in CHUNKS:
            with _switch("ENGRAM_SINGLE_PIECES", "on"):
                model_p = {(r, c): _make(hs, layer, packed, _Mesh(r, c)).upload_pieces(chunk) for r, c in MESHES}
            with _switch("ENGRAM_SINGLE_PIECES", "off"):
                assert all(_make(hs, layer, packed, _Mesh(r, c)).upload_pieces(chunk) == 1 for r, c in MESHES)
            assert len(set(model_p.values())) == 1, model_p  # (the bytes are the mesh total: the same on every box)
            record(f"engram_single_pieces_{chunk}", next(iter(model_p.values())))
            print(f"[MB.EH] chunk {chunk}: upload_pieces (ENGRAM_SINGLE_PIECES=on) {model_p}", flush=True)
            for r, c in MESHES:
                rows = _make(hs, layer, packed, _Mesh(r, c))
                q = chunk // (r * c)
                ps = sorted({p for p in (2, 4) if q % (32 * p) == 0} | {model_p[(r, c)]})
                for name, (tok, tail, want) in _cases(rows, ids, chunk).items():
                    # the one-upload staging (fill_tp's C++ branch: one fill_job into the chips' whole shares)
                    _, views1, outs1 = rows._staging_tp(q, 1)
                    _fill(views1)
                    cpp.fill_job(hs, layer, tok, tail, packed, outs1, q, THREADS, None, want)
                    one = [v.clone() for v in views1]
                    assert not any(bool((v == JUNK).all()) for v in one), f"{name}: a share was never written"
                    for p in ps:
                        _, views_p, _ = rows._staging_tp(q, p)
                        _fill(views_p)
                        host, _ = rows.stage_tp(tok, tail, None, want, THREADS, p)
                        assert (p == 1) == (not isinstance(host, list)), (p, type(host))
                        cat = [torch.cat([views_p[k * p + j] for j in range(p)]) for k in range(r * c)]
                        d = sum(int((x != y).sum()) for x, y in zip(one, cat))
                        # the staging cache: the (q, 1) and (q, p) stagings kept side by side, never rebuilt
                        _, again1, _ = rows._staging_tp(q, 1)
                        _, again_p, _ = rows._staging_tp(q, p)
                        rebuilt = int(again1[0].data_ptr() != views1[0].data_ptr())
                        rebuilt += int(again_p[0].data_ptr() != views_p[0].data_ptr())
                        tag = "model" if p == model_p[(r, c)] else "opt"
                        key = f"{r}x{c}_{chunk}_{name}_p{p}"
                        record(f"engram_onecall_mismatch_{key}", d + rebuilt)
                        print(
                            f"[MB.EH] {key} ({tag}): {d} bytes differ from the one-upload staging, "
                            f"{rebuilt} staging rebuilds",
                            flush=True,
                        )
                        total += d + rebuilt
                        cases += 1
                rows._staged_tp.clear()
    finally:
        del packed, buf  # (the anonymous map is unmapped with its last view)
    record("engram_onecall_cases", cases)
    record("engram_onecall_mismatch", total)
    print(f"[MB.EH] {cases} cases, {total} bytes differ / stagings rebuilt", flush=True)
    assert total == 0, f"{total} staged bytes differ (or stagings rebuilt) between the pieces and the one upload"
