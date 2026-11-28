# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""EH.1 (OWNER 2026-11-28): the engram host levers' staged bytes equal today's, bit for bit (host only: no device op,
no model; the staging is the model's own mesh host tensor, TtEngramRows._staging_tp, for every box's mesh shape).

    onecall   ENGRAM_GLUED_ONECALL=on (one C++ call a glued chunk, engram_host_cpp.glued_job) vs off (one fill_job a
              segment, PB.7): TtEngramRows.stage_tp_glued under each value, the staging pre-filled with the same junk
              byte, every chip's every byte compared. Layouts (8192-row chunk): 4x2k glued (rotated), 4x1792 + the
              tail pad, a single 8192 segment, uneven segments with rows past valid and pad jobs (PB.9G's aligned
              lanes), 1 x 32 rows + pad; upload pieces 1 and the model's (upload_pieces).
    pieces    ENGRAM_SINGLE_PIECES (single path in pieces, TtEngramRows.stage_tp(pieces=p)) vs fill_tp's one-upload
              staging (fill_job into the chips' whole shares): each chip's bytes = its pieces back to back.

Rows: layer 1's hasher from the spec's checkpoint and the canonical prompt when this host has them (else a synthetic
hasher and random ids), a sparse anonymous table of the hashed rows' range with only the rows the chunk reads written.
Records engram_onecall_mismatch (gated == 0: differing bytes over every case), engram_onecall_mismatch_<case>,
engram_onecall_cases, engram_onecall_ms_<on|off>_4x2k (the host job, median of 9; not gated).

    scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_engram_onecall.py
"""

from __future__ import annotations

import mmap
import os
import statistics
import time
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
CHUNK = 8192
MESHES = ((8, 4), (4, 4), (2, 4), (2, 2))  # (the spec's boxes: galaxy_8x4, galaxy_4x4, loudbox_2x4, quietbox_2x2)
JUNK = 0xA5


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
    """The mesh shape and chip count, all _staging_tp reads (host tensors only)."""

    def __init__(self, r: int, c: int):
        self.shape = ttnn.MeshShape(r, c)
        self.n = r * c

    def get_num_devices(self) -> int:
        return self.n


def _inputs():
    """(hasher, layer, ids [>= 5 chunks] int64): real when this host has the checkpoint and prompt."""
    from models.demos.deepseek_v41_flash_d_p.tests.test_engram_host_cpp import real, synthetic_hasher

    r = real()
    if r is not None and r[1].numel() >= 2 * CHUNK:
        hs, prompt = r[0], r[1].reshape(-1).long()
        kind = "real"
    else:
        hs = r[0] if r is not None else synthetic_hasher(0)
        prompt = torch.randint(0, int(hs.token_map.shape[0]), (5 * CHUNK,), generator=torch.Generator().manual_seed(0))
        kind = "random ids"
    ids = prompt
    while ids.numel() < 5 * CHUNK:
        ids = torch.cat([ids, prompt])
    return hs, hs.layer_ids[0], ids.contiguous(), kind


def _rows(hs, layer: int, prompt: torch.Tensor):
    """A TtEngramRows without a checkpoint table: the resident bfp8 rows a sparse anonymous map over the hashed rows'
    range, the rows the prompt reads (with any 3-id tail of it) written with fixed random bytes."""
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
    r = TtEngramRows.__new__(TtEngramRows)
    r.mesh, r.hasher, r.layer = mesh, hs, layer
    r.table = SimpleNamespace(dim=256, num_rows=packed.shape[0])
    r.width = hs.tail_len * hs.n_heads * 256
    r.vocab = int(hs.token_map.shape[0])
    r.mode, r.format, r.threads = "resident", "bfp8", 24
    r._packed, r._staged, r._staged_tp, r._lane_outs, r.pool = packed, None, {}, {}, None
    return r


def _tail(rows, ids: torch.Tensor, start: int) -> torch.Tensor:
    """The slot's tail before ids[start:] (the 3 ids before it, compressed; a request start: the new tail)."""
    if start == 0:
        return rows.new_tail().long().clone().contiguous()
    return rows.next_tail(ids[:start], rows.new_tail().long()).long().contiguous()


def _layouts(rows, ids: torch.Tensor) -> dict:
    """name -> the glued job's segments as _begin_engram_glued builds them: (row offset, ids, tail, want, [valid])."""

    def seg(off: int, src: int, n: int, valid: int | None = None):
        v = n if valid is None else valid
        lid = ids[src : src + n].contiguous()
        tail = _tail(rows, ids, src)
        want = rows.next_tail(lid, tail, v).long().contiguous()
        return (off, lid, tail, want) if valid is None else (off, lid, tail, want, v)

    def pad(off: int, n: int):
        return (off, torch.zeros(n, dtype=torch.int64), rows.new_tail().long().contiguous(), None, 0)

    out = {}
    for rot in range(2):  # (4x2k glued, the ladder's rotation: different stretches of the prompt in each lane)
        order = [(k + rot) % 4 for k in range(4)]
        out[f"4x2k_r{rot}"] = [seg(j * 2048, 4096 * k + 2048 * (1 + rot), 2048) for j, k in enumerate(order)]
    out["4x1792_pad"] = [seg(j * 1792, 5000 * j + 3, 1792) for j in range(4)] + [pad(4 * 1792, CHUNK - 4 * 1792)]
    out["1x8192"] = [seg(0, CHUNK, CHUNK)]
    out["start0_short"] = [seg(0, 0, 32)] + [pad(32, CHUNK - 32)]
    # PB.9G aligned lanes: a segment's chips past its valid rows (rows past valid in its own job, then a pad job)
    out["aligned_uneven"] = [
        seg(0, 100, 2048, 1500),
        pad(2048, 1024),
        seg(3072, 7777, 3072),
        seg(6144, 2 * CHUNK + 1, 1024, 1000),
        pad(7168, 1024),
    ]
    return out


def _stage(rows, segs, p: int, value: str) -> list:
    """stage_tp_glued under ENGRAM_GLUED_ONECALL=value on a junk-filled staging -> every staged byte, chip-major."""
    q = CHUNK // rows.mesh.get_num_devices()
    _, views, _ = rows._staging_tp(q, p)
    for v in views:
        v.fill_(JUNK)
    with _switch("ENGRAM_GLUED_ONECALL", value):
        rows.stage_tp_glued(segs, CHUNK, p, 24)
    return [v.clone() for v in views]


def _diff(a: list, b: list) -> int:
    return int(sum(int((x != y).sum()) for x, y in zip(a, b)))


def test_engram_onecall():
    assert settings.get("ENGRAM_HOST_IMPL") == "cpp", "the one-call job is the C++ path's"
    hs, layer, ids, kind = _inputs()
    packed, buf = _rows(hs, layer, ids[: 4 * CHUNK + 4096])
    print(f"[EH.1] inputs: {kind}; layer {layer}; table range {packed.shape[0]} rows x 272 B (sparse)", flush=True)
    total, cases = 0, 0
    try:
        for r, c in MESHES:
            rows = _make(hs, layer, packed, _Mesh(r, c))
            layouts = _layouts(rows, ids)
            ps = (1, 2)  # (one upload, and the model's pieces at 8192 rows: 53.5 MB in 2, upload_pieces)
            for name, segs in layouts.items():
                for p in ps:
                    if (CHUNK // (r * c)) % (32 * p):
                        continue
                    a = _stage(rows, segs, p, "off")
                    b = _stage(rows, segs, p, "on")
                    junk = sum(int((x == JUNK).all()) for x in a)
                    d = _diff(a, b)
                    key = f"{r}x{c}_{name}_p{p}"
                    record(f"engram_onecall_mismatch_{key}", d)
                    print(f"[EH.1] onecall {key}: {d} bytes differ ({len(a)} staged shares, {junk} all-junk)")
                    assert junk == 0, f"{key}: a staged share was never written"
                    total += d
                    cases += 1
            # the single path in pieces: each chip's bytes = its pieces back to back
            tok = ids[CHUNK : 2 * CHUNK].contiguous()
            tail = _tail(rows, ids, CHUNK)
            q = CHUNK // (r * c)
            for p in (2, 4):
                if q % (32 * p):
                    continue
                _, views1, outs1 = rows._staging_tp(q, 1)
                for v in views1:
                    v.fill_(JUNK)
                cpp.fill_job(hs, layer, tok, tail, packed, outs1, q, 24, None, None)  # (fill_tp's C++ branch)
                one = [v.clone() for v in views1]
                _, views_p, _ = rows._staging_tp(q, p)
                for v in views_p:
                    v.fill_(JUNK)
                rows.stage_tp(tok, tail, None, None, 24, p)
                cat = [torch.cat([views_p[k * p + j] for j in range(p)]) for k in range(r * c)]
                d = _diff(one, cat)
                key = f"{r}x{c}_single_pieces{p}"
                record(f"engram_onecall_mismatch_{key}", d)
                print(f"[EH.1] pieces {key}: {d} bytes differ")
                total += d
                cases += 1
            rows._staged_tp.clear()
        # host job time of the 4x2k glued chunk on the 8x4 (median of 9; not gated: the model's measure is the idle map)
        rows = _make(hs, layer, packed, _Mesh(8, 4))
        segs = _layouts(rows, ids)["4x2k_r0"]
        for value in ("off", "on"):
            ts = []
            for _ in range(10):
                time.sleep(0.003)
                t0 = time.perf_counter()
                with _switch("ENGRAM_GLUED_ONECALL", value):
                    rows.stage_tp_glued(segs, CHUNK, 2, 24)
                ts.append((time.perf_counter() - t0) * 1e3)
            ms = statistics.median(ts[1:])
            record(f"engram_onecall_ms_{value}_4x2k", round(ms, 3))
            print(f"[EH.1] 4x2k glued host job, ENGRAM_GLUED_ONECALL={value}: {ms:.2f} ms (median of 9)")
    finally:
        del packed, buf  # (the anonymous map is unmapped with its last view)
    record("engram_onecall_cases", cases)
    record("engram_onecall_mismatch", total)
    print(f"[EH.1] {cases} cases, {total} bytes differ", flush=True)
    assert total == 0, f"{total} staged bytes differ between the one-call job and the per-segment jobs"
