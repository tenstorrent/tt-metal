# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""TW.1 (owner 2026-12-22): the index top-k's K 512 two-chunk rows, the case upstream 40d443f5bed1 guards in tt-llk
ckernel_sfpu_topk_xl_split.h math_row (a two-chunk K 512 row keeps chunk tiles 0 and 1 in DEST bank 0, chunk_tile;
MATH steps 5-9 may run while PACK is one step behind on the other tile of that bank).

Mesh only (0 model loads; the resident runner's held mesh). Every call goes through the model's wrapper
(tt/indexer.py topk_large_indices: ttnn.bringup.ds41.topk_large_indices under INDEX_TOPK_OP=fork, the whole grid,
sub_cores). Shapes derived from the indexer code (not captured from a run):

- case A, the plain top-k's segmented split body with a 2-chunk later segment (compute.cpp
  reduce_split_segmented_row, min_split_later_chunks = 2): rows of 32 m + 2 chunks of 512, i.e. a valid length in
  (16384 m + 512, 16384 m + 1024]. The ratio-2 index layers (2 / 8 / 14) call it with valid_length = kv_len =
  ceil32((start + chunk) / 2) below INDEXER_BLOCK_SELECT_MIN (262144) on scores [1, 1, Sq, T]: Sq 160 a chip at the
  5120 chunk (TtIndexer.topk_of, scalar valid_length), 256 at a packed 8192 chunk (packed_glued, valid_length_tensor);
  T = the 1M slot's capacity 1044480 / 2 = 522240. Chunks ending at 133120 / 296960 / 460800 -> 66560 / 148480 /
  230400 keys (130 / 290 / 450 chunks); a packed 2048 segment at history 131072 -> 66560.
- case B, the two-level program's stage 2 (block_max_tensor, two_level_cutover 0; topk_large_indices_two_level.hpp
  stage2_chunks = max(2, ..), split_stage2_chunks = max(4, ..), K' 512): a packed call (256 rows a chip,
  valid_length_tensor) on a chip whose own length is <= 32768 keys (whole rows: 2 stage-2 chunks) or <= 65536 (split
  halves: 2 chunks each) when another lane took the block path (>= 196608 keys).

Inputs: ``rand`` (randn bf16), ``tied`` (16 levels, every row the same values), ``flat`` (every valid key the same
value: upstream's probe used identical logits). Keys past the valid length hold a stale 100.0 (never ranked). Per
(case, input): REPEATS + 1 calls one at a time (each read back before the next), every chip's output compared byte for byte with the first call's chip 0, every
distinct output checked against torch (the fork's tests/reference.py: the selected values, position by position, ties
counted); then QUEUED calls back to back with no host sync between them, all judged the same way; their sync wall a
call is the op's time (launch included).

Metrics (gate TW.1): tk2_calls_<A|B>, tk2_wrong_<A|B> (chip outputs that fail torch), tk2_repeat_mismatches_<A|B>
(chip outputs that differ from the first call's chip 0), tk2_us_<shape> (us a call).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh \\
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_topk_k512_two_chunk.py"
"""

from __future__ import annotations

import hashlib
import importlib.util
import time
from pathlib import Path

import pytest
import torch

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True

_REF = Path(__file__).resolve().parents[4] / "ttnn/ttnn/bringup/ds41/topk_large_indices/tests/reference.py"
REPEATS = 50
QUEUED = 32
K = 512
T = 522240  # the 1M slot's index-key capacity (1044480 positions / ratio 2)
BLOCK = 32

# (case, id, rows a chip, valid length, valid as "scalar" / "tensor", two-level)
SHAPES = [
    ("A", "r160-v66560", 160, 66560, "scalar", False),  # 5120 chunk ending at 133120
    ("A", "r160-v148480", 160, 148480, "scalar", False),  # ... ending at 296960
    ("A", "r160-v230400", 160, 230400, "scalar", False),  # ... ending at 460800
    ("A", "r256-vt66560", 256, 66560, "tensor", False),  # packed 2048 segment at history 131072
    ("B", "r256-tl-vt30720", 256, 30720, "tensor", True),  # two-level, whole rows: 2 stage-2 chunks
    ("B", "r256-tl-vt50000", 256, 50000, "tensor", True),  # two-level, split halves: 2 chunks each
    ("B", "r256-tl-vt4000", 256, 4000, "tensor", True),  # two-level, fewer blocks than 512
]
KINDS = ("rand", "tied", "flat")


def _ref():
    spec = importlib.util.spec_from_file_location("tw1_topk_reference", _REF)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _scores(kind: str, rows: int, n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    if kind == "rand":
        x = torch.randn(rows, T, generator=g)
    elif kind == "tied":  # 16 levels, every row the same values
        x = (torch.randn(1, T, generator=g) * 4).round().clamp(-8, 7).expand(rows, T).clone()
    else:  # flat: every valid key the same value
        x = torch.full((rows, T), 0.5)
    x[:, n:] = 100.0  # the stale tail past the valid length: never ranked
    return x.bfloat16().reshape(1, 1, rows, T)


def _maxima(x: torch.Tensor) -> torch.Tensor:
    """indexer_score's block_max_output: the max of each 32-key block, [.., T / 32] bf16."""
    return x.float().unflatten(-1, (-1, BLOCK)).amax(-1).bfloat16()


def _put(mesh, x, dtype=None):
    import ttnn

    return ttnn.from_torch(
        x.contiguous(),
        dtype=dtype or ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _chips(t) -> list[bytes]:
    import ttnn

    return [ttnn.to_torch(d).contiguous().view(torch.int32).numpy().tobytes() for d in ttnn.get_device_tensors(t)]


@mesh_parametrize(timeout_s=5400)
def test_topk_k512_two_chunk(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.common.bringup.core import metrics
    from models.demos.deepseek_v41_flash_d_p.tt.indexer import topk_large_indices
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    assert settings.get("INDEX_TOPK_OP") == "fork", "TW.1 measures the fork (the shipped INDEX_TOPK_OP)"
    mesh = mesh_device
    ref = _ref()
    calls = {"A": 0, "B": 0}
    wrong = {"A": 0, "B": 0}
    mism = {"A": 0, "B": 0}
    n_chips = mesh.get_num_devices()
    for si, (case, sid, rows, n, how, two_level) in enumerate(SHAPES):
        vl = _put(mesh, torch.tensor([n], dtype=torch.int32), ttnn.uint32) if how == "tensor" else None
        kw = {"valid_length_tensor": vl} if how == "tensor" else {"valid_length": n}
        for ki, kind in enumerate(KINDS):
            x = _scores(kind, rows, n, seed=22000 + 10 * si + ki)
            t = _put(mesh, x)
            bm = _put(mesh, _maxima(x)) if two_level else None
            tl = {"block_max_tensor": bm, "two_level_cutover": 0} if two_level else {}

            def call():
                return topk_large_indices(t, k=K, **kw, **tl)

            seen: dict[str, bool] = {}  # output hash -> passes torch
            first = None
            c_wrong = c_mism = n_calls = 0

            def judge(chips):
                nonlocal first, c_wrong, c_mism, n_calls
                n_calls += 1
                if first is None:
                    first = chips[0]
                for b in chips:
                    h = hashlib.sha256(b).hexdigest()
                    if h not in seen:
                        ids = torch.frombuffer(bytearray(b), dtype=torch.int32).to(torch.int64) & 0xFFFFFFFF
                        err = ref.check(x[0, 0], ids.reshape(rows, K), K, n)
                        seen[h] = err is None
                        if err is not None:
                            print(f"TW.1 {case} {sid} {kind}: output {h[:12]} vs torch: {err}")
                    c_wrong += 0 if seen[h] else 1
                    c_mism += 0 if b == first else 1

            # one call at a time, each read back before the next
            for _ in range(REPEATS + 1):
                out = call()
                judge(_chips(out))
                ttnn.deallocate(out)
            # QUEUED calls back to back (no host sync between them: the cores run the rows of consecutive calls as
            # fast as dispatch allows), every output judged; their sync wall is the op's time a call
            ttnn.synchronize_device(mesh)
            t0 = time.perf_counter()
            outs = [call() for _ in range(QUEUED)]
            ttnn.synchronize_device(mesh)
            us = (time.perf_counter() - t0) / QUEUED * 1e6
            for o in outs:
                judge(_chips(o))
                ttnn.deallocate(o)
            calls[case] += n_calls
            wrong[case] += c_wrong
            mism[case] += c_mism
            line = (
                f"TW.1 {case} {sid} {kind}: {n_calls} calls x {n_chips} chips, distinct outputs "
                f"{len(seen)}, wrong {c_wrong}, differ from call 0 chip 0 {c_mism}; {us:.1f} us a call (sync wall of "
                f"{QUEUED} queued calls)"
            )
            print(line)
            if kind == "rand":
                metrics.record(f"tk2_us_{case}_{sid}", round(us, 1))
            for u in (t, bm):
                if u is not None:
                    ttnn.deallocate(u)
        if vl is not None:
            ttnn.deallocate(vl)
    for case in ("A", "B"):
        metrics.record(f"tk2_calls_{case}", calls[case])
        metrics.record(f"tk2_wrong_{case}", wrong[case])
        metrics.record(f"tk2_repeat_mismatches_{case}", mism[case])
        print(f"TW.1 case {case}: calls {calls[case]}, wrong {wrong[case]}, repeat mismatches {mism[case]}")
    assert not any(wrong.values()) and not any(mism.values()), f"wrong {wrong}, repeat mismatches {mism}"


# STEP 3 (OV-178: one chunk at the reaching position, never a history built from 0): the 5120 chunk at start 128000
# (ending at 133120) scores kv_len = ceil32(133120 / 2) = 66560 keys = 130 chunks of 512 at the ratio-2 index layers,
# below INDEXER_BLOCK_SELECT_MIN: the plain top-k, a 2-chunk later segment (case A). Entered at its position as
# tests/test_skip_positions.py's private entry does: a fresh state sized p + chunk (the history caches its zeros), the
# real previous chunk [p - chunk, p) first (the window / engram carry), then the chunk; no golden (determinism only).
# Random ids (seed 0; seed 1 for the other prompt). Twice on the same load (another prompt's pair between, warm): every chunk's final hidden and every layer's served
# rows of [p - chunk, p + chunk) (the writes of both chunks), byte for byte. Every index top-k call's valid length is
# logged (the wrapper is wrapped), so the reach is measured, not assumed.
# Opt-in: TW1_MODEL_DET=1 (TW1_POS, default 128000; BATCH_POS_VARS sizes a batch's load, on the resident runner
# BRINGUP_BATCH_MAX_SEQ=133120).
TW1_POS = 128000
BATCH_POS_VARS = ("TW1_POS",)


def _pair(model, layers, ids, p: int, chunk: int, final_norm: bool):
    """The previous chunk then the chunk at ``p`` on a fresh state: (both chunks' final hidden on the host, every
    layer's served rows of [p - chunk, p + chunk))."""
    from models.demos.common.bringup.testing.harness import begin_chunk
    from models.demos.common.bringup.testing.model_determinism import read_states
    from models.demos.common.bringup.testing.positions import _free

    end = p + chunk
    state = model.new_state(end)
    outs = []
    try:
        for s0 in (p - chunk, p):
            t = ids[s0 : s0 + chunk]
            begin_chunk(model, t, s0)
            h = model.embed(t)
            for i in layers:
                h2 = model.layer(i, h, s0, state)
                model.free(h)
                h = h2
            if final_norm:
                h2 = model.final_norm(h)
                model.free(h)
                h = h2
            outs.append(model.to_host(h).detach().cpu().clone())
            model.free(h)
        model.sync()
        st = []
        for i in layers:  # one layer at a time; rows of positions [p - chunk, end) (dim 0 scales with the ratio)
            for name, x in read_states(state, [i], end):
                lo = x.shape[0] * (p - chunk) // end if x.dim() else 0
                st.append((name, x[lo:].clone() if x.dim() else x))
    finally:
        _free(state)
    return outs, st


@mesh_parametrize(timeout_s=7200)
def test_topk_k512_two_chunk_model(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    import os

    if os.environ.get("TW1_MODEL_DET") != "1":
        pytest.skip("STEP 3 model determinism: TW1_MODEL_DET=1 BRINGUP_BATCH_MAX_SEQ=133120")
    from collections import Counter

    from models.demos.common.bringup.core import metrics
    from models.demos.common.bringup.testing import batch
    from models.demos.common.bringup.testing.harness import spec
    from models.demos.common.bringup.testing.model_determinism import compare
    from models.demos.deepseek_v41_flash_d_p.tt import indexer as ix_mod

    s = spec()
    chunk = int(s.get("target.chunk"))
    p = int(os.environ.get("TW1_POS") or TW1_POS)
    assert p >= chunk and p % 32 == 0, p
    layers = s.layers()
    model = batch.device_model(s, mesh_device, layers, lm_head=False)
    assert p + chunk <= model.max_seq, f"the load covers {model.max_seq} positions, the chunk ends at {p + chunk}"
    reach = Counter()  # (rows, width, valid length or "tensor", two-level) -> calls
    inner = ix_mod.topk_large_indices

    def logged(x, **kw):
        vl = kw.get("valid_length", "tensor" if "valid_length_tensor" in kw else "width")
        reach[(int(x.shape[-2]), int(x.shape[-1]), vl, "block_max_tensor" in kw)] += 1
        return inner(x, **kw)

    monkeypatch.setattr(ix_mod, "topk_large_indices", logged)
    final_norm = layers[-1] == s.num_layers - 1
    # random ids (as testing/profile.PositionGolden: the prompt files are shorter than p + chunk; determinism only, the
    # reach depends on positions alone): "novel" seed 0, "code" (the other prompt between) seed 1
    vocab = int(s.get("checkpoint.config.vocab_size", 32000) or 32000)
    toks = {
        wl: torch.randint(0, vocab, (p + chunk,), generator=torch.Generator().manual_seed(seed))
        for seed, wl in enumerate(("novel", "code"))
    }
    t0 = time.time()
    first = _pair(model, layers, toks["novel"], p, chunk, final_norm)
    seen = dict(reach)
    _pair(model, layers, toks["code"], p, chunk, final_norm)  # another prompt between (warm)
    again = _pair(model, layers, toks["novel"], p, chunk, final_norm)
    res = compare(first, again)

    def is_a(vl):
        return isinstance(vl, int) and vl > 16384 and 512 < vl % 16384 <= 1024

    for key, c in sorted(seen.items(), key=str):
        print(
            f"TW.1 model reach: rows {key[0]} width {key[1]} valid {key[2]} two-level {key[3]}: {c} calls"
            f"{'  <- case A (32m+2 chunks)' if is_a(key[2]) else ''}"
        )
    case_a = sum(c for k, c in seen.items() if is_a(k[2]))
    print(
        f"TW.1 model determinism: chunks at {p - chunk} and {p} (size {chunk}), novel run 0 vs run 2 (code between), "
        f"{time.time() - t0:.0f} s: max |diff| per chunk {res['chunk_diff']}, served rows max |diff| "
        f"{res['state_diff']}, bits {res['bits']} ({len(first[1])} state tensors); case A calls a run {case_a}"
    )
    metrics.record("tk2_model_case_a_calls", case_a)
    metrics.record("determinism_max_abs_diff_tw1", max(max(res["chunk_diff"]), res["state_diff"]))
    metrics.record("determinism_elements_differ_tw1", res["bits"])
    assert case_a > 0, "the run never reached case A"
    assert res["bits"] == 0, f"not deterministic: first chunk {res['first_chunk']}, first state {res['first_state']}"
