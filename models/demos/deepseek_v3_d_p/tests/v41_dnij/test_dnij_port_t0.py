# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# isort: skip_file  (dnij_t0_common installs the CPU stub before the code under test is imported)
"""dnij port T0 (DS41F-0183, STUDY.md 5(d)): CPU only, stub ttnn, exact pass bar.

  * the slot word -> (slot, burst_last, last) mapping (tt-d-gen bits 28 / 29 / 30) under each DECODER_SKIP
  * empty-chunk acks, the sink wrapper (our runner's callable, their runner's LayerCompletionSink, a channel)
  * (the CP2 writer at chunk 5,120: test_dnij_cp2_writer.py; this file reads a CP2 burst back through the ring's map)
  * the shim end to end on a fake of THEIR runtime: bursts as tt-d-gen marks them (decoder_cone's rule), the export read
    back through the table, the guards that keep the acks truthful

Run (no conftest: the tree's root conftest imports the real ttnn):
    cd models/demos/deepseek_v3_d_p/tests/v41_dnij
    python -m pytest -p no:cacheprovider -p no:benchmark --noconftest -c /dev/null --rootdir . test_dnij_cp2_writer.py test_dnij_port_t0.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dnij_t0_common import (  # noqa: E402  (installs the stub first)
    CFG,
    CHUNK,
    D28,
    ENT,
    GOOD_SETTINGS as GOOD,
    KEY,
    L30,
    M29,
    SOURCES,
    WIN,
    cp2,
    export_for,
    golden,
    plain,
    ring_key_index,
    ring_unified_row,
    stub,
    ttnn,
)

import importlib  # noqa: E402
import os  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from models.demos.common.prefill import adapter as common_adapter  # noqa: E402
from models.demos.common.prefill import prefix_reuse  # noqa: E402
from models.demos.deepseek_v3_d_p.tt.v41 import decoder_cone, kv_export  # noqa: E402
from models.demos.deepseek_v3_d_p.tt.v41.config import V41Config  # noqa: E402
from models.demos.deepseek_v3_d_p.tt.v41.dnij import rm_writer  # noqa: E402
from models.demos.deepseek_v3_d_p.tt.v41.dnij import runtime as rt  # noqa: E402

__all__ = ["cp2", "plain"]  # (the fixtures, used by name)
# pytest's raises, not the expect_error fixture: these CPU-only tests run with --noconftest (the tree's root conftest,
# which provides expect_error, imports the real ttnn); each use is marked allow-pytest.raises.


def test_modules_come_from_this_tree():
    stub.assert_from_this_tree(kv_export, decoder_cone, prefix_reuse, rt, rm_writer, common_adapter)
    assert getattr(ttnn, "__dnij_stub__", False), "the real ttnn was imported"


# ---- 1. slot word / bit 28 ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "word, mode, want",
    [
        (3, "exact", (3, None, None)),  # unmarked header: every layer (an engine without mark_last_chunk)
        (3 | M29, "exact", (3, False, False)),  # a marked encoder chunk: the decoder skipped
        (3 | M29 | D28, "exact", (3, False, True)),  # a decoder chunk (pd_decoder_cone)
        (3 | M29 | L30 | D28, "exact", (3, True, True)),  # the burst's last chunk, a decoder chunk
        (3 | M29 | L30, "exact", (3, True, False)),  # the burst's last chunk, NOT a decoder chunk (cone check warns)
        (0 | M29 | D28, "off", (0, False, None)),  # off: every layer whatever the bit
        (5 | M29 | L30 | D28, "decode", (5, True, None)),  # decode: their _run forces False itself
        (3 | D28, "exact", (3 | D28, None, None)),  # bit 28 without bit 29 means nothing: the slot keeps it (refused)
    ],
)
def test_chunk_flags(word, mode, want):
    assert rt.chunk_flags(word, mode) == want


def test_chunk_flags_refuses_replay128():
    with pytest.raises(ValueError, match="replay128"):  # allow-pytest.raises: --noconftest
        rt.chunk_flags(3 | M29, "replay128")


@pytest.mark.parametrize(
    "mode, last, want",
    [
        ("exact", False, (True, False)),
        ("exact", True, (False, True)),
        ("exact", None, (False, True)),
        ("off", False, (False, False)),  # (never passed by the shim: off always gets None)
        ("off", None, (False, True)),
        ("decode", None, (True, True)),
        ("decode", True, (True, True)),
    ],
)
def test_model_chunk_mode_is_begin_chunk(mode, last, want):
    """(skip, snap) = their begin_chunk's (model.py:1553-1554) with _run's decode override (adapter.py:297-298)."""
    assert rt.model_chunk_mode(mode, last) == want


def test_window_layers():
    dec = frozenset(range(20, 40))
    ids = list(range(40))
    # exact, encoder chunk: 0..19 written by the shim (every) or not at all (snap)
    assert rt.window_layers(ids, dec, True, False, "every") == [(i, True) for i in range(20)]
    assert rt.window_layers(ids, dec, True, False, "snap") == []
    # exact decoder chunk / off: every layer, from the model's own snapshots
    assert rt.window_layers(ids, dec, False, True, "every") == [(i, False) for i in range(40)]
    assert rt.window_layers(ids, frozenset(), False, True, "snap") == [(i, False) for i in range(40)]
    # decode: the encoder's snapshots only
    assert rt.window_layers(ids, dec, True, True, "every") == [(i, False) for i in range(20)]


def test_check_settings():
    assert rt.check_settings(GOOD.get) == []
    for name, bad in (
        ("SKIP_TAIL_START", "cap"),
        ("KV_BLOCK_SIZE", 64),
        ("WINDOW_KV_KEEP", "full"),
        ("CKV_FORMAT", "bfp4_rows"),
        ("PACKED", "on"),
        ("DECODER_SKIP", "replay128"),
    ):
        probs = rt.check_settings({**GOOD, name: bad}.get)
        assert len(probs) == 1 and name in probs[0], (name, probs)
    assert rt.check_settings({**GOOD, "DECODER_SKIP": "off", "SKIP_TAIL_START": "cap"}.get) == []  # (cap: exact only)


# ---- 2. the sink wrapper ------------------------------------------------------------------------------------------------
class ObjSink:
    def __init__(self):
        self.calls = []

    def layers_completed(self, l0, l1, slot, p0, p1):
        self.calls.append((l0, l1, slot, p0, p1))


class Chan:
    def __init__(self):
        self.n = 0

    def inject(self, k):
        self.n += k


def test_ack_sink_apis():
    s = rt.AckSink()
    assert not s.connected and s.chunk_done(range(40), 1, 0, 5120, 7) == 0
    got = []
    s.set_sink(lambda layer, rid: got.append((layer, rid)))
    assert s.chunk_done(range(40), 1, 0, 5120, 7) == 40 and got == [(L, 7) for L in range(40)]
    obj = ObjSink()
    s.set_sink(obj)
    assert s.records == 0  # (counts THEIR sink's records only: the ack bridge's flush target)
    assert s.chunk_done(range(40), 1, 0, 5120, 7) == 40 and obj.calls == [(L, L + 1, 1, 0, 5120) for L in range(40)]
    assert s.chunk_done(range(40), 1, 5120, 5120, 8) == 40 and s.records == 80
    s.set_sink(ObjSink())
    assert s.records == 0
    ch = Chan()
    s.set_channel(ch)
    assert s.chunk_done(range(40), 1, 0, 5120, 7) == 40 and ch.n == 40
    with pytest.raises(TypeError):  # allow-pytest.raises: --noconftest
        s.set_sink(object())


# ---- 4. the shim on a fake of THEIR runtime ----------------------------------------------------------------------------------
class FakeSlab:
    """tt/served.CacheSlab of one (slot, layer) window snapshot: 128 x 512 bf16 rows (``slice_rows`` is the device read)."""

    def __init__(self):
        self.rows = torch.zeros(128, 512, dtype=torch.bfloat16)

    def slice_rows(self, lo, hi):
        return stub.FakeTensor(self.rows[lo:hi].clone()[None, None], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)


class FakeWindow:
    """tt/attention.TtWindowCache under WINDOW_KV_KEEP=snapshot128: the layer's ring (which positions it holds) and its served
    snapshot, written by ``write_snapshot`` as theirs (attention.py:1311-1364: position p at row p % 128 for p in
    [cap - 128, cap), rows the ring does not hold zero and noted in snap_missing)."""

    def __init__(self, layer: int, max_seq: int):
        self.layer, self.held = layer, torch.zeros(max_seq, dtype=torch.bool)
        self.snap, self.snap_cap, self.snap_missing, self.snapshot_writes = FakeSlab(), None, None, 0

    def write_rows(self, p0, p1):
        self.held[p0:p1] = True

    def skip(self, p0, p1):
        self.held[p0:p1] = False

    def write_snapshot(self, end):
        cap = end // 128 * 128
        pos = torch.arange(max(0, cap - 128), cap)
        held = self.held[pos]
        rows = golden(WIN, self.layer, pos, 512)
        rows[~held] = 0
        self.snap.rows[pos % 128] = rows
        self.snap_cap, self.snap_missing = cap, None if bool(held.all()) else (int(pos[0]), int(pos[-1]) + 1)
        self.snapshot_writes += 1


class FakeServedRows:
    """tt/compressor.TtServedRows: the shim reads ``ratio`` and wraps ``write``."""

    def __init__(self, ratio):
        self.ratio, self.calls = ratio, []

    def write(self, rows_rm, start, end, table=True, idx=None):
        assert rows_rm.is_allocated()
        self.calls.append((int(start), int(end)))


class FakeState:
    def __init__(self, max_seq):
        self.window = {i: FakeWindow(i, max_seq) for i in range(40)}
        self.compress = {
            i: SimpleNamespace(ckv=FakeServedRows(r), index_k=FakeServedRows(r)) for i, r in SOURCES.items()
        }


class FakeModel:
    def __init__(self, skip_mode):
        self.skip_mode = skip_mode
        self.decoder = list(range(20, 40)) if skip_mode != "off" else []
        self._decoder_set = frozenset(self.decoder)
        self._skip = self._snap = None


class FakeInner:
    """THEIR DS41PrefillRuntime at the level the shim uses it: its prefill_chunk checks (adapter.py:471-477), _run's decode
    override (adapter.py:297-298), begin_chunk's skip / snap (model.py:1553-1554), _layer's per-layer order
    (model.py:2222-2257: a skipped decoder layer writes no window rows, layer 20 runs kv_only = its compressor write;
    every run layer writes its window rows then, unless the chunk is marked not-last, its snapshot), and TtCompressor.write
    (compressor.py:1283-1330: entries then keys, each [1, 1, chunk / r, width] bf16 RM, rows of incomplete groups zero,
    freed after the write)."""

    def __init__(self, skip_mode="exact", chunk=CHUNK, max_seq=4 * CHUNK, users=2):
        self.mesh_device, self.model, self.layer_ids = stub.MESH, FakeModel(skip_mode), list(range(40))
        self.config = SimpleNamespace(
            chunk_size=chunk,
            max_seq_len=max_seq,
            num_users=users,
            first_layer_idx=0,
            num_layers=40,
            sp_axis=0,
            tp_axis=1,
            is_first_rank=True,
            is_last_rank=True,
            use_trace=False,
            mesh_shape=(8, 4),
        )
        self.states, self.chunks, self.compiled = {}, [], 0
        self.drop_keys_of = None  # (test hooks: a source whose key write never happens / keys before entries)
        self.keys_first = False

    def state(self, kv, slot):
        return self.states.setdefault((id(kv), int(slot)), FakeState(self.config.max_seq_len))

    def make_chunk_input(self, ids, start=0):
        return stub.FakeTensor(torch.as_tensor(list(ids), dtype=torch.int64)[None, None].to(torch.bfloat16))

    def compile(self, kv):
        self.compiled += 1
        st = self.state(kv, 0)
        self._compressor_write(st, 2, 0, self.config.chunk_size)  # (their warm-up writes: never exported)

    def prefill_chunk(self, inp, kv, *, slot_id, actual_start, actual_end, request_id=0, last=None, **_):
        c, m = self.config.chunk_size, self.config.max_seq_len
        start, end = int(actual_start), int(actual_end)
        assert start % 32 == 0 and start < end <= min(start + c, m) and start + c <= m, (start, end)
        assert 0 <= int(slot_id) < self.config.num_users
        assert inp.is_allocated()
        self.chunks.append((int(slot_id), start, end, last))
        model = self.model
        if model.skip_mode == "decode":
            last = False
        model._skip = bool(model.decoder) and last is False and model.skip_mode != "off"
        model._snap = last is not False or model.skip_mode == "decode"
        st = self.state(kv, slot_id)
        for i in range(40):
            if i in model._decoder_set and model._skip:
                st.window[i].skip(start, start + c)
                if i == 20:
                    self._compressor_write(st, i, start, end)
                continue
            if i in SOURCES:
                self._compressor_write(st, i, start, end)
            st.window[i].write_rows(start, end)
            if model._snap:
                st.window[i].write_snapshot(end)

    def _compressor_write(self, st, i, start, end):
        r, c = SOURCES[i], self.config.chunk_size
        n, valid = c // r, end // r - start // r
        pos = torch.arange(start // r, start // r + n)
        ckv, k = golden(ENT, i, pos, 512), golden(KEY, i, pos, 128)
        ckv[valid:], k[valid:] = 0, 0
        caches = st.compress[i]
        order = (
            [(k, caches.index_k), (ckv, caches.ckv)] if self.keys_first else [(ckv, caches.ckv), (k, caches.index_k)]
        )
        for t, cache in order:
            if self.drop_keys_of == i and cache is caches.index_k:
                continue
            rm = stub.FakeTensor(t[None, None].clone(), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
            cache.write(rm, start, end)
            ttnn.deallocate(rm)


def make_shim(skip_mode="exact", windows="every", users=2, max_seq=4 * CHUNK, decoder=None):
    inner = FakeInner(skip_mode, max_seq=max_seq, users=users)
    shim = rt.DnijPortRuntime(inner, CFG, settings_get={**GOOD, "DECODER_SKIP": skip_mode}.get, windows=windows)
    exp = export_for(max_seq, users=users, decoder=skip_mode != "decode" if decoder is None else decoder)
    kv = rt.DnijPortKv(their=SimpleNamespace(layer_ids=list(range(40))), export=exp, cfg=CFG)
    acks = []
    shim.set_layer_completion_sink(lambda layer, rid: acks.append((layer, rid)))
    return shim, inner, kv, acks


def burst_words(slot: int, prompt_len: int, chunk: int = CHUNK):
    """[(word, start, end)] of a burst as tt-d-gen sends it with mark_last_chunk + pd_decoder_cone 2541 single (policy L):
    the migrated prefix S' = decoder_prefix_cap, chunks of ``chunk`` from 0, bit 28 on the chunks covering its last cone.
    """
    S = decoder_cone.decoder_prefix_cap(prompt_len, chunk=chunk, single_chunk=True)
    out = []
    for s in range(0, S, chunk):
        e = min(s + chunk, S)
        w = slot | M29 | (L30 if e == S else 0) | (D28 if decoder_cone.is_decoder_chunk(e, S) else 0)
        out.append((w, s, e))
    return S, out


def run_burst(shim, kv, slot, prompt_len, rid0=0):
    S, words = burst_words(slot, prompt_len)
    for j, (w, s, e) in enumerate(words):
        md = stub.FakeTensor(torch.zeros(1, 1, 1, 3, dtype=torch.bfloat16))
        inp = shim.make_chunk_input([0] * (e - s), s)
        shim.prefill_chunk(inp, kv, slot_id=w, actual_start=s, actual_end=e, request_id=rid0 + j, metadata_msg=md)
        assert not md.is_allocated()  # (the shim frees each chunk's metadata, as our runtime does)
    return S, words


def expected_rows(group: str, L: int, chip: int, local: torch.Tensor, S: int, decoder_windows: bool, ic: int):
    """What the ring holds at (chip, local rows) of ``group`` / layer L after a prompt whose migrated prefix is S (CP2), from
    the ring's map and the golden rows; NaN marks rows not checked (window ring rows older than the last carry, rows past
    the prefix)."""
    role = CFG.role(L)
    out = torch.full((len(local), 512 if group != "index_k" else 128), float("nan"))
    if group == "index_k":
        w = ring_key_index(chip, local, ic)
        ok = w < S // role.compress_ratio
        if bool(ok.any()):
            out[ok] = golden(KEY, role.kv_source, w[ok], 128).float()
        return out
    R = ring_unified_row(chip, local)
    p = last_carry_position(R, S)
    carry = (R < 256) & (p < S)
    if bool(carry.any()):
        out[carry] = golden(WIN, L, p[carry], 512).float() if decoder_windows else 0.0
    ent = (R >= 256) & (R - 256 < S // role.compress_ratio)
    if bool(ent.any()):
        out[ent] = golden(ENT, role.kv_source, (R - 256)[ent], 512).float()
    return out


def last_carry_position(ring_row: torch.Tensor, S: int) -> torch.Tensor:
    """The position p in [S - 128, S) with p % 256 == ring_row (>= S where the last carry has none)."""
    return (S - 128) + (ring_row - (S - 128)) % 256


def check_export_cp2(exp, slot: int, S: int, ic: int, decoder_windows=lambda L: True):
    """Every (config, layer, 32-row chunk) the table hands the ring vs the ring map's expectation; swa_window rows of the last
    carry; returns the number of rows compared."""
    n_cmp = 0
    for g, L, pos, t, b, row in kv_export.table_rows(exp, CFG, slot=slot, prompt_tokens=S):
        got = t.t[b, 0, row : row + 32].float()
        if g == "swa_window":
            want = torch.full_like(got, float("nan"))
            p = last_carry_position(torch.arange(pos, pos + 32), S)
            if bool((p < S).any()):
                want[p < S] = golden(WIN, L, p[p < S], 512).float()
        else:
            half = (
                256 + exp.max_seq_len // CFG.role(L).compress_ratio
            ) // 2  # (the ring's split_half, P = the capacity)
            chip = 0 if pos < half else 1
            local = torch.arange(pos - chip * half, pos - chip * half + 32)
            want = expected_rows(g, L, chip, local, S, decoder_windows(L), ic)
        keep = ~torch.isnan(want[:, 0])
        assert torch.equal(
            got[keep], want[keep]
        ), f"{g} layer {L} position {pos}: {(got[keep] != want[keep]).sum()} values differ"
        n_cmp += int(keep.sum())
    return n_cmp


def test_shim_burst_exact_cp2_chunk5120(cp2):
    """A 4-chunk burst at 5,120 tokens (S' = 17,920: its last chunk [15360, 17920) is 2,560 >= 2,541 long, the only decoder
    chunk), DECODER_SKIP=exact: their model sees last = False, False, False, True; the export read through the table equals
    the ring map's rows for every layer (windows of all 40 at the seal, entries / keys of 2 / 8 / 14 / 20 and their
    consumers' aliases); 40 acks a chunk; the cone check passes."""
    ic = cp2
    shim, inner, kv, acks = make_shim("exact")
    S, words = run_burst(shim, kv, 1, 18000)
    assert S == 17920 and [w & D28 != 0 for w, _, _ in words] == [False, False, False, True]
    assert [c[3] for c in inner.chunks] == [False, False, False, True]
    assert acks == [(L, j) for j in range(4) for L in range(40)]
    assert shim.cone_checks == [(1, S, 15360, True)]
    n = check_export_cp2(kv.export, 1, S, ic)
    assert n > 40 * 128
    # slot 0 untouched (zero), slot 1's state only
    assert all(float(t.t[: t.shape[0] // 2].abs().sum()) == 0 for k, t in kv.export.tensors().items() if k != "zero")


def test_shim_off_plain_layout(plain):
    """DECODER_SKIP=off, no CP2: every chunk runs every layer (last None), snapshots every chunk; read_back (the plain contract
    order: windows at p % 256, entries at 256 + w, keys at w) equals the golden rows."""
    shim, inner, kv, acks = make_shim("off")
    S, words = run_burst(shim, kv, 0, 12000)
    assert S == 10240 and all(
        c[3] is None for c in inner.chunks
    )  # (policy L cut floor128(11999) = 11904 back to 10240)
    rb = kv_export.read_back(kv.export, CFG, 0, S)
    for L in range(40):
        role = CFG.role(L)
        g = "swa_window" if not role.compress_ratio else "csa_unified"
        win = rb[L][g][:256].float()
        for p in range(S - 128, S):
            assert torch.equal(win[p % 256], golden(WIN, L, [p], 512)[0].float()), (L, p)
        if role.compress_ratio:
            r, src = role.compress_ratio, role.kv_source
            ent = rb[L]["csa_unified"][256 : 256 + S // r].float()
            assert torch.equal(ent, golden(ENT, src, range(S // r), 512).float()), L
            if "index_k" in rb[L]:
                assert torch.equal(rb[L]["index_k"][: S // r].float(), golden(KEY, src, range(S // r), 128).float()), L
    assert len(acks) == 40 * len(words)


def test_shim_windows_every_vs_snap(plain):
    """After the first (encoder) chunk of an exact burst: 'every' has exported layers 0..19's carry (the shim rewrote their
    snapshots from the ring), 'snap' has not; the decoder layers (20..39) are zero in both."""
    for mode in ("every", "snap"):
        shim, inner, kv, _ = make_shim("exact", windows=mode)
        _, words = burst_words(0, 18000)
        w, s, e = words[0]
        shim.prefill_chunk(shim.make_chunk_input([0] * (e - s)), kv, slot_id=w, actual_start=s, actual_end=e)
        rb = kv_export.read_back(kv.export, CFG, 0, e)
        row = (e - 128) % 256
        for L in (0, 5, 19, 20, 30):
            g = "swa_window" if L < 2 else "csa_unified"
            got = rb[L][g][row : row + 128].float()
            want = golden(WIN, L, range(e - 128, e), 512).float()
            if mode == "every" and L < 20:
                assert torch.equal(got, want), (mode, L)
            else:
                assert float(got.abs().sum()) == 0, (mode, L)


def test_empty_chunk_acks_only(plain):
    shim, inner, kv, acks = make_shim("exact")
    before = {k: t.t.clone() for k, t in kv.export.tensors().items()}
    inp, md = shim.make_chunk_input([0] * 32), stub.FakeTensor(torch.zeros(1, 1, 1, 3))
    word = 1 | M29 | L30
    assert (
        shim.prefill_chunk(inp, kv, slot_id=word, actual_start=5120, actual_end=5120, request_id=9, metadata_msg=md)
        is None
    )
    assert inner.chunks == [] and acks == [(L, 9) for L in range(40)]
    assert not inp.is_allocated() and not md.is_allocated()
    assert all(torch.equal(before[k], t.t) for k, t in kv.export.tensors().items())
    obj = ObjSink()
    shim.set_layer_completion_sink(obj)
    shim.prefill_chunk(None, kv, slot_id=word, actual_start=0, actual_end=0, request_id=10)
    assert obj.calls == [(L, L + 1, 1, 0, 0) for L in range(40)] and shim.chunks == {"computed": 0, "empty": 2}


def test_multi_slot_isolation(plain):
    """Slot 1's request (its chunk 0 zeroes ITS rows) leaves slot 0's export intact."""
    shim, inner, kv, _ = make_shim("exact")
    S0, _ = run_burst(shim, kv, 0, 12000)
    snap0 = {k: t.t[: t.shape[0] // 2].clone() for k, t in kv.export.tensors().items() if k != "zero"}
    run_burst(shim, kv, 1, 6000, rid0=100)
    for k, t in kv.export.tensors().items():
        if k != "zero":
            assert torch.equal(t.t[: t.shape[0] // 2], snap0[k]), k
    rb = kv_export.read_back(kv.export, CFG, 0, S0)
    assert torch.equal(rb[2]["csa_unified"][256 : 256 + S0 // 2].float(), golden(ENT, 2, range(S0 // 2), 512).float())


def test_new_request_zeroes_its_slot(plain):
    """DS4F-0271 on the port: a shorter request on a slot that held a longer one leaves no row of the old one (chunk 0 zeroes
    the slot's export rows): entries / keys past the new prefix and the decoder layers' old carry rows are zero."""
    shim, inner, kv, _ = make_shim("exact")
    run_burst(shim, kv, 0, 18000)  # S' 17920
    S, _ = run_burst(shim, kv, 0, 6000)  # S' 5120, one decoder chunk
    assert S == 5120
    rb = kv_export.read_back(kv.export, CFG, 0, 17920)
    assert float(rb[2]["csa_unified"][256 + S // 2 :].abs().sum()) == 0
    assert float(rb[20]["index_k"][S:].abs().sum()) == 0
    old = (17920 - 128) % 256  # (the old burst's carry rows, not the new one's)
    new = (S - 128) % 256
    assert (
        old == new == 128
    )  # (both carries at ring rows [128, 256): the new one overwrote it, rows [0, 128) stay zero)
    assert float(rb[30]["csa_unified"][:128].abs().sum()) == 0
    assert torch.equal(rb[30]["csa_unified"][128:256].float(), golden(WIN, 30, range(S - 128, S), 512).float())


def test_shim_burst_policy_m(plain):
    """pd_decoder_cone without single_chunk (policy M): S' = 11,904 and TWO decoder chunks [5120, 10240), [10240, 11904); the
    burst's last chunk (bit 30) is only the second. The decoder runs from 5,120 (>= 2,541 before the end: exact)."""
    shim, inner, kv, _ = make_shim("exact")
    S = decoder_cone.decoder_prefix_cap(12000, chunk=CHUNK, single_chunk=False)
    assert S == 11904
    for s in range(0, S, CHUNK):
        e = min(s + CHUNK, S)
        w = 0 | M29 | (L30 if e == S else 0) | (D28 if decoder_cone.is_decoder_chunk(e, S) else 0)
        shim.prefill_chunk(shim.make_chunk_input([0] * (e - s), s), kv, slot_id=w, actual_start=s, actual_end=e)
    assert [c[3] for c in inner.chunks] == [False, True, True]
    assert shim.cone_checks == [(0, S, CHUNK, True)]
    rb = kv_export.read_back(kv.export, CFG, 0, S)
    for L in (0, 19, 20, 39):
        g = "swa_window" if L < 2 else "csa_unified"
        assert torch.equal(rb[L][g][(S - 128) % 256 :][:128].float(), golden(WIN, L, range(S - 128, S), 512).float()), L


def test_guards_keep_the_acks_truthful(plain):
    """A source whose keys never arrive, or keys before entries, fails the chunk BEFORE any ack."""
    for hook in ("drop", "keys_first"):
        shim, inner, kv, acks = make_shim("exact")
        if hook == "drop":
            inner.drop_keys_of = 8
        else:
            inner.keys_first = True
        _, words = burst_words(0, 12000)
        w, s, e = words[0]
        with pytest.raises(RuntimeError, match="index keys"):  # allow-pytest.raises: --noconftest
            shim.prefill_chunk(shim.make_chunk_input([0] * (e - s)), kv, slot_id=w, actual_start=s, actual_end=e)
        assert acks == []


def test_cone_warning_on_a_burst_without_decoder_chunk(plain):
    shim, inner, kv, _ = make_shim("exact")
    _, words = burst_words(0, 12000)
    for j, (w, s, e) in enumerate(words):
        w &= ~D28  # (an engine that marks the burst's end but never a decoder chunk)
        shim.prefill_chunk(shim.make_chunk_input([0] * (e - s)), kv, slot_id=w, actual_start=s, actual_end=e)
    assert shim.cone_checks == [(0, words[-1][2], None, False)]


def test_refusals(plain):
    shim, inner, kv, acks = make_shim("exact")
    md = stub.FakeTensor(torch.zeros(1, 1, 1, 3))
    # bit 28 without bit 29: an invalid slot, not a decoder chunk
    with pytest.raises(ValueError, match="not in"):  # allow-pytest.raises: --noconftest
        shim.prefill_chunk(None, kv, slot_id=1 | D28, actual_start=0, actual_end=5120, metadata_msg=md)
    assert not md.is_allocated()
    with pytest.raises(NotImplementedError):  # allow-pytest.raises: --noconftest
        shim.prefill_chunk(None, kv, slot_id=1, actual_start=0, actual_end=5120, d2h_service=object())
    with pytest.raises(ValueError, match="multiple of 128"):  # allow-pytest.raises: --noconftest
        shim.prefill_chunk(shim.make_chunk_input([0] * 5000), kv, slot_id=1 | M29, actual_start=0, actual_end=5000)
    with pytest.raises(ValueError, match="SKIP_TAIL_START"):  # allow-pytest.raises: --noconftest
        rt.DnijPortRuntime(FakeInner("exact"), CFG, settings_get={**GOOD, "SKIP_TAIL_START": "cap"}.get)
    with pytest.raises(ValueError, match="the model runs"):  # allow-pytest.raises: --noconftest
        rt.DnijPortRuntime(FakeInner("off"), CFG, settings_get=GOOD.get)
    assert acks == [] and inner.chunks == []


def test_compile_warms_our_kinds_then_zeroes(plain):
    shim, inner, kv, acks = make_shim("exact")
    fills0 = len(stub.STATS["fill"])
    shim.compile(kv)
    c = CHUNK
    assert inner.compiled == 1
    assert [x[1:] for x in inner.chunks] == [(0, c, False), (c, 2 * c, True), (0, c, False), (c, 2 * c - 128, True)]
    # both window ring offsets were written for the swa layers ((E - 128) % 256 = 128 and 0)
    swa_rows = {f[2] for f in stub.STATS["fill"][fills0:] if f[0] == kv.export.swa._addr and f[3] == 128}
    assert {0, 128} <= swa_rows, swa_rows
    assert acks == [] and all(float(t.t.abs().sum()) == 0 for t in kv.export.tensors().values())
    st = inner.states[(id(kv.their), 0)]
    assert st.compress[2].ckv.calls[0] == (0, c)  # (their warm-up's write, before the taps)
    rm = stub.FakeTensor(golden(ENT, 2, range(c // 2), 512)[None, None], ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    st.compress[2].ckv.write(rm, 0, c)  # a tapped write outside a chunk (their compile, a host load): nothing exported
    assert all(float(t.t.abs().sum()) == 0 for t in kv.export.tensors().values())


def test_registry_and_migration_hooks(plain):
    path = common_adapter.ADAPTER_PATHS["deepseek_v41_flash_dnij"]
    mod, cls = path.split(":")
    A = getattr(importlib.import_module(mod), cls)
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import DS41PrefillAdapter

    assert issubclass(A, DS41PrefillAdapter) and A.name == "deepseek_v41_flash_dnij"
    shim, _, kv, _ = make_shim("exact")
    st = shim.kv_migration_stages(kv, 0, 40)
    assert len(st) == 1 and (st[0].base_addr, st[0].first_layer, st[0].count) == (kv.export.swa.buffer_address(), 0, 40)


@pytest.mark.skipif(
    not os.path.exists("/mnt/tt-data/sdawle/models/DeepSeek-V4.1-Flash-1017/inference/config.json"),
    reason="the 1017 checkpoint's inference/config.json is not mounted",
)
def test_cfg_matches_the_1017_checkpoint():
    real = V41Config.load("/mnt/tt-data/sdawle/models/DeepSeek-V4.1-Flash-1017")
    assert [real.role(L) for L in range(40)] == [CFG.role(L) for L in range(40)]


def test_dump_compare_uses_the_rings_rows():
    """dnij_compare (the T1 / T2 helper): equal dumps compare 1.0; a changed row the ring does not read at ``end`` (an older
    carry of the 256-row window ring) is ignored; a changed row it reads is caught."""
    import dnij_compare as dc

    end, n = 5120, 2560
    a = {
        "swa_window:0": golden(WIN, 0, range(256), 512),
        "csa_unified:2": golden(ENT, 2, range(256 + n), 512),
        "index_k:2": golden(KEY, 2, range(n), 128),
    }
    assert dc.used_rows("swa_window:0", 256, end).tolist() == list(range(128, 256))
    same = dc.compare_dumps(a, {k: v.clone() for k, v in a.items()}, end)
    assert all(abs(v[0] - 1.0) < 1e-12 and v[1] == 0.0 for v in same.values()), same
    b = {k: v.clone() for k, v in a.items()}
    b["swa_window:0"][5] += 1  # (ring row 5: an older carry at end 5120)
    assert dc.compare_dumps(a, b, end)["swa_window:0"][1] == 0.0
    b["csa_unified:2"][256 + 7] += 1  # (entry 7)
    p, d, rows = dc.compare_dumps(a, b, end)["csa_unified:2"]
    assert p < 1.0 - 1e-6 and d == 1.0 and rows == 128 + n


def test_export_mode(monkeypatch):
    """12-03: DNIJ_EXPORT (benchmark baseline knob) defaults to on and refuses anything but on / off."""
    monkeypatch.delenv("DNIJ_EXPORT", raising=False)
    assert rt.export_mode() == "on"
    monkeypatch.setenv("DNIJ_EXPORT", "off")
    assert rt.export_mode() == "off"
    monkeypatch.setenv("DNIJ_EXPORT", "0")
    with pytest.raises(ValueError, match="DNIJ_EXPORT"):  # allow-pytest.raises: --noconftest
        rt.export_mode()


@pytest.mark.parametrize("cp2_on", [True, False])
def test_table_extents_cover_every_position(cp2_on, monkeypatch):
    """12-03 (DS41F-0183): every (config, layer, position) the table yields for a FULL-capacity slot lies inside that config's
    max_sequence_length -- under CP2 with the ring's positions P == MAXSEQ (T4: 1,044,480 both), where chip 1's index keys
    reach ~P + 128 (host 34 hit TT_FATAL 'position 20480 >= max_sequence_length 20480 (config 2)'), and without CP2."""
    if cp2_on:
        monkeypatch.setenv("V41_EXPORT_CP2", "1")
        monkeypatch.setenv("V41_EXPORT_IDX_SHARD", "64")
        monkeypatch.setenv("V41_EXPORT_CP2_POSITIONS", "20480")
    else:
        monkeypatch.delenv("V41_EXPORT_CP2", raising=False)
    exp = export_for(20480)
    ext = kv_export.table_extents(exp)
    worst = {}
    for g, L, pos, t, b, row in kv_export.table_rows(exp, CFG, slot=0):
        assert pos + 32 <= ext[g], (g, L, pos, ext[g])
        worst[g] = max(worst.get(g, 0), pos + 32)
    assert set(worst) == {"swa_window", "csa_unified", "index_k"}
    if cp2_on:
        assert worst["index_k"] > exp.max_seq_len  # (the case the old extent max_seq_len missed)
