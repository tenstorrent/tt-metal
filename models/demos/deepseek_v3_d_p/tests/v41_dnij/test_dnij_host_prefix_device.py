# SPDX-License-Identifier: Apache-2.0
"""Opt-in real-mesh raw-table cold/restore differential. Never import hardware packages for host collection."""

import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

if os.environ.get("DNIJ_TEST_HOST_PREFIX_DEVICE") != "1":
    pytest.skip("explicit real-device prefix gate only", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnij_two_turn import CHUNK, two_turn
from test_dnij_port_device import (
    GROUPS,
    SPEC,
    PrefillRunParams,
    _resolve_unique_id,
    burst,
    device_timeout,
    get_adapter,
    mesh_parametrize,
    serialize_device_map,
    table_rows,
    ttnn,
)

pytestmark = device_timeout(SPEC)


def _harness(mesh_device, tmp_path, max_chunks=4):
    """The runtime + export of one slot and ``run(ids, check)`` (each boundary's KV digest, with and without the window rows)."""
    assert mesh_device is not None
    mesh = tuple(mesh_device.shape)
    adapter = get_adapter("deepseek_v41_flash_dnij")
    hf = adapter.load_hf_config()
    hf.max_seq_len = max_chunks * CHUNK
    params = PrefillRunParams(
        mesh_shape=mesh,
        num_layers=40,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        max_seq_len=hf.max_seq_len,
        chunk_size=CHUNK,
        num_users=1,
        capacity_factor=8,
        num_links=2,
        gate_mode_name=adapter.default_gate_mode,
        kv_only_last_layer=True,
        weight_cache_path=adapter.weight_cache_path(mesh),
    )
    kw = dict(mesh_device=mesh_device, hf_config=hf, params=params)
    rt, kv = adapter.build_runtime(**kw), adapter.allocate_kv_cache(**kw)
    assert rt.windows == "every" and rt.export == "on" and rt.host_prefix
    path = rt.build_kv_chunk_table(kv, str(tmp_path / "table.pb"))
    table = ttnn.experimental.disaggregation.import_from_protobuf_file(path)
    names = json.loads(Path(serialize_device_map(mesh_device, str(tmp_path / "map.json"))).read_text())
    devs = {tuple(map(int, k.split(":"))): int(v) for k, v in names.items()}
    acks, reports = [], []
    rt.set_reuse_table(SimpleNamespace(set=lambda s, n: reports.append((s, n))))
    rt.set_layer_completion_sink(lambda layer, rid: acks.append((layer, rid)))

    def layout(windows=True):
        """``windows`` False (DS41F-0183 deferral): without the window export's rows (exp.swa / exp.win), which tt-d-gen
        migrates only at a burst's seal (kvm_client.cpp finish_burst, below the stream floor)."""
        blocks, chips, groups = {}, {}, set()
        for g, layer, pos, tensor, _, _ in table_rows(kv.export, kv.cfg, slot=0):
            if not windows and (tensor is kv.export.swa or tensor is kv.export.win):
                continue
            loc = table.lookup(layer, pos, 0, GROUPS.index(g))
            assert loc.size_bytes
            groups.add(g)
            ix = int(loc.device_group_index)
            if ix not in chips:
                nodes = table.get_device_group(loc.device_group_index).fabric_node_ids
                chips[ix] = [_resolve_unique_id([node], devs) for node in nodes]
                assert chips[ix]
            for chip in chips[ix]:
                blocks.setdefault(chip, set()).add((loc.noc_addr, loc.size_bytes))
        # Coalesce adjacent mapped bytes, deduplicating the same source exported through many layers.
        by_chip = {}
        for chip, spans in blocks.items():
            ranges = []
            for addr, size in sorted(spans):
                if ranges and addr == ranges[-1][1] and addr + size - ranges[-1][0] <= 1 << 20:
                    ranges[-1][1] += size
                else:
                    ranges.append([addr, addr + size])
            by_chip[chip] = ranges
        assert (groups == set(GROUPS) or not windows) and set(by_chip) == set(devs.values())
        return by_chip

    by_chip_all, by_chip_nowin = layout(), layout(windows=False)

    def digest(end, by_chip):
        hashes = {}
        # Batch across chips; bounded to at most one MiB per chip at a time.
        for n in range(max(map(len, by_chip.values()))):
            batch = [(chip, *ranges[n]) for chip, ranges in by_chip.items() if n < len(ranges)]
            raw = memoryview(
                ttnn.experimental.disaggregation.read_dram_umd_batch(
                    [c for c, _, _ in batch],
                    [lo for _, lo, _ in batch],
                    [hi - lo for _, lo, hi in batch],
                )
            )
            offset = 0
            for chip, lo, hi in batch:
                nxt = offset + hi - lo
                hashes[chip, lo, hi] = hashlib.sha256(raw[offset:nxt]).digest()
                offset = nxt
            assert offset == len(raw)
        assert hashes
        print(
            f"KV digest end={end} configs={len(GROUPS)} chips={len(by_chip)} "
            f"mapped_bytes={sum(hi-lo for _, lo, hi in hashes)}",
            flush=True,
        )
        return hashes

    def run(ids, check, coalesced=False):
        """``coalesced`` (DNIJ_ACK_COALESCE): a held chunk has no acks and no sync yet, so it gets no digest (None); the
        acks of the whole turn are checked at its end, in push order."""
        out = []
        acks.clear()
        n = 0
        for rid, (word, start, end) in enumerate(burst(len(ids), CHUNK)):
            n += 1
            inp = rt.make_chunk_input(ids[start:end], start)
            if not coalesced:
                acks.clear()
            was = rt.chunks["restored"] + len(getattr(rt, "_owed", ()))
            try:
                rt.prefill_chunk(inp, kv, slot_id=word, actual_start=start, actual_end=end, request_id=rid)
            finally:
                ttnn.deallocate(inp)
            if not coalesced:
                assert acks == [(i, rid) for i in range(40)]
            elif getattr(rt, "_owed", None):
                out.append(None)  # (held: nothing synced or acked yet)
                continue
            restored = rt.chunks["restored"] + len(getattr(rt, "_owed", ())) != was
            if check:
                state = rt.inner.state(kv.their, 0)
                if state.engram_where == "device":
                    history = ttnn.to_torch(ttnn.get_device_tensors(state.ids_dev)[0]).reshape(-1)
                else:
                    history = state.history
                    for layer, engram in rt.model.engram.items():
                        tail = state.tail[layer].reshape(-1)
                        assert tail.tolist() == engram.hasher.token_map[history[end - tail.numel() : end]].tolist()
                assert history[:end].tolist() == ids[:end]
                out.append((digest(end, by_chip_all), digest(end, by_chip_nowin), restored))
        if coalesced:
            assert acks == [(i, rid) for rid in range(n) for i in range(40)], "acks not in push order"
        assert rt.cone_checks[-1][-1]
        return out

    return rt, kv, run, reports


def _slot_pages(rt, kv, n_tokens):
    """DNIJ_RESTORE_PAGES (DS41F-0178 #1): every slot-cache page of slot 0's full chunks [0, n_tokens), every chip:
    {(chunk start, run index): [per-chip rows]} (restore_pages.runs' order)."""
    from models.demos.deepseek_v3_d_p.tt.v41.dnij import restore_pages as rp

    st = rt.inner.state(kv.their, 0)
    out = {}
    for start in range(0, n_tokens - CHUNK + 1, CHUNK):
        for j, (cache, t, p0, n) in enumerate(rp.runs(rt, st, start, start + CHUNK)):
            lo = p0 - t.batch * t.rows
            sl = t.slice_rows(lo, lo + n)
            out[start, j] = [ttnn.to_torch(x).clone() for x in ttnn.get_device_tensors(sl)]
            ttnn.deallocate(sl)
    return out


def _same_pages(want, got, tag):
    assert got.keys() == want.keys(), tag
    for k in want:
        assert len(got[k]) == len(want[k]), (tag, k)
        for chip, (a, b) in enumerate(zip(want[k], got[k])):
            assert a.dtype == b.dtype and a.shape == b.shape and bool((a.view(-1) == b.view(-1)).all()), (tag, k, chip)


def _same(cold, warm, defer, tag=""):
    for boundary, ((want_all, want_nowin, _), (got_all, got_nowin, restored)) in enumerate(zip(cold, warm), 1):
        # A restored chunk under the deferral leaves its window export for the next chunk / the seal: compare it
        # without the window rows there; every other boundary (the computed chunks, the seal) byte-for-byte, windows too.
        want, got = (want_nowin, got_nowin) if (restored and defer) else (want_all, got_all)
        assert got.keys() == want.keys()
        for key in want:
            assert got[key] == want[key], (tag, boundary, restored, key)


@mesh_parametrize
def test_cold_vs_restored(mesh_device, tmp_path):
    """Run also with DNIJ_RESTORE_XK=1 (DS41F-0178 12-14): the restored chunks' keys written one fill a chip must leave every
    exported byte as the cold prefill does."""
    rt, kv, run, reports = _harness(mesh_device, tmp_path)
    a, b = two_turn()
    cache, rt.host_prefix = rt.host_prefix, None
    cold = run(b, True)
    rt.host_prefix = cache
    pages = os.environ.get("DNIJ_RESTORE_PAGES") == "1"  # DS41F-0178 #1: the slot caches restored from their pages
    xpages = pages and os.environ.get("DNIJ_RESTORE_XPAGES") == "1"  # #1b: the export rows by page copy too
    cold_pages = _slot_pages(rt, kv, len(b)) if pages else None
    run(a, False)
    run([v ^ 1 for v in a], False)  # displace the slot: no accidental success via untouched private rows
    reports.clear()
    before = rt.chunks.copy()
    warm = run(b, True)
    assert [n for _, n in reports] == [CHUNK, 2 * CHUNK, 2 * CHUNK, 2 * CHUNK]
    assert rt.chunks["computed"] - before["computed"] == 2
    assert rt.chunks["restored"] - before["restored"] == 2
    defer = os.environ.get("DNIJ_RESTORE_DEFER", "1") == "1"
    for boundary, ((want_all, want_nowin, _), (got_all, got_nowin, restored)) in enumerate(zip(cold, warm), 1):
        # A restored chunk under the deferral leaves its window export for the next chunk / the seal: compare it
        # without the window rows there; every other boundary (the computed chunks, the seal) byte-for-byte, windows too.
        want, got = (want_nowin, got_nowin) if (restored and defer) else (want_all, got_all)
        assert got.keys() == want.keys()
        for key in want:
            assert got[key] == want[key], (boundary, restored, key)
    assert not warm[-1][2], "the last boundary must be a computed chunk (the seal: every window row compared)"
    hp = rt.host_prefix
    if pages:  # (the pages were captured when a computed the chunks: both restores of b take the paged path)
        assert hp.pages["hit"] == 2 and hp.pages["fallback"] == 0, hp.pages
        assert hp.pages["xpaged"] == (hp.pages["hit"] if xpages else 0), hp.pages
        _same_pages(cold_pages, _slot_pages(rt, kv, len(b)), "warm")
        print(f"restore pages after warm: {hp.pages}; slot pages identical", flush=True)
    else:
        assert hp.pages["hit"] == 0, hp.pages
    xkw = (
        rt.host_prefix.xk_written
    )  # DNIJ_RESTORE_XK: the 3 ratio-2 sources of each restored chunk, keys one fill a chip
    if os.environ.get("DNIJ_RESTORE_XK") == "1":
        assert xkw > 0 and xkw % 3 == 0, f"DNIJ_RESTORE_XK=1 but {xkw} key pieces were written by chip"
    else:
        assert xkw == 0, xkw
    print(f"restore keys by chip: {xkw} source key pieces", flush=True)
    dc = rt.host_prefix.devcache
    if (
        dc is not None
    ):  # DNIJ_RESTORE_DEVCACHE_MIB (DS41F-0178): restore b AGAIN, its records now served from the device cache
        hits0 = dc.hits
        run([v ^ 1 for v in a], False)  # displace the slot again (its own chunks restore too: paged hits)
        before = rt.chunks.copy()
        ph = hp.pages["hit"]
        warm2 = run(b, True)
        assert rt.chunks["restored"] - before["restored"] == 2
        assert dc.hits > hits0, f"no device-cache hit on the second warm restore ({dc.stats()})"
        print(f"device record cache after warm2: {dc.stats()}", flush=True)
        for boundary, ((want_all, want_nowin, _), (got_all, got_nowin, restored)) in enumerate(zip(cold, warm2), 1):
            want, got = (want_nowin, got_nowin) if (restored and defer) else (want_all, got_all)
            assert got.keys() == want.keys()
            for key in want:
                assert got[key] == want[key], ("devcache", boundary, restored, key)
        if pages:
            assert hp.pages["hit"] - ph == 2 and hp.pages["fallback"] == 0, (ph, hp.pages)
            assert hp.pages["xpaged"] == (hp.pages["hit"] if xpages else 0), hp.pages
            _same_pages(cold_pages, _slot_pages(rt, kv, len(b)), "warm2")
            print(f"restore pages after warm2: {hp.pages}; slot pages identical", flush=True)
    if os.environ.get("DNIJ_TEST_PREFIX_PAIRS") == "1":
        from dnij_prefix_pairs import benchmark

        assert os.environ["DS41_ENGRAM_TABLE"] == "resident" and os.environ["V41_EXPORT_CP2"] == "1"
        benchmark(rt, kv, b, burst(len(b), CHUNK))


@mesh_parametrize
def test_cone_chunk_capture(mesh_device, tmp_path):
    """DS41F-0178 (12-14) DNIJ_CAPTURE_CONE=1 on the device: turn b's final chunk (2,304 tokens) is shorter than the 2,541-token
    cone, so its full chunk [10240, 15360) runs all 40 layers -- and is captured. Turn c extends b; there that chunk is an
    ordinary encoder chunk and is RESTORED from the cone-chunk record. Every boundary of c, restored, must match c computed
    cold, every exported byte on every chip (windows too at the computed boundaries and the seal) -- i.e. what a cone chunk
    captures is what an encoder chunk would have."""
    assert os.environ.get("DNIJ_CAPTURE_CONE") == "1", "run with DNIJ_CAPTURE_CONE=1"
    rt, kv, run, reports = _harness(mesh_device, tmp_path, max_chunks=8)
    a, b = two_turn()
    c = b + [1 + (53 * i) % 70000 for i in range(6016)]  # 23,680 tokens (128-aligned): [10240, 15360) left the cone
    cache, rt.host_prefix = rt.host_prefix, None
    cold = run(c, True)
    rt.host_prefix = cache
    run(a, False)
    run(b, False)  # restores a's two chunks, computes (and captures) the cone chunk [10240, 15360)
    assert rt.host_prefix.cone["captured"] == 1, rt.host_prefix.cone
    run([v ^ 1 for v in a], False)  # displace the slot
    before = rt.chunks.copy()
    reports.clear()
    warm = run(c, True)
    assert rt.chunks["restored"] - before["restored"] == 3, (before, rt.chunks)
    assert rt.chunks["computed"] - before["computed"] == 2
    assert [n for _, n in reports][:3] == [CHUNK, 2 * CHUNK, 3 * CHUNK], reports
    assert [r for _, _, r in warm] == [True, True, True, False, False]
    _same(cold, warm, os.environ.get("DNIJ_RESTORE_DEFER", "1") == "1", "cone")


@mesh_parametrize
def test_cold_vs_restored_ackco(mesh_device, tmp_path, monkeypatch):
    """DS41F-0178 (12-15) DNIJ_RING_IDS + DNIJ_ACK_COALESCE: the warm turn's chunks take their ids from a host-ids ring
    (written as tt-d-gen writes it: the H2D payload in server order, before each push; DNIJ_RING_IDS_CHECK=1 compares every
    chunk with the device read) and its two restored chunks hold their sync + acks until the computed chunk settles them.
    Every exported byte at each settled boundary, every slot page after the turn, and the push-ordered acks equal the
    cold prefill's / test_cold_vs_restored's."""
    import torch

    from models.demos.common.prefill.runners.host_ids import HostIdsReader, HostIdsWriter
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import PAD_ID

    monkeypatch.setenv("DNIJ_RING_IDS_CHECK", "1")
    rt, kv, run, reports = _harness(mesh_device, tmp_path)
    a, b = two_turn()
    cache, rt.host_prefix = rt.host_prefix, None
    cold = run(b, True)
    rt.host_prefix = cache
    pages = os.environ.get("DNIJ_RESTORE_PAGES") == "1"
    cold_pages = _slot_pages(rt, kv, len(b)) if pages else None
    run(a, False)
    run([v ^ 1 for v in a], False)
    path = str(tmp_path / "tt_prefill_ids_ackco")
    writer = HostIdsWriter(path, CHUNK, n_entries=16)
    g = rt.inner.geo
    for word, start, end in burst(len(b), CHUNK):  # (the engine has pushed the whole turn: every next chunk is visible)
        nat = torch.full((CHUNK,), PAD_ID, dtype=torch.int64)
        nat[: end - start] = torch.as_tensor(b[start:end], dtype=torch.int64)
        writer.write(word, start, end, nat[g.server_rows(start).reshape(-1)].numpy().astype("<u4"))
    rt._ring, rt._coalesce = HostIdsReader(path), 6
    reports.clear()
    before = rt.chunks.copy()
    warm = run(b, True, coalesced=True)
    assert rt.ackco["ring_hit"] == len(warm) and rt.ackco["ring_miss"] == 0, rt.ackco
    assert rt.ackco["held"] == 2 and rt.ackco["max_owed"] == 2 and not rt._owed, rt.ackco
    assert [w is None for w in warm] == [True, True, False, False]
    assert rt.chunks["restored"] - before["restored"] == 2 and rt.chunks["computed"] - before["computed"] == 2
    assert reports[-1] == (0, 2 * CHUNK)
    for boundary, (want, got) in enumerate(zip(cold, warm), 1):
        if got is None:
            continue
        want_all, got_all = want[0], got[0]  # (settled boundaries: computed chunks, every window row compared)
        assert got_all.keys() == want_all.keys()
        for key in want_all:
            assert got_all[key] == want_all[key], ("ackco", boundary, key)
    if pages:
        hp = rt.host_prefix
        assert hp.pages["fallback"] == 0, hp.pages
        _same_pages(cold_pages, _slot_pages(rt, kv, len(b)), "ackco")
    print(f"ackco: {rt.ackco}; settled boundaries identical to cold; acks in push order", flush=True)
    writer.close()
