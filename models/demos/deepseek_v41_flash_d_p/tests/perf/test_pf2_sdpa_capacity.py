# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""PF.2 probe (OWNER 2026-12-03, PK.1 fix 6; not a gate): why a compressed layer's sparse_sdpa costs +100-230 us when
its gathered history buffer is a slot's capacity (524288 x 320 u8) instead of a private state's h + chunk rows
(32768 x 320 u8) at the same history (DS41-482).

One load (the held model; the serving runtime's slot 0 as test_pk1_single_vs_packed's single_slot), at PF2_POS:
    1. the chunk at h through the private state (single_priv) and through slot 0 (single_slot), the real previous
       chunk first; the model's own sparse_sdpa calls of layer PF2_LAYER are captured (every input cloned on the
       device, the index rows read back for their stats);
    2. each captured call alone, PF2_ITERS times back to back (real-time profiler, slowest chip), plus variants that
       separate the inputs: priv_big (the private table's rows at the head of a capacity-sized buffer, the same ids),
       slot_compact (the slot's ids remapped to the private layout over the slot table's compacted owner blocks).
Prints a per-case line `[pf2] <case> <ms>`; records pf2_* metrics.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "<the walls' env>
        scripts/run_safe_pytest.sh --run-all --no-precompile
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_pf2_sdpa_capacity.py"
"""

from __future__ import annotations

import importlib
import os

import pytest
import torch

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(_pc)
CHUNK = _pc.CHUNK

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("PF2_POS", "PF2_LAYER", "PF2_ITERS", "PF2_SIDES", "PF2_STRIDES")
BATCH_POS_VARS = ("PF2_POS",)
BATCH_LAYERS = "executed"
SENT = 0xFFFFFFFF


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else default


@pytest.mark.timeout(3600)
def test_pf2_sdpa_capacity(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W

    mesh = mesh_device
    full = list(S.layers())
    layers = batch.run_layers(S, full, last_chunk=False)
    pos = [int(x) for x in _env_list("PF2_POS", ["51200"])]
    cap_layer = int(os.environ.get("PF2_LAYER", "2"))
    iters = int(os.environ.get("PF2_ITERS", "20"))
    sides = _env_list("PF2_SIDES", ["default"])  # SDPA_HIST_READ values to run the chunks with (call-time)
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    cap = W._cap(deploy)
    want = max(cap, int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", "1")
    runtime, adapter, hf, params = SP._runtime(mesh, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    text = PositionGolden(S, max(pos) + 2048 + CHUNK, CHUNK).tokens()
    kv = adapter.allocate_kv_cache(mesh_device=mesh, hf_config=hf, params=params)
    cur = {"layer": None, "take": None}
    caps = {}
    orig_layer = model.layer

    def tagged_layer(i, *a, **k):
        cur["layer"] = i
        try:
            return orig_layer(i, *a, **k)
        finally:
            cur["layer"] = None

    monkeypatch.setattr(model, "layer", tagged_layer)
    ds41 = ttnn.bringup.ds41
    orig_sdpa = ds41.sparse_sdpa

    def clone(t):
        return ttnn.clone(t, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    every = {}  # take -> {layer: the output of chip 0 (host)}: the sides' outputs compared layer by layer

    def sdpa_hook(q, kvt, idx, v_dim, **kw):
        # (inside a gather-hide region, a sub-device manager loaded, clone / readback are refused: that call is
        # skipped, and the comparison names the layers it saw)
        if cur["take"] is not None and cur["layer"] == cap_layer and cur["take"] not in caps:
            try:
                kw2 = dict(kw)
                if kw2.get("kv_window") is not None:
                    kw2["kv_window"] = clone(kw2["kv_window"])
                caps[cur["take"]] = (clone(q), clone(kvt), clone(idx), v_dim, kw2)
            except RuntimeError as e:
                print(f"[pf2] capture skipped at layer {cur['layer']}: {str(e).splitlines()[0][:100]}", flush=True)
        o = orig_sdpa(q, kvt, idx, v_dim, **kw)
        if cur["take"] is not None and cur["layer"] is not None:
            try:
                every.setdefault(cur["take"], {})[cur["layer"]] = ttnn.to_torch(ttnn.get_device_tensors(o)[0])
            except RuntimeError:
                pass
        return o

    monkeypatch.setattr(ds41, "sparse_sdpa", sdpa_hook)
    comp = ttnn.ConcatMeshToTensor(mesh, dim=0)

    def host_idx(t):
        return ttnn.to_torch(t, mesh_composer=comp).to(torch.int64) & 0xFFFFFFFF  # [chips, 1, rows, 128 + K]

    try:
        for h in pos:
            priv = model.new_state(h + CHUNK)
            try:
                for si, side in enumerate(sides):
                    tag = side if sides.index(side) == si else f"{side}{si}"  # (a repeated side: its own captures)

                    def ctx(side=side):  # (a fresh context manager each entry: a generator one runs once)
                        return [_pc.switch("SDPA_HIST_READ", side)] if side != "default" else []

                    for path in ("priv", "slot"):
                        for prev in (True, False):
                            s = h - CHUNK if prev else h
                            toks = text[s : s + CHUNK].long()
                            cur["take"] = None if prev else f"{path}_{tag}"
                            with _pc_ctx(ctx()):
                                if path == "priv":
                                    model.state = priv
                                    model.begin_chunk(toks, s, last=False)
                                    hh = model.embed(toks)
                                    for i in layers:
                                        h2 = model.layer(i, hh, s, priv)
                                        model.free(hh)
                                        hh = h2
                                    model.free(hh)
                                else:
                                    inp = runtime.make_chunk_input(toks.tolist(), s)
                                    runtime._run(inp, kv, 0, s, s + CHUNK, acks=False)
                                    ttnn.deallocate(inp)
                            model.sync()
                    cur["take"] = None
                print(f"[pf2] captured {sorted(caps)} at layer {cap_layer} (sides {sides}) p{h}", flush=True)
                tags = [sd if sides.index(sd) == i else f"{sd}{i}" for i, sd in enumerate(sides)]
                for p_ in ("priv", "slot"):
                    for sd in tags[1:]:
                        a, b = every.get(f"{p_}_{sd}", {}), every.get(f"{p_}_{sides[0]}", {})
                        diff = [
                            L
                            for L in sorted(set(a) | set(b))
                            if L not in a or L not in b or not torch.equal(a[L], b[L])
                        ]
                        print(
                            f"[pf2] p{h} {p_}: sparse_sdpa outputs {sd} vs {sides[0]}: {len(a)} layers, "
                            f"bit-identical: {not diff} (differ: {diff})",
                            flush=True,
                        )
                        metrics.record(f"pf2_sides_identical_{p_}_p{h}", int(not diff))
                every.clear()
                for name, (q, kvt, idx, v_dim, kw) in caps.items():
                    hi = host_idx(idx)
                    win = hi[..., :128]
                    top = hi[..., 128:]
                    nvk = (top != SENT).sum(-1)
                    v = top[top != SENT]
                    print(
                        f"[pf2] {name}: table {tuple(kvt.shape)} idx {tuple(idx.shape)} window "
                        f"{tuple(kw['kv_window'].shape) if kw.get('kv_window') is not None else None} top-k valid "
                        f"min {int(nvk.min())} mean {float(nvk.float().mean()):.1f} max {int(nvk.max())}; ids "
                        f"[{int(v.min()) if v.numel() else -1}, {int(v.max()) if v.numel() else -1}], window ids "
                        f"[{int(win[win != SENT].min())}, {int(win[win != SENT].max())}]",
                        flush=True,
                    )

                def time_one(name, args):
                    q, kvt, idx, v_dim, kw = args
                    ttnn.deallocate(orig_sdpa(q, kvt, idx, v_dim, **kw))
                    ttnn.synchronize_device(mesh)
                    profiler.enable(mesh, rt=True)
                    try:
                        profiler.signpost(name)
                        for _ in range(iters):
                            ttnn.deallocate(orig_sdpa(q, kvt, idx, v_dim, **kw))
                        profiler.signpost("end")
                        profiler.finish_rt()
                        prof = profiler.result()
                    finally:
                        profiler.disable()
                    return prof["kernel_ns"].get(name, float("nan")) / iters / 1e6

                def ref_out(q, kvt, idx, v_dim, kw):
                    o = orig_sdpa(q, kvt, idx, v_dim, **kw)
                    t = ttnn.to_torch(ttnn.get_device_tensors(o)[0])
                    ttnn.deallocate(o)
                    return t

                # variants over the default side's captures
                base_p, base_s = caps.get(f"priv_{sides[0]}"), caps.get(f"slot_{sides[0]}")
                extra = {}
                if base_p is not None and base_s is not None:
                    qp, tp_, ip, vd, kwp = base_p
                    qs, ts, is_, _, kws = base_s
                    rows_p, rows_s = int(tp_.shape[-2]), int(ts.shape[-2])
                    pad = ttnn.zeros(
                        [1, 1, rows_s - rows_p, int(tp_.shape[-1])],
                        dtype=ttnn.uint8,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
                    big = ttnn.concat([tp_, pad], dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    ttnn.deallocate(pad)
                    extra["priv_big"] = (qp, big, ip, vd, kwp)
                    # slot ids -> the private layout (owner q's rows at q Rp instead of q Rs)
                    hs_ = host_idx(is_)
                    hp_ = host_idx(ip)
                    top = hs_[..., 128:]
                    valid = top != SENT
                    mapped = None
                    for owners in (32, 16, 8, 4, 2, 1):
                        rs, rp = rows_s // owners, rows_p // owners
                        if bool(((top % rs) < rp)[valid].all()):
                            m = top.clone()
                            m[valid] = (top[valid] // rs) * rp + top[valid] % rs
                            mapped = (owners, rs, rp, m)
                            break
                    if mapped is not None:
                        owners, rs, rp, m = mapped
                        same = bool(torch.equal(m, hp_[..., 128:])) and bool(
                            torch.equal(hs_[..., :128], hp_[..., :128])
                        )
                        print(f"[pf2] owners {owners} R slot {rs} R priv {rp}: remapped slot ids == priv ids: {same}")
                        new = torch.cat([hs_[..., :128], m], dim=-1).to(torch.int64)
                        new = torch.where(new == SENT, torch.full_like(new, -1), new).to(torch.int32)
                        idx_c = ttnn.from_torch(
                            new,
                            dtype=ttnn.uint32,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=mesh,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                        )
                        idx_c = ttnn.reshape(idx_c, list(is_.shape))
                        tab = ttnn.to_torch(ttnn.get_device_tensors(ts)[0]).view(owners, rs, -1)[:, :rp]
                        tab_c = ttnn.from_torch(
                            tab.reshape(1, 1, owners * rp, -1).contiguous(),
                            dtype=ttnn.uint8,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=mesh,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                        )
                        extra["slot_compact"] = (qs, tab_c, idx_c, vd, kws)
                        # the owner stride sweep: the same rows and ids, owner q's rows at q Rx (one case at a time)
                        for rx in [int(x) for x in _env_list("PF2_STRIDES", [])]:
                            if rx < rp:
                                continue
                            tb = torch.zeros(owners, rx, tab.shape[-1], dtype=tab.dtype)
                            tb[:, :rp] = tab
                            m2 = top.clone()
                            m2[valid] = (top[valid] // rs) * rx + top[valid] % rs
                            n2 = torch.cat([hs_[..., :128], m2], dim=-1)
                            n2 = torch.where(n2 == SENT, torch.full_like(n2, -1), n2).to(torch.int32)
                            ix2 = ttnn.reshape(
                                ttnn.from_torch(
                                    n2,
                                    dtype=ttnn.uint32,
                                    layout=ttnn.ROW_MAJOR_LAYOUT,
                                    device=mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                                ),
                                list(is_.shape),
                            )
                            tb2 = ttnn.from_torch(
                                tb.reshape(1, 1, owners * rx, -1).contiguous(),
                                dtype=ttnn.uint8,
                                layout=ttnn.ROW_MAJOR_LAYOUT,
                                device=mesh,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
                            )
                            o = orig_sdpa(qs, tb2, ix2, vd, **kws)
                            eq = torch.equal(
                                ttnn.to_torch(ttnn.get_device_tensors(o)[0]), ref_out(qs, ts, is_, vd, kws)
                            )
                            ttnn.deallocate(o)
                            ms = time_one(f"stride{rx}", (qs, tb2, ix2, vd, kws))
                            print(
                                f"[pf2] p{h} L{cap_layer} stride {rx:6d} (owners {owners}): {ms:.4f} ms a call, output == slot: {eq}",
                                flush=True,
                            )
                            metrics.record(f"pf2_sdpa_ms_stride{rx}_p{h}", round(ms, 4))
                            ttnn.deallocate(tb2)
                            ttnn.deallocate(ix2)
                runs = dict(caps)
                runs.update(extra)
                outs = {}
                for name, (q, kvt, idx, v_dim, kw) in runs.items():  # warm (a program a table size)
                    o = orig_sdpa(q, kvt, idx, v_dim, **kw)
                    outs[name] = ttnn.to_torch(ttnn.get_device_tensors(o)[0])
                    ttnn.deallocate(o)
                for a, b in (("priv_big", f"priv_{sides[0]}"), ("slot_compact", f"slot_{sides[0]}")):
                    if a in outs and b in outs:
                        print(f"[pf2] output {a} == {b}: {torch.equal(outs[a], outs[b])}", flush=True)
                for sd in sides[1:]:
                    for p in ("priv", "slot"):
                        a, b = f"{p}_{sd}", f"{p}_{sides[0]}"
                        if a in outs and b in outs:
                            print(f"[pf2] output {a} == {b}: {torch.equal(outs[a], outs[b])}", flush=True)
                ttnn.synchronize_device(mesh)
                profiler.enable(mesh, rt=True)
                try:
                    for name, (q, kvt, idx, v_dim, kw) in runs.items():
                        profiler.signpost(name)
                        for _ in range(iters):
                            ttnn.deallocate(orig_sdpa(q, kvt, idx, v_dim, **kw))
                    profiler.signpost("end")
                    profiler.finish_rt()
                    prof = profiler.result()
                finally:
                    profiler.disable()
                for name in runs:
                    ms = prof["kernel_ns"].get(name, float("nan")) / iters / 1e6
                    print(f"[pf2] p{h} L{cap_layer} {name:24s} {ms:.4f} ms a call", flush=True)
                    metrics.record(f"pf2_sdpa_ms_{name}_p{h}", round(ms, 4))
            finally:
                for name, (q, kvt, idx, v_dim, kw) in list(caps.items()):
                    for t in (q, kvt, idx, kw.get("kv_window")):
                        if t is not None and t.is_allocated():
                            ttnn.deallocate(t)
                for name in ("priv_big", "slot_compact"):
                    if name in locals().get("extra", {}):
                        _, t1, t2, _, _ = extra[name]
                        for t in (t1, t2) if name == "slot_compact" else (t1,):
                            if t.is_allocated():
                                ttnn.deallocate(t)
                caps.clear()
                priv.free()
    finally:
        for key in [k for k in runtime._states if k[0] == id(kv)]:
            try:
                runtime._states.pop(key).free()
            except Exception as e:  # noqa: BLE001
                print(f"state free: {e}")
        for tt in kv.contract.by_config.values():
            if tt.is_allocated():
                ttnn.deallocate(tt)
        if loaded != "decode":
            model.use_decoder_skip(loaded)


class _pc_ctx:
    """Enter a list of context managers."""

    def __init__(self, ctx):
        self.ctx = ctx

    def __enter__(self):
        import contextlib

        self.es = contextlib.ExitStack()
        for c in self.ctx:
            self.es.enter_context(c)
        return self

    def __exit__(self, *a):
        return self.es.__exit__(*a)
