"""pf2P S2b: fast export. Own build with P_MAXSEQ, read-strategy benchmark on a finished request (idle device), then a request with the export running in a
worker thread BEHIND the compute (the ack callback only enqueues), compared with the no-export baseline; bit-exactness re-checked. env: P_IDS, P_N, P_MAXSEQ, P_THREADS."""
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.common.prefill.runners.layer_completion_ring_writer import LayerCompletionSink
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
from pf_two_node import frames as F
from pf_two_node.export import Exporter, RecordReader, TtnnReader

N = int(os.environ.get("P_N", "50000"))
MAXSEQ = int(os.environ.get("P_MAXSEQ", "56320"))
THREADS = [int(x) for x in os.environ.get("P_THREADS", "1,4,8,16,32").split(",")]
IDS = os.environ["P_IDS"]
S = spec()


def build(mesh_device, nslot, max_seq, chunk):
    from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter

    sp, tp = tuple(mesh_device.shape)
    adapter = get_adapter(C.adapter_name())
    hf = adapter.load_hf_config()
    hf.max_seq_len = max_seq
    params = PrefillRunParams(mesh_shape=(sp, tp), num_layers=S.num_layers, first_layer_idx=0, is_first_rank=True, is_last_rank=True,
        max_seq_len=max_seq, chunk_size=chunk, num_users=nslot, capacity_factor=8, num_links=2, gate_mode_name=adapter.default_gate_mode,
        kv_only_last_layer=True, weight_cache_path=adapter.weight_cache_path((sp, tp)))
    runtime = adapter.build_runtime(mesh_device=mesh_device, hf_config=hf, params=params)
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    runtime.compile(kv)
    return runtime, kv


def build_kv(mesh_device, nslot, max_seq, chunk):
    """(pfrate 12-01, P_SLOTS_SMALL) a second engine-cache allocation for the same runtime: ``nslot`` slots of ``max_seq`` positions (the small slot class). Same adapter / params as build()
    except num_users and max_seq_len; the runtime's programs are shared (a slot's state binds its own slabs, adapter.state)."""
    from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter

    sp, tp = tuple(mesh_device.shape)
    adapter = get_adapter(C.adapter_name())
    hf = adapter.load_hf_config()
    hf.max_seq_len = max_seq
    params = PrefillRunParams(mesh_shape=(sp, tp), num_layers=S.num_layers, first_layer_idx=0, is_first_rank=True, is_last_rank=True,
        max_seq_len=max_seq, chunk_size=chunk, num_users=nslot, capacity_factor=8, num_links=2, gate_mode_name=adapter.default_gate_mode,
        kv_only_last_layer=True, weight_cache_path=adapter.weight_cache_path((sp, tp)))
    return adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)


@mesh_parametrize(timeout_s=6 * 3600)
def test_p_export2(mesh_device, tmp_path, monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tt.compressor import fp8_rows_decode
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    if os.environ.get(settings.env_name("ENGRAM_TABLE")) is None:
        monkeypatch.setenv(settings.env_name("ENGRAM_TABLE"), str(settings.table["ENGRAM_TABLE"].default))
    chunk = int(S.get("target.chunk"))
    monkeypatch.setitem(S.data["target"], "seq", MAXSEQ)
    sp = int(tuple(mesh_device.shape)[0])
    t0 = time.time()
    runtime, kv = build(mesh_device, 2, MAXSEQ, chunk)
    layers = list(range(40))
    print(f"P2 build+compile {time.time()-t0:.1f} s chunk={chunk} max_seq={MAXSEQ} skip_mode={runtime.model.skip_mode}", flush=True)
    assert runtime.model.skip_mode == "decode"
    path = C.export_table(runtime, kv, mesh_device, str(tmp_path / "table.pb"), 40)
    dmap = C.device_map(mesh_device, str(tmp_path / "device_map.json"))
    reader = RecordReader(path, dmap)
    ids = np.asarray(json.load(open(IDS))["token_ids"][:N], dtype=np.int64)
    cap = max(0, (N - 128) // 64 * 64)
    chunks = [(lo, min(lo + chunk, cap)) for lo in range(0, cap, chunk)]
    assert chunks[-1][0] + chunk <= MAXSEQ, (chunks, MAXSEQ)
    print(f"P2 request N={N} cap={cap} chunks={len(chunks)}", flush=True)
    lbc = {0: layers, 1: [2, 8, 14], 2: [2, 8, 14], 3: [20], 4: [20]}
    valid = list(range(20))
    state = {"ex": None, "tr": None}

    class Sink(LayerCompletionSink):
        def layers_completed(self, layer_start, layer_end, slot_id, pos_start, pos_end):
            if state["ex"] is not None:
                for layer in range(layer_start, layer_end):
                    pre = None
                    if state["tr"] is not None:  # main thread: the ttnn DMA reads of this layer's new records (device idle between layers)
                        pre = state["tr"].read_layer(int(layer), int(pos_start), min(int(pos_end), cap), lbc, chunk)
                    state["ex"].enqueue_ack(int(layer), int(pos_start), int(pos_end), pre)

    runtime.set_layer_completion_sink(Sink())

    def request(slot, rid, ex=None):
        state["ex"] = ex
        if ex:
            ex.start_async()
        ttnn.synchronize_device(mesh_device)
        t = time.perf_counter()
        for lo, hi in chunks:
            inp = C.payload_tensor(mesh_device, R.server_payload(ids[lo : lo + chunk], lo, hi, chunk=chunk, sp=sp))
            runtime.prefill_chunk(inp, kv, slot_id=slot, actual_start=lo, actual_end=hi, request_id=rid, global_write_start=lo)
            ttnn.deallocate(inp)
        ttnn.synchronize_device(mesh_device)
        t_comp = time.perf_counter() - t
        t_end = time.perf_counter()
        if ex:
            ex.finish()
        tail = (ex.t_done - t_end) if ex else 0.0
        state["ex"] = None
        return t_comp, tail

    base = [request(1, 10 + i)[0] for i in range(3)]
    print(f"P2 compute baseline (no export) {[round(b,3) for b in base]} s for {cap} tokens ({len(chunks)} chunks) = {cap/min(base):.0f} tok/s", flush=True)

    # (A) read-strategy benchmark, finished request in slot 1, idle device: all history + snapshot records
    items = []
    for cfg, ls in ((1, [2, 8, 14]), (2, [2, 8, 14]), (3, [20]), (4, [20])):
        for l in ls:
            items += [(cfg, l, p) for p in range(0, cap, 32)]
    items += [(0, l, p) for l in valid for p in range(0, 128, 32)]
    nbytes = sum(F.CFG[c][3] for c, _, _ in items)
    t = time.perf_counter()
    ref = [reader.record(c, 1, l, p) for c, l, p in items[: len(items) // 4]]
    dt = time.perf_counter() - t
    print(f"P2 bench seq-per-record (first quarter, {len(ref)} records): {dt:.3f} s = {sum(len(r) for r in ref)/dt/1e6:.1f} MB/s", flush=True)
    for nt in [0] + THREADS:
        pool = ThreadPoolExecutor(nt) if nt else None
        t = time.perf_counter()
        out = reader.read_records(items, 1, pool)
        dt = time.perf_counter() - t
        assert out[: len(ref)] == ref
        print(f"P2 bench merged reads threads={nt}: {len(items)} records ({nbytes/1e6:.1f} MB) in {reader.last_tasks} UMD reads, {dt:.3f} s = {nbytes/dt/1e6:.1f} MB/s", flush=True)
        if pool:
            pool.shutdown()

    # (B) export behind the compute
    pool = ThreadPoolExecutor(int(os.environ.get("P_USE_THREADS", "8")))
    sent = []
    ex = Exporter(reader, 0, 2, cap, lbc, valid, sent.append, keep=True, pool=pool)
    reader.read_s = 0.0
    tc, tail = request(0, 2, ex)
    print(f"P2 request WITH async export: compute wall {tc:.3f} s (baseline min {min(base):.3f} s, {100*(tc/min(base)-1):+.1f} %), export finished {tail:.3f} s after compute end; export busy: UMD read {ex.read_s:.3f} s, frame build {ex.send_s:.3f} s; {ex.total_bytes/1e6:.1f} MB in {ex.total_frames} frames", flush=True)
    assert ex.hist_bytes == cap * 3040 and ex.snap_bytes == 20 * 4 * 32768
    # (B2) ttnn DMA reads of the history records inside the ack callback (main thread), frame build + send in the worker; snapshot via UMD
    for tag, nt in (("ttnn-read run1", 8), ("ttnn-read run2", 8)):
        ex2 = Exporter(reader, 0, 3, cap, lbc, valid, sent.append, keep=True, pool=ThreadPoolExecutor(nt))
        tr = TtnnReader(kv, 0)
        state["tr"] = tr
        reader.read_s = 0.0
        tc2, tail2 = request(0, 3, ex2)
        state["tr"] = None
        print(f"P2 request WITH {tag}: compute wall {tc2:.3f} s (baseline min {min(base):.3f} s, {100*(tc2/min(base)-1):+.1f} %), export finished {tail2:.3f} s after compute end; ttnn read time in callbacks {tr.t_read:.3f} s for {tr.nbytes/1e6:.1f} MB ({tr.nbytes/tr.t_read/1e6:.0f} MB/s), UMD snapshot read {ex2.read_s:.3f} s; total {ex2.total_bytes/1e6:.1f} MB", flush=True)
        assert ex2.digest == ex.digest and {k: bytes(v) for k, v in ex2.data.items()} == {k: bytes(v) for k, v in ex.data.items()}, "ttnn-read export differs from the UMD-read export"
        print("P2 ttnn-read export bytes identical to the UMD-read export (all (cfg,layer) streams)", flush=True)
    # (C) exactness after the change: exported vs re-read all chips
    bad = mism = nrec = 0
    for (cfg, layer), data in sorted(ex.data.items()):
        rb = F.CFG[cfg][3]
        poss = range(0, 128, 32) if cfg == 0 else range(0, cap, 32)
        for i, p in enumerate(poss):
            raw, n_m, _ = reader.record(cfg, 0, layer, p, all_chips=True)
            nrec += 1
            mism += n_m
            bad += raw != bytes(data[i * rb : (i + 1) * rb])
    print(f"P2 re-read all chips: {nrec} records, exported != re-read: {bad}, replica mismatches {mism}", flush=True)
    assert bad == 0 and mism == 0
    st = runtime.state(kv, 0)
    ok = True
    n = 0
    for layer in (2, 8, 14, 20):
        srv = st.served(layer, cap)
        for cfg in (1, 2, 3, 4):
            if (cfg, layer) in ex.data:
                raw = bytes(ex.data[(cfg, layer)])
                if F.CFG[cfg][2] == 192:
                    got = fp8_rows_decode(torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(-1, 192))
                else:
                    got = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(-1, 512)
                ok &= torch.equal(got.float(), srv[F.CFG[cfg][0]][: got.shape[0]].float())
                n += 1
    for layer in valid:
        ring = st.window[layer].ring_host(cap).float()
        got = torch.frombuffer(bytearray(bytes(ex.data[(0, layer)])), dtype=torch.bfloat16).reshape(128, 512).float()
        ok &= torch.equal(got, ring)
        n += 1
    print(f"P2 ttnn-path comparison: {n} tensors all equal = {ok}", flush=True)
    assert ok
    print("P2 S2B DONE", flush=True)
