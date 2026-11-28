"""pf2P: mode `exact` (DECODER_SKIP=exact, PREFILL_END=cap, layers 0-39 loaded): P request of N tokens, actual_end = N - 1, cap = end // 64 * 64, last chunk at model.last_start(end);
export (UMD records) with window snapshots of ALL 40 layers; checks: byte counts, re-read all chips, snapshot of every layer vs the model's own ring (ttnn), history vs state.served. env P_IDS, P_N, P_MAXSEQ."""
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
from pf_two_node.export import Exporter, RecordReader
from pf_two_node.test_p_export2 import build

N = int(os.environ.get("P_N", "12000"))
MAXSEQ = int(os.environ.get("P_MAXSEQ", "51200"))
IDS = os.environ["P_IDS"]
S = spec()


@mesh_parametrize(timeout_s=6 * 3600)
def test_p_exact(mesh_device, tmp_path, monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tt.compressor import fp8_rows_decode
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    if os.environ.get(settings.env_name("ENGRAM_TABLE")) is None:
        monkeypatch.setenv(settings.env_name("ENGRAM_TABLE"), str(settings.table["ENGRAM_TABLE"].default))
    chunk = int(S.get("target.chunk"))
    monkeypatch.setitem(S.data["target"], "seq", MAXSEQ)
    sp = int(tuple(mesh_device.shape)[0])
    t0 = time.time()
    runtime, kv = build(mesh_device, 2, MAXSEQ, chunk)
    print(f"P2X build+compile {time.time()-t0:.1f} s skip_mode={runtime.model.skip_mode} decoder_layers_loaded={len(runtime.model.decoder) if runtime.model.decoder else 0}", flush=True)
    assert runtime.model.skip_mode == "exact"
    path = C.export_table(runtime, kv, mesh_device, str(tmp_path / "table.pb"), 40)
    dmap = C.device_map(mesh_device, str(tmp_path / "device_map.json"))
    reader = RecordReader(path, dmap)
    ids = np.asarray(json.load(open(IDS))["token_ids"][:N], dtype=np.int64)
    end = N - 1
    cap = end // 64 * 64
    ls = runtime.model.last_start(end)
    chunks = [(lo, min(lo + chunk, ls), False) for lo in range(0, ls, chunk)] + [(ls, end, True)]
    assert end - ls <= chunk
    print(f"P2X request N={N} actual_end={end} cap={cap} last_start={ls} chunks={chunks}", flush=True)
    lbc = {0: list(range(40)), 1: [2, 8, 14], 2: [2, 8, 14], 3: [20], 4: [20]}
    valid = list(range(40))
    ex = Exporter(reader, 0, 1, cap, lbc, valid, lambda fr: None, keep=True, pool=ThreadPoolExecutor(8))

    class Sink(LayerCompletionSink):
        def layers_completed(self, layer_start, layer_end, slot_id, pos_start, pos_end):
            for layer in range(layer_start, layer_end):
                ex.on_layer_ack(int(layer), int(pos_start), int(pos_end))

    runtime.set_layer_completion_sink(Sink())
    ttnn.synchronize_device(mesh_device)
    t = time.perf_counter()
    walls = []
    for lo, hi, last in chunks:
        inp = C.payload_tensor(mesh_device, R.server_payload(ids[lo : lo + chunk], lo, hi, chunk=chunk, sp=sp))
        t1 = time.perf_counter()
        runtime.prefill_chunk(inp, kv, slot_id=0, actual_start=lo, actual_end=hi, request_id=1, last=last, global_write_start=lo)
        ttnn.synchronize_device(mesh_device)
        walls.append((lo, hi, last, round(time.perf_counter() - t1, 3)))
        ttnn.deallocate(inp)
    print(f"P2X chunk walls INCLUDING synchronous UMD export in the ack callback: {walls}; export read time {ex.read_s:.2f} s", flush=True)
    exp_hist, exp_snap = F.expected_bytes(cap, lbc, valid)
    assert ex.hist_bytes == exp_hist and ex.snap_bytes == exp_snap == 40 * 4 * 32768, (ex.hist_bytes, exp_hist, ex.snap_bytes)
    print(f"P2X bytes: history {ex.hist_bytes} = {ex.hist_bytes/cap:.1f} B/token, snapshots {ex.snap_bytes} B for 40 layers", flush=True)
    bad = mism = nrec = 0
    for (cfg, layer), data in sorted(ex.data.items()):
        rb = F.CFG[cfg][3]
        poss = range(0, 128, 32) if cfg == 0 else range(0, cap, 32)
        for i, p in enumerate(poss):
            raw, n_m, _ = reader.record(cfg, 0, layer, p, all_chips=True)
            nrec += 1
            mism += n_m
            bad += raw != bytes(data[i * rb : (i + 1) * rb])
    print(f"P2X re-read all chips: {nrec} records, differ {bad}, replica mismatches {mism}", flush=True)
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
    snap_nonzero = 0
    for layer in valid:
        ring = st.window[layer].ring_host(cap).float()
        got = torch.frombuffer(bytearray(bytes(ex.data[(0, layer)])), dtype=torch.bfloat16).reshape(128, 512).float()
        eq = torch.equal(got, ring)
        if not eq:
            print(f"P2X snapshot layer {layer}: DIFFERS from the model ring, max abs {float((got-ring).abs().max())}", flush=True)
        ok &= eq
        snap_nonzero += int(got.abs().sum() > 0)
        n += 1
    print(f"P2X ttnn-path comparison: {n} tensors all equal = {ok}; snapshots with nonzero data: {snap_nonzero}/40", flush=True)
    assert ok and snap_nonzero == 40
    print("P2X EXACT DONE", flush=True)
