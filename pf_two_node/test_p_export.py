"""S2 of pf2P: the branch prefill (DECODER_SKIP=decode, layers 0-20 loaded, chunk 5120, eager) as a standalone service step plus the P-side state export of one request
(pf_bringup/TWO_NODE_INTERFACE.md). Measurement + verification test; env: P_IDS (json with token_ids), P_N (prompt length, default 12000)."""
import json
import os
import time
import zlib

import numpy as np
import pytest
import torch

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize
from models.demos.common.prefill.runners.layer_completion_ring_writer import LayerCompletionSink
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R
from pf_two_node import frames as F
from pf_two_node.export import Exporter, RecordReader

N = int(os.environ.get("P_N", "12000"))
IDS = os.environ["P_IDS"]


def plan(n, chunk):
    stop = max(0, (n - 128) // 64 * 64)
    return stop, [(lo, min(lo + chunk, stop)) for lo in range(0, stop, chunk)]


@mesh_parametrize(timeout_s=6 * 3600)
def test_p_export(mesh_device, tmp_path):
    from models.demos.deepseek_v41_flash_d_p.tt.compressor import fp8_rows_decode

    layers = C.served_prefix()
    chunk = R.CHUNK
    t0 = time.time()
    _, runtime, kv = C.build(mesh_device, layers, 2)
    print(
        f"P2 build+compile {time.time()-t0:.1f} s layers={len(layers)} chunk={chunk} max_seq={R.MAX_SEQ} skip_mode={runtime.model.skip_mode}",
        flush=True,
    )
    if runtime.model.skip_mode != "decode":
        runtime.model.use_decoder_skip("decode")
    assert runtime.model.skip_mode == "decode"
    path = C.export_table(runtime, kv, mesh_device, str(tmp_path / "table.pb"), len(layers))
    dmap = C.device_map(mesh_device, str(tmp_path / "device_map.json"))
    reader = RecordReader(path, dmap)
    print("P2 table configs", {n: reader.cid[n] for n in reader.cid}, flush=True)
    ids = np.asarray(json.load(open(IDS))["token_ids"][:N], dtype=np.int64)
    cap, chunks = plan(N, chunk)
    print(f"P2 request N={N} cap={cap} chunks={chunks}", flush=True)
    layers_by_cfg = {0: layers, 1: [2, 8, 14], 2: [2, 8, 14], 3: [20], 4: [20]}
    window_valid = list(range(20))
    exp_hist, exp_snap = F.expected_bytes(cap, layers_by_cfg, window_valid)
    assert exp_hist == cap * 3040 and exp_snap == 20 * 4 * 32768, (exp_hist, exp_snap)

    state = {"exp": None, "log": []}

    class Sink(LayerCompletionSink):
        def layers_completed(self, layer_start, layer_end, slot_id, pos_start, pos_end):
            ttnn_t = time.perf_counter()
            for layer in range(layer_start, layer_end):
                if state["exp"] is not None:
                    state["exp"].on_layer_ack(int(layer), int(pos_start), int(pos_end))
            state["log"].append(time.perf_counter() - ttnn_t)

    runtime.set_layer_completion_sink(Sink())

    def request(slot, rid, with_export, keep=False):
        frames_out = []
        state["exp"] = (
            Exporter(reader, slot, rid, cap, layers_by_cfg, window_valid, frames_out.append, keep=keep)
            if with_export
            else None
        )
        state["log"].clear()
        ttnn.synchronize_device(mesh_device)
        t = time.perf_counter()
        for lo, hi in chunks:
            inp = C.payload_tensor(mesh_device, R.server_payload(ids[lo : lo + chunk], lo, hi))
            runtime.prefill_chunk(
                inp, kv, slot_id=slot, actual_start=lo, actual_end=hi, request_id=rid, global_write_start=lo
            )
            ttnn.deallocate(inp)
        ttnn.synchronize_device(mesh_device)
        return time.perf_counter() - t, frames_out, state["exp"]

    # warm-up / timing: no export (baseline), then export, then baseline again
    w0, _, _ = request(1, 1, False)
    w1, frames_a, ex = request(0, 2, True, keep=True)
    w2, _, _ = request(1, 3, False)
    print(
        f"P2 wall no-export {w0:.3f} s, with synchronous export {w1:.3f} s, no-export again {w2:.3f} s (N={N} cap={cap}, {len(chunks)} chunks)",
        flush=True,
    )
    print(
        f"P2 export time inside sink: total {sum(state['log']) if False else ex.read_s + ex.send_s:.3f} s (UMD read {ex.read_s:.3f} s, frame build+send {ex.send_s:.3f} s), UMD reads {reader.reads}",
        flush=True,
    )

    # (1) byte counts vs the interface formulas
    assert ex.hist_bytes == exp_hist, (ex.hist_bytes, exp_hist)
    assert ex.snap_bytes == exp_snap, (ex.snap_bytes, exp_snap)
    per_tok = {}
    for (cfg, layer), b in ex.data.items():
        if cfg != 0:
            per_tok[(cfg, layer)] = len(b) / cap
    print(
        f"P2 bytes: hist {ex.hist_bytes} = {ex.hist_bytes/cap:.1f} B/token (doc 3040), snapshot {ex.snap_bytes} B (doc {exp_snap}), total {ex.total_bytes} in {ex.total_frames} frames",
        flush=True,
    )
    print(f"P2 B/token per (cfg, layer): {per_tok}", flush=True)
    assert abs(ex.hist_bytes / cap - 3040) < 1e-9

    # (2) frames parse back: crc ok, digests equal, REC coordinates cover each (cfg, layer) exactly once
    rebuilt, cover, nacks = {}, {}, []
    for fr in frames_a:
        ft, flags, rid, plen, crc = F.unpack_header(fr[:32])
        pl = fr[32:]
        assert plen == len(pl)
        F.check_payload(flags, crc, pl)
        if ft == F.T_REC:
            r = F.unpack_rec(pl)
            k = (r["cfg"], r["layer"])
            assert r["pos_start"] // 32 == len(rebuilt.get(k, b"")) // r["rec_bytes"] or r["cfg"] == 0, (
                k,
                r["pos_start"],
            )
            rebuilt[k] = rebuilt.get(k, b"") + bytes(r["body"])
        elif ft == F.T_LAYER_ACK:
            nacks.append(F.unpack_layer_ack(pl))
    assert {k: v for k, v in rebuilt.items()} == {k: bytes(v) for k, v in ex.data.items()}
    print(
        f"P2 frame parse OK: {len(frames_a)} frames, {len(rebuilt)} (cfg,layer) streams, {len(nacks)} layer acks",
        flush=True,
    )

    # (3) exact check vs an independent re-read after completion, ALL chips of every record's device group (replica check too)
    t = time.perf_counter()
    bad = mism = nrec = 0
    for (cfg, layer), data in sorted(ex.data.items()):
        rb = F.CFG[cfg][3]
        poss = range(0, 128, 32) if cfg == 0 else range(0, cap, 32)
        for i, p in enumerate(poss):
            raw, n_mism, n_chips = reader.record(cfg, 0, layer, p, all_chips=True)
            nrec += 1
            mism += n_mism
            if raw != bytes(data[i * rb : (i + 1) * rb]):
                bad += 1
    print(
        f"P2 re-read (all chips): {nrec} records, exported != re-read: {bad}, replica mismatches: {mism}, {time.perf_counter()-t:.1f} s",
        flush=True,
    )
    assert bad == 0 and mism == 0

    # (4) ttnn path (model state.served / ring_host, natural order through the device tensors) vs the exported rows
    st = runtime.state(kv, 0)
    worst = {}
    for layer in (2, 8, 14, 20):
        srv = st.served(layer, cap)
        for cfg in (1, 2, 3, 4):
            if (cfg, layer) not in ex.data:
                continue
            name = F.CFG[cfg][0]
            want = srv[name]
            raw = bytes(ex.data[(cfg, layer)])
            if F.CFG[cfg][2] == 192:
                got = fp8_rows_decode(torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(-1, 192))
            else:
                got = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(-1, 512)
            want = want[: got.shape[0]]
            eq = got.shape == want.shape and torch.equal(got.float(), want.float())
            worst[(name, layer)] = (tuple(got.shape), eq, float((got.float() - want.float()).abs().max()))
    for layer in range(20):
        ring = st.window[layer].ring_host(cap).float()
        got = torch.frombuffer(bytearray(bytes(ex.data[(0, layer)])), dtype=torch.bfloat16).reshape(128, 512).float()
        worst[("0_window_kv_snapshot", layer)] = (
            tuple(got.shape),
            torch.equal(got, ring),
            float((got - ring).abs().max()),
        )
    allok = all(v[1] for v in worst.values())
    print(f"P2 ttnn-path comparison ({len(worst)} tensors): all exactly equal = {allok}", flush=True)
    for k, v in sorted(worst.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        print(f"P2   {k}: shape {v[0]} equal {v[1]} max_abs_diff {v[2]}", flush=True)
    assert allok
    print("P2 S2 EXPORT DONE", flush=True)
