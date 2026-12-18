#!/usr/bin/env python3
"""Offline check of tt/generator_vllm.py (no vLLM server): the plugin's call shapes on a real mesh.

  1. batched prefill: two rows of different lengths in one call (slots 3 and 5)
  2. chunked continuation (unaligned chunk end) == one-shot prefill of the same prompt (last-token logits)
  3. prefix-cache hit: snapshot at the block boundary, restored into another slot, == one-shot logits
  4. scaffold decode of 3 greedy steps == one-shot prefill of prompt + generated tokens (teacher forced)
  5. slot_remap: state follows its request (decode on the moved rows gives the same next tokens)
Run through tools/devjob.sh:  python -u tests/test_vllm_adapter.py
"""
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "tt"))
os.environ.setdefault("QWEN4_DECODE_BACKEND", "scaffold")
os.environ.setdefault("QWEN4_WARMUP_LENS", "100")
os.environ.setdefault("QWEN4_SNAPSHOT_SPLIT", "1")  # the test exercises snapshots at row-internal block boundaries

import generator_vllm as G  # noqa: E402

import ttnn  # noqa: E402

GOLD = "/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/long2304.pt"


class Cfg:
    vocab_size = G.VOCAB
    num_hidden_layers = G.N_LAYERS


def kl(a, b):
    pa, pb = torch.log_softmax(a.double(), -1), torch.log_softmax(b.double(), -1)
    return float((pa.exp() * (pa - pb)).sum())


def main():
    base = torch.load(GOLD)["tokens"].tolist()
    from tt.fused.common import open_q4_mesh

    mesh = open_q4_mesh(50000000)  # same device params as the served launch
    ok = True

    def check(name, a, b, kl_max=0.02):
        nonlocal ok
        k = kl(a, b)
        same = int(a.argmax()) == int(b.argmax())
        good = same and k <= kl_max
        ok &= good
        print(
            f"[check] {name}: top1 {int(a.argmax())} vs {int(b.argmax())} KL {k:.5f} {'OK' if good else 'FAIL'}",
            flush=True,
        )

    try:
        t0 = time.time()
        ad = G.Qwen4ForCausalLM.initialize_vllm_model(Cfg(), mesh, 32, max_seq_len=8192)
        nb = 2048 + 128
        ad.allocate_kv_cache((nb, 1, 64, 256), None, 40)
        ad.warmup_model_prefill(enable_trace=False)
        ad.warmup_model_decode(enable_trace=False)
        print(f"[setup] {time.time() - t0:.1f} s", flush=True)
        W = 128  # page-table width (blocks)

        def pt_rows(*firsts):
            pt = torch.zeros(len(firsts), W, dtype=torch.int32)
            for r, f in enumerate(firsts):
                pt[r] = torch.arange(f, f + W)
            return pt

        def toks_tensor(rows, width):
            t = torch.zeros(len(rows), width, dtype=torch.int64)
            for r, x in enumerate(rows):
                t[r, : len(x)] = torch.tensor(x)
            return t

        A = base[:300]
        Bp = base[500:577]
        # one-shot references (slot 9 / 10, own blocks)
        refA = ad.prefill_forward(
            toks_tensor([A], 300), np.array([0]), np.array([300]), pt_rows(1), None, empty_slots=[9]
        )[0, 0]
        refB = ad.prefill_forward(
            toks_tensor([Bp], 77), np.array([0]), np.array([77]), pt_rows(130), None, empty_slots=[10]
        )[0, 0]
        # 1+2: batched rows of different lengths; A in two chunks (0..200, 200..300), B whole
        t = time.perf_counter()
        o = ad.prefill_forward(
            toks_tensor([A, Bp], 300),
            np.array([0, 0]),
            np.array([200, 77]),
            pt_rows(260, 390),
            None,
            empty_slots=[3, 5],
            prefill_sampling_mask=[False, True],
        )
        print(f"[time] batched prefill 200+77 tokens {time.perf_counter() - t:.3f} s", flush=True)
        check("batched row B (len 77) == one-shot", o[1, 0], refB)
        assert float(o[0, 0].abs().sum()) == 0.0, "masked row must return a placeholder"
        o = ad.prefill_forward(
            toks_tensor([A], 300), np.array([200]), np.array([300]), pt_rows(260), None, empty_slots=[3]
        )
        check("chunked A (200 | 100) == one-shot", o[0, 0], refA)
        print(f"[info] stats {ad.stats} store {G._STORE.stats}", flush=True)
        # 3: prefix hit at 256 (snapshot written by the first chunk of A? 200 < 256; the second chunk 200..300 split at
        # 256). A request with prompt A[:256] + other tokens hits 256 tokens; it lands in slot 7 with A's first 4
        # blocks shared (same block ids) and new blocks after.
        A2 = A[:256] + base[1000:1050]
        m = G._prefix_hit_clip(A2, 256)
        print(f"[info] clip(A2, 256) = {m}", flush=True)
        ok &= m == 256
        ref2 = ad.prefill_forward(
            toks_tensor([A2], 306), np.array([0]), np.array([306]), pt_rows(700), None, empty_slots=[11]
        )[0, 0]
        # control: the same prompt as a 2-chunk continuation (0..256 | 256..306) in a fresh slot
        ad.prefill_forward(
            toks_tensor([A2], 306),
            np.array([0]),
            np.array([256]),
            pt_rows(1700),
            None,
            empty_slots=[15],
            prefill_sampling_mask=[False],
        )
        o = ad.prefill_forward(
            toks_tensor([A2], 306), np.array([256]), np.array([306]), pt_rows(1700), None, empty_slots=[15]
        )
        check("control: 2-chunk continuation == one-shot", o[0, 0], ref2)
        # 3a: hit served from the blocks the snapshot's own run wrote (refA, slot 9, blocks 1..4): restore
        pt = pt_rows(1)
        pt[0, 4:] = torch.arange(900, 900 + W - 4)
        o = ad.prefill_forward(toks_tensor([A2], 306), np.array([256]), np.array([306]), pt, None, empty_slots=[7])
        check("prefix hit, snapshot's own blocks (restore) == one-shot", o[0, 0], ref2)
        ok &= ad.stats["restores"] == 1
        # 3b: same prefix, K/V blocks written by another run (A chunked in slot 3, blocks 260..): that run's own
        # snapshot (same tokens, its blocks) must be the one restored
        pt = pt_rows(260)
        pt[0, 4:] = torch.arange(1040, 1040 + W - 4)
        o = ad.prefill_forward(toks_tensor([A2], 306), np.array([256]), np.array([306]), pt, None, empty_slots=[8])
        check("prefix hit, chunked run's blocks (its snapshot) vs one-shot", o[0, 0], ref2, kl_max=0.1)
        ok &= ad.stats["restores"] == 2
        # 3c: blocks no snapshot was computed against (not a real vLLM hit; exercises the fallback), strict block
        # pairing (QWEN4_SNAP_XBLOCK=0): recompute from 0
        ad.snap_xblock = False
        pt = pt_rows(1900)
        o = ad.prefill_forward(toks_tensor([A2], 306), np.array([256]), np.array([306]), pt, None, empty_slots=[6])
        check("prefix hit, unknown blocks (recompute) == one-shot", o[0, 0], ref2)
        ok &= ad.stats["block_mismatch"] == 1 and ad.stats["recompute"] == 1
        ad.snap_xblock = True
        # 3d: a mixed page table, as vLLM builds after two runs cached the same prefix (blocks 0-1 from refA's run at
        # 1.., blocks 2-3 from the chunked run at 260..): no exact match; the newest snapshot of the tokens is restored
        pt = pt_rows(1)
        pt[0, 2:4] = torch.tensor([262, 263])
        pt[0, 4:] = torch.arange(1200, 1200 + W - 4)
        o = ad.prefill_forward(toks_tensor([A2], 306), np.array([256]), np.array([306]), pt, None, empty_slots=[4])
        check("prefix hit, mixed blocks (restore_xblock) vs one-shot", o[0, 0], ref2, kl_max=0.1)
        ok &= ad.stats["restores_xblock"] == 1 and ad.stats["recompute"] == 1
        # 4: scaffold decode, greedy, on slot 5 (B: 77 tokens, blocks from 390) vs teacher-forced one-shot
        seq = list(Bp)
        nxt = int(refB.argmax())
        dec_t = []
        for step in range(3):
            tk = torch.zeros(32, 1, dtype=torch.int64)
            sp = torch.full((32,), -1, dtype=torch.int64)
            ptd = torch.zeros(32, W, dtype=torch.int32)
            # rows == slots: put the request at row 5 through the identity remap
            tk[5, 0], sp[5], ptd[5] = nxt, len(seq), torch.arange(390, 390 + W)
            t = time.perf_counter()
            lg = ad.decode_forward(tk, sp, ptd, None, read_from_device=True)
            dec_t.append(time.perf_counter() - t)
            seq.append(nxt)
            ref = ad.prefill_forward(
                toks_tensor([seq], len(seq)), np.array([0]), np.array([len(seq)]), pt_rows(1100), None, empty_slots=[12]
            )[0, 0]
            check(f"decode step {step} (pos {len(seq) - 1}) == one-shot", lg[5, 0], ref)
            nxt = int(lg[5, 0].argmax())
        print(f"[time] scaffold decode 1 user: {[round(x * 1e3) for x in dec_t]} ms/step", flush=True)
        # 5: remap: move slot 5 -> row 0 and slot 3 (A) -> row 1; decode both, compare with the unmoved expectation
        perm = [5, 3] + [s for s in range(32) if s not in (5, 3)]
        tk = torch.zeros(32, 1, dtype=torch.int64)
        sp = torch.full((32,), -1, dtype=torch.int64)
        ptd = torch.zeros(32, W, dtype=torch.int32)
        tk[0, 0], sp[0], ptd[0] = nxt, len(seq), torch.arange(390, 390 + W)
        nA = int(refA.argmax())
        tk[1, 0], sp[1], ptd[1] = nA, 300, torch.arange(260, 260 + W)
        t = time.perf_counter()
        lg = ad.decode_forward(tk, sp, ptd, None, slot_remap=torch.tensor(perm, dtype=torch.int32))
        print(f"[time] remap + 2-row scaffold decode {time.perf_counter() - t:.3f} s", flush=True)
        refs = ad.prefill_forward(
            toks_tensor([seq + [nxt], A + [nA]], 301),
            np.array([0, 0]),
            np.array([len(seq) + 1, 301]),
            pt_rows(1300, 1500),
            None,
            empty_slots=[13, 14],
        )
        check("remapped row 0 (was slot 5)", lg[0, 0], refs[0, 0])
        check("remapped row 1 (was slot 3)", lg[1, 0], refs[1, 0])
        ad.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)
    print("PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
