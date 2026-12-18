#!/usr/bin/env python3
"""Offline check of the fused decode backend through the adapter calls the plugin makes (no server), 1 user.

prefill 128 tokens (slot 0) -> 128 greedy decode steps the way async decode drives them (first step reloads inputs and
resets sampling; then steady steps with resident token/position, the output of step N read after step N+1 was
submitted) -> greedy tokens vs a teacher-forced prefill of prompt + generated tokens (first divergence), one
host-sampled step (logits) vs the device greedy choice, adapter host timing per step.
Run through tools/devjob.sh:  python -u tests/test_vllm_fused.py
"""
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(MODEL, "tt"))
os.environ["QWEN4_DECODE_BACKEND"] = "fused"
os.environ.setdefault("QWEN4_WARMUP_LENS", "128")
os.environ.setdefault("TT_METAL_TRACE_ALLOC_TRACKING", "1")
os.environ.setdefault("QWEN4_WARMUP_MAX_CTX", "4096")  # as served: refuse a replay after a late allocation

import generator_vllm as G  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402

import ttnn  # noqa: E402

N_IN, N_OUT = 128, int(os.environ.get("N_OUT", "128"))


class Cfg:
    vocab_size = G.VOCAB
    num_hidden_layers = G.N_LAYERS


def greedy_sp(B):
    return SimpleNamespace(temperature=[0.0] * B, top_k=[1] * B, top_p=[1.0] * B, seed=[None] * B)


def main():
    base = torch.load("/home/vkovacevic/bringup-qwen4-p300/cache/qwen4_goldens/long2304.pt")["tokens"].tolist()
    prompt = base[:N_IN]
    mesh = open_q4_mesh(268435456)
    ok = True
    try:
        t0 = time.time()
        ad = G.Qwen4ForCausalLM.initialize_vllm_model(Cfg(), mesh, 1, max_seq_len=8192)
        ad.allocate_kv_cache((1024, 1, 64, 256), None, 40)
        ad.warmup_model_prefill(enable_trace=False)
        ad.warmup_model_decode(enable_trace=False)
        late = os.environ.get("CAPTURE_AFTER_PREFILL", "0") == "1"  # probe: no buffer allocated after capture
        if not late:
            ad.warmup_model_decode(enable_trace=True)
        from weights import dram_used_per_chip

        used, tot = dram_used_per_chip(mesh)
        print(f"[setup] {time.time() - t0:.1f} s; DRAM/chip {used / 2**30:.2f} / {tot / 2**30:.2f} GiB", flush=True)
        W = 128
        pt = torch.arange(1, 1 + W, dtype=torch.int32).reshape(1, W)
        tk = torch.tensor([prompt])
        t = time.perf_counter()
        lg = ad.prefill_forward(tk, np.array([0]), np.array([N_IN]), pt, None, empty_slots=[0])
        ttft = time.perf_counter() - t
        nxt = int(lg[0, 0].argmax())
        gen = [nxt]
        if late:
            ad.warmup_model_decode(enable_trace=True)  # mutates slot 0 state (probe for hangs only)
        print(f"[stage] prefill done ({1e3 * ttft:.1f} ms), first token {nxt}", flush=True)
        # decode: step 0 reloads, then steady steps; read N after submitting N+1 (async pattern)
        steps, outs = [], []
        tstart = time.perf_counter()
        for i in range(N_OUT - 1):
            pos = N_IN + i
            first = i == 0
            ts = time.perf_counter()
            o = ad.decode_forward(
                torch.tensor([[gen[-1] if first else 0]]),
                torch.tensor([pos]),
                pt,
                None,
                read_from_device=False,
                sampling_params=greedy_sp(1),
                reload_inputs=first,
                reload_page_table=False,
                reload_sampling_params=first,
                reset_sampling_state=first,
            )
            outs.append(o)
            if i < int(os.environ.get("STAGE_STEPS", "3")):
                ttnn.synchronize_device(mesh)
                print(f"[stage] decode step {i} done", flush=True)
            if len(outs) >= 2:
                prev = outs.pop(0)
                gen.append(int(ad.process_decode_output_host(prev, is_tokens=True)[0, 0]))
            steps.append(time.perf_counter() - ts)
        gen.append(int(ad.process_decode_output_host(outs.pop(0), is_tokens=True)[0, 0]))
        wall = time.perf_counter() - tstart
        steady = steps[2:]
        print(
            f"[time] TTFT (prefill {N_IN}, warm) {1e3 * ttft:.1f} ms; decode {N_OUT - 1} steps wall {wall:.3f} s = "
            f"{1e3 * wall / (N_OUT - 1):.2f} ms/step; steady decode_forward median {1e3 * np.median(steady):.2f} ms",
            flush=True,
        )
        print(f"[info] {ad.backend.stats()}", flush=True)
        # host-sampled step: logits trace, argmax == the device greedy token of the same step
        pos = N_IN + len(gen) - 1
        lgd = ad.decode_forward(
            torch.tensor([[gen[-1]]]),
            torch.tensor([pos]),
            pt,
            None,
            read_from_device=True,
            sampling_params=None,
            reload_inputs=True,
            reload_page_table=False,
            reload_sampling_params=False,
            reset_sampling_state=False,
        )
        finite = bool(torch.isfinite(lgd).all())
        h_id = int(lgd[0, 0].argmax())
        print(f"[stats] prefill unaligned {ad.P.stats['unaligned']} adapter {ad.stats}", flush=True)
        # teacher-forced decode (host-sampled logits variant) on slot 0, fed prompt + gen: logits per position, compared
        # with the prefill logits below (KL, top-1). Re-prefill slot 0 from 0 first.
        NTF = int(os.environ.get("N_TF", "64"))
        seq = prompt + gen
        ad.prefill_forward(torch.tensor([prompt]), np.array([0]), np.array([N_IN]), pt, None, empty_slots=[0])
        tf = []
        for i in range(NTF):
            lg_i = ad.decode_forward(
                torch.tensor([[seq[N_IN + i]]]),
                torch.tensor([N_IN + i]),
                pt,
                None,
                read_from_device=True,
                sampling_params=None,
                reload_inputs=True,
                reload_page_table=False,
                reload_sampling_params=False,
                reset_sampling_state=False,
            )
            tf.append(lg_i[0, 0].float().clone())
        tf = torch.stack(tf)  # tf[i] predicts seq[N_IN + i + 1]
        # teacher-forced check in another slot / blocks
        pt2 = torch.arange(300, 300 + W, dtype=torch.int32).reshape(1, W)
        ad.set_page_table(5, pt2[0])
        ref = ad.P.prefill(seq[:-1], 5, 0, all_logits=True)[N_IN - 1 :]
        rf = ref[1 : 1 + NTF].float()
        lp, lq = torch.log_softmax(rf, -1), torch.log_softmax(tf, -1)
        kl = (lp.exp() * (lp - lq)).sum(-1)
        top1 = (rf.argmax(-1) == tf.argmax(-1)).float().mean()
        print(
            f"[check] teacher-forced decode vs prefill logits, {NTF} positions from {N_IN + 1}: KL mean "
            f"{float(kl.mean()):.4f} p95 {float(kl.quantile(0.95)):.4f} max {float(kl.max()):.4f}, top-1 agree "
            f"{float(top1):.3f}",
            flush=True,
        )
        ok &= float(kl.mean()) <= 0.1
        ref_ids = ref.argmax(-1).tolist()
        div = next((i for i in range(len(gen)) if ref_ids[i] != gen[i]), None)
        top2 = torch.topk(ref.float(), 2, dim=-1).values
        margin_at_div = None if div is None else float(top2[div, 0] - top2[div, 1])
        if div is not None:
            pr = torch.softmax(ref[div].float(), -1)
            print(
                f"[check] at divergence: ref p(top1)={float(pr.max()):.3f}, ref p(device token {gen[div]})="
                f"{float(pr[gen[div]]):.3f}, device token rank {int((pr > pr[gen[div]]).sum())}",
                flush=True,
            )
        print(
            f"[check] greedy device decode vs teacher-forced prefill: agree {div if div is not None else len(gen)}"
            f"/{len(gen)} tokens; first divergence {div} (ref top1-top2 logit margin there {margin_at_div})",
            flush=True,
        )
        ok &= div is None or div >= 16
        # compare with the teacher-forced prefill of prompt + gen at that position (fresh slot 6, own blocks)
        ad.set_page_table(6, torch.arange(500, 500 + W, dtype=torch.int32))
        r_id = int(ad.P.prefill(seq, 6, 0).argmax())
        print(
            f"[check] host-sampled step: logits shape {tuple(lgd.shape)} finite {finite} argmax {h_id}; "
            f"teacher-forced prefill argmax {r_id}",
            flush=True,
        )
        ok &= finite and lgd.shape == (1, 1, G.VOCAB)
        print("text ids", gen[:32], flush=True)
        ad.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)
    print("PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
