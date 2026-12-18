#!/usr/bin/env python3
"""128-token prefill_forward time through the adapter (fused backend, decode trace captured, as served), offline:
quiet, with a GIL-busy Python thread (like a busy scheduler/IO thread in the vLLM engine core), and with a thread
that polls with short sleeps. Splits the served TTFT gap into the prefill itself and the served-process effects.
Run through tools/devjob.sh."""
import os
import random
import sys
import threading
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tt"))
os.environ["QWEN4_DECODE_BACKEND"] = "fused"
os.environ.setdefault("QWEN4_WARMUP_MAX_CTX", "4096")

import generator_vllm as G  # noqa: E402
from tt.fused.common import open_q4_mesh  # noqa: E402

import ttnn  # noqa: E402

W = 64


class Cfg:
    vocab_size = G.VOCAB
    num_hidden_layers = G.N_LAYERS


def main():
    mesh = open_q4_mesh(268435456)
    rng = random.Random(1)
    try:
        ad = G.Qwen4ForCausalLM.initialize_vllm_model(Cfg(), mesh, G.SLOTS, max_seq_len=4096)
        ad.allocate_kv_cache((1024, 1, 64, 256), None, 40)
        ad.warmup_model_prefill(enable_trace=False)
        ad.warmup_model_decode(enable_trace=True)
        pt = torch.arange(1, 1 + W, dtype=torch.int32).reshape(1, W)

        def one():
            toks = torch.tensor([[rng.randrange(1000, 150000) for _ in range(128)]])
            t0 = time.perf_counter()
            ad.prefill_forward(toks, np.array([0]), np.array([128]), pt, None, empty_slots=[0])
            return 1e3 * (time.perf_counter() - t0)

        stop = threading.Event()

        def busy():
            x = 0
            while not stop.is_set():
                x += 1

        def poll():
            while not stop.is_set():
                time.sleep(0.0005)

        for name, fn, si in (
            ("quiet", None, 0.005),
            ("busy-thread si=1e-4", busy, 1e-4),
            ("busy-thread si=2e-5", busy, 2e-5),
            ("quiet si=2e-5", None, 2e-5),
        ):
            sys.setswitchinterval(si)
            stop.clear()
            th = threading.Thread(target=fn, daemon=True) if fn else None
            if th:
                th.start()
            ms = [one() for _ in range(3)]
            stop.set()
            if th:
                th.join()
            print(f"[ttft] {name}: prefill_forward 128 ms {[round(m, 1) for m in ms]} split {ad.tt}", flush=True)
            ad.tt.update(prefill=0.0, snapshot=0.0, after=0.0)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
