"""Decode vs prefill against fp32 at positions 8K-33K (long32k golden): which path writes the less accurate KV.

Path D (slot 0): prefill [0, S0) in 4096-token chunks, then teacher-forced decode S0..33022, host logits at the
golden's sample positions and over its tail (32767..33022), device sampler elsewhere.
Path F (slot 1): chunked prefill whose chunks end at each sample position (so each is a chunk's last row), then the
tail by teacher-forced decode as in D.
Prints KL(fp32||TT) and top-1 per position bucket for both paths.
env: DP_S0 (8192)
"""
import math
import os

os.environ.setdefault("TT_METAL_TRACE_ALLOC_TRACKING", "1")
import time
from types import SimpleNamespace

import torch
from safetensors import safe_open

import ttnn
from models.autoports.google_gemma_4_12b_it.reference import accuracy as acc
from models.autoports.google_gemma_4_12b_it.tt import kv_cache as kvc
from models.autoports.google_gemma_4_12b_it.tt.generator_vllm import Gemma4ForCausalLM
from models.autoports.google_gemma_4_12b_it.tt.model_config import WORKER_L1_SIZE

GOLD = "/home/ttuser/bringup-gemma4-12b-p300/goldens"
CH = 4096
RING = 128


def params(n):
    return SimpleNamespace(temperature=[0.0] * n, top_k=[1] * n, top_p=[1.0] * n, seed=[None] * n)


def main():
    S0 = int(os.environ.get("DP_S0", "8192"))
    f = safe_open(f"{GOLD}/long32k.safetensors", "pt")
    ids = f.get_tensor("ids").reshape(-1).to(torch.int64)
    sp = [int(x) for x in f.get_tensor("sample_pos").tolist() if int(x) >= S0]
    sref = {int(p): i for i, p in enumerate(f.get_tensor("sample_pos").tolist())}
    slog = f.get_tensor("sample_logits")
    tail = f.get_tensor("tail_logits")  # rows: positions 32767 .. 33022
    T0 = 32767
    L = len(ids)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=512 << 20, worker_l1_size=WORKER_L1_SIZE)
    try:
        t0 = time.time()
        M = Gemma4ForCausalLM.initialize_vllm_model(None, mesh, 2, 65536)
        cfg = M.cfg
        groups = kvc.vllm_layer_groups(cfg)
        nglob = math.ceil(L / 256)
        per_user = 5 * RING + nglob
        Nb = 1 + 2 * per_user
        specs = []
        for i in range(cfg.n_layers):
            shape = (Nb, 1, 256, 512) if cfg.is_global(i) else (Nb, 4, 64, 256)
            specs.append((shape, torch.bfloat16, groups[i][1]))
        cache = M.allocate_kv_cache_per_layer(specs)
        W = M.W
        M.warmup_model_prefill(cache, enable_trace=False)
        M.warmup_model_decode(cache, enable_trace=False)
        M.warmup_model_prefill(cache, enable_trace=True)
        M.warmup_model_decode(cache, enable_trace=True)
        print(f"init+warmup {time.time()-t0:.0f}s, {len(sp)} sample positions >= {S0}", flush=True)

        def gblock(u, g, b):
            base = 1 + u * per_user + (g * RING if g < 5 else 5 * RING)
            return base + (b % RING if g < 5 else b)

        def tables(u, lo):
            per_group = {}
            for g in range(6):
                t = torch.zeros(1, W, dtype=torch.int32)
                bs = 64 if g < 5 else 256
                for b in range(min(W, math.ceil(L / bs))):
                    if g < 5 and (b + 1) * bs <= lo - cfg.window:
                        continue
                    t[0, b] = gblock(u, g, b)
                per_group[g] = t
            return [per_group[groups[i][0]] for i in range(cfg.n_layers)]

        def prefill(u, s, e):
            return M.prefill_forward(
                ids[:e].reshape(1, -1),
                kv_cache=cache,
                prompt_lens=[e],
                start_pos=[s],
                empty_slots=[u],
                page_tables_per_layer=tables(u, s),
                sampling_params=None,
            )[0, 0].float()

        first = [True]

        def decode(u, p, host):
            sp_ = None if host else params(1)
            o = M.decode_forward(
                ids[p : p + 1].reshape(1, 1),
                torch.tensor([p]),
                None,
                cache,
                read_from_device=True,
                page_tables_per_layer=tables(u, p),
                sampling_params=sp_,
                reload_inputs=True,
                reload_sampling_params=(not host and first[0]),
                reset_sampling_state=(not host and first[0]),
            )
            if not host:
                first[0] = False
            return o[0, 0].float() if host else None

        res = {"D": {}, "F": {}}
        # D
        t1 = time.time()
        for c in range(0, S0, CH):
            prefill(0, c, min(S0, c + CH))
        sset = set(sp)
        for p in range(S0, L - 1):
            host = p in sset or p >= T0
            lg = decode(0, p, host)
            if host:
                res["D"][p] = lg
        print(f"D done {time.time()-t1:.0f}s", flush=True)
        # F
        t1 = time.time()
        s = 0
        for e in sp + [T0]:
            while s < e + 1:
                ce = min(e + 1, s + CH)
                lg = prefill(1, s, ce)
                s = ce
            res["F"][e] = lg
        for p in range(T0 + 1, L - 1):
            res["F"][p] = decode(1, p, True)
        print(f"F done {time.time()-t1:.0f}s", flush=True)

        def ref(p):
            return tail[p - T0].float() if p >= T0 else slog[sref[p]].float()

        buckets = [(S0, 16384), (16384, 24576), (24576, 32767), (32767, 33023)]
        for name in ("D", "F"):
            for lo, hi in buckets:
                ps = [p for p in res[name] if lo <= p < hi]
                if not ps:
                    continue
                kl, ok = acc.kl_top1(torch.stack([res[name][p] for p in ps]), torch.stack([ref(p) for p in ps]))
                print(
                    f"{name} [{lo}, {hi}): n {len(ps)} KL mean {kl.mean():.4f} p95 "
                    f"{torch.quantile(kl, 0.95) if len(ps) > 1 else kl.max():.4f} max {kl.max():.4f} "
                    f"top1 {ok.float().mean():.3f}",
                    flush=True,
                )
        worst = sorted(((acc.kl_top1(res["D"][p][None], ref(p)[None])[0].item(), p) for p in sp), reverse=True)[:6]
        print("D worst sample positions (KL, pos):", [(round(k, 3), p) for k, p in worst], flush=True)
        worst = sorted(((acc.kl_top1(res["F"][p][None], ref(p)[None])[0].item(), p) for p in sp), reverse=True)[:6]
        print("F worst sample positions (KL, pos):", [(round(k, 3), p) for k, p in worst], flush=True)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
