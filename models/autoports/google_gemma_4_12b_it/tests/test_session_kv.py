"""Session reuse with decode-written KV vs a cold prefill, through tt/generator_vllm.py as the plugin calls it.

The served probe's long-session check: a prompt P prefilled, D tokens decoded (their KV written by decode), then the
same text plus an extension E prefilled again from the cached prefix (warm: starts at the last 256-aligned position,
as vLLM's prefix-cache hit does) vs the whole text prefilled cold. Here the decode is teacher-forced on fixed text.
Reports: last-row logits warm vs cold (KL, top-1, top-2 gap), then K/V cache contents of slot A (decode-written) vs
slot B (prefill-written) per layer kind and per 1024-position bucket (relative mean and max difference), so a
position- or layer-specific fault stands out from bfp8/matmul noise.
Sliding groups use a ring of blocks with out-of-window entries on the null block 0, as vLLM's sliding-window manager.
env: SK_P (30000), SK_D (10000), SK_E (60), SK_LAYERS (0,5,23,47)
"""
import math
import os

os.environ.setdefault("TT_METAL_TRACE_ALLOC_TRACKING", "1")
import time
from types import SimpleNamespace

import torch
from safetensors import safe_open

import ttnn
from models.autoports.google_gemma_4_12b_it.tt import kv_cache as kvc
from models.autoports.google_gemma_4_12b_it.tt.generator_vllm import Gemma4ForCausalLM
from models.autoports.google_gemma_4_12b_it.tt.model_config import WORKER_L1_SIZE

GOLD = "/home/ttuser/bringup-gemma4-12b-p300/goldens"
CH = 4096  # the server's max_num_batched_tokens
RING = 128  # sliding blocks per user per group (covers a 4096 chunk + the 1024 window)


def params(n):
    return SimpleNamespace(temperature=[0.0] * n, top_k=[1] * n, top_p=[1.0] * n, seed=[None] * n)


def main():
    P = int(os.environ.get("SK_P", "30000"))
    D = int(os.environ.get("SK_D", "10000"))
    E = int(os.environ.get("SK_E", "60"))
    layers = [int(x) for x in os.environ.get("SK_LAYERS", "0,5,23,47").split(",")]
    ids = torch.cat(
        [
            safe_open(f"{GOLD}/{n}.safetensors", "pt").get_tensor("ids").reshape(-1)
            for n in ("long32k", "long4k", "code", "math", "gpqa", "agentic")
        ]
    )
    L = P + D + E
    assert len(ids) >= L, (len(ids), L)
    ids = ids[:L].to(torch.int64)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=512 << 20, worker_l1_size=WORKER_L1_SIZE)
    try:
        t0 = time.time()
        M = Gemma4ForCausalLM.initialize_vllm_model(None, mesh, 2, 65536)
        cfg = M.cfg
        groups = kvc.vllm_layer_groups(cfg)
        nglob = math.ceil(L / 256)
        per_user = 5 * RING + nglob
        Nb = 1 + 3 * per_user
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
        print(f"init+warmup {time.time()-t0:.0f}s, pool {Nb} blocks, table width {W}", flush=True)

        def base(u, g):
            return 1 + u * per_user + (g * RING if g < 5 else 5 * RING)

        def gblock(u, g, b):  # block id of user u, group g, logical block b
            return base(u, g) + (b % RING if g < 5 else b)

        def tables(u, lo):
            """per-layer [1, W] tables for user u; sliding entries ending at or before lo - window on null block 0"""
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

        def prefill(u, s, e, first=CH):
            out = None
            tok = ids[:e].reshape(1, -1)
            cuts = [s] + list(range(s + first, e, CH)) + [e]
            for c, ce in zip(cuts[:-1], cuts[1:]):
                out = M.prefill_forward(
                    tok[:, :ce],
                    kv_cache=cache,
                    prompt_lens=[ce],
                    start_pos=[c],
                    empty_slots=[u],
                    page_tables_per_layer=tables(u, c),
                    sampling_params=None,
                )
            return out[0, 0].float()

        # A: prefill P, decode D teacher-forced (device sampler), then warm prefill from the 256-aligned hit
        t1 = time.time()
        prefill(0, 0, P)
        for j in range(D):
            p = P + j
            M.decode_forward(
                ids[p : p + 1].reshape(1, 1),
                torch.tensor([p]),
                None,
                cache,
                read_from_device=True,
                page_tables_per_layer=tables(0, p),
                sampling_params=params(1),
                reload_inputs=True,
                reload_sampling_params=(j == 0),
                reset_sampling_state=(j == 0),
            )
        print(f"A: prefill {P} + decode {D}: {time.time()-t1:.0f}s", flush=True)
        hit = ((P + D) // 256) * 256
        la = prefill(0, hit, L)
        # B: cold prefill of all L
        lb = prefill(1, 0, L)
        # C: cold prefill of all L with chunk boundaries shifted by 2048 (a prefill-vs-prefill control)
        lcc = prefill(2, 0, L, first=2048)
        pc = torch.log_softmax(lcc, -1)
        pa, pb = torch.log_softmax(la, -1), torch.log_softmax(lb, -1)
        print(f"last row shifted-chunk cold C vs cold B: KL {(pb.exp() * (pb - pc)).sum().item():.5f}", flush=True)
        kl = (pb.exp() * (pb - pa)).sum().item()
        ta, tb = la.topk(2), lb.topk(2)
        print(
            f"last row warm vs cold: KL(cold||warm) {kl:.5f} top1 warm {ta.indices.tolist()} cold {tb.indices.tolist()} "
            f"warm top2 logprobs {[round(x, 4) for x in pa[ta.indices].tolist()]} cold "
            f"{[round(x, 4) for x in pb[tb.indices].tolist()]}",
            flush=True,
        )
        # K/V contents: A (decode-written in [P, hit), prefill-written elsewhere) vs B (prefill-written)
        for i in layers:
            lc = cache.layer(i)
            g = groups[i][0]
            bs = lc.block_size
            lo = P if g == 5 else max(P, hit - cfg.window)
            lo = (lo // bs) * bs
            for name, t in (("K", lc.k), ("V", lc.v)):
                full = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).float()
                n = full.shape[0] // 2
                rows = []
                for b in range(lo // bs, math.ceil(L / bs)):
                    xa = full[:n][gblock(0, g, b)]  # chip 0: [nkv, bs, hd]
                    xb = full[:n][gblock(1, g, b)]
                    rows.append((b * bs, xa, xb))
                buckets = {}
                xc_rows = {b: full[:n][gblock(2, g, b)] for b in range(lo // bs, math.ceil(L / bs))}
                big_ab, big_cb = [], []
                for p0, xa, xb in rows:
                    xc = xc_rows[p0 // bs]
                    for r in range(bs):
                        pos = p0 + r
                        if pos >= L:
                            break
                        m = max(xb[:, r].abs().mean().item(), 1e-9)
                        if (xa[:, r] - xb[:, r]).abs().mean().item() / m > 0.5:
                            big_ab.append(pos)
                        if (xc[:, r] - xb[:, r]).abs().mean().item() / m > 0.5:
                            big_cb.append(pos)
                print(
                    f"layer {i} {name}: positions with rel diff > 0.5: A-B {len(big_ab)} {big_ab[:12]}; "
                    f"C-B {len(big_cb)} {big_cb[:12]}",
                    flush=True,
                )
                for p0, xa, xb in rows:
                    for r in range(bs):
                        pos = p0 + r
                        if pos >= L:
                            break
                        k = "decode" if P <= pos < hit else "prefill"
                        key = (k, (pos // 1024) * 1024)
                        d = (xa[:, r] - xb[:, r]).abs()
                        buckets.setdefault(key, []).append(
                            (d.mean().item() / max(xb[:, r].abs().mean().item(), 1e-9), d.max().item())
                        )
                worst = max(v[1] for vs in buckets.values() for v in vs)
                print(f"layer {i} ({'global' if g == 5 else 'sliding'}) {name}: max |A-B| {worst:.4f}", flush=True)
                for (k, b0), vs in sorted(buckets.items(), key=lambda kv: kv[0][1]):
                    rel = sorted(v[0] for v in vs)
                    print(
                        f"   {k:7s} [{b0}, {b0+1024}): rel mean diff median {rel[len(rel)//2]:.4f} max {rel[-1]:.4f}"
                        f" max|d| {max(v[1] for v in vs):.4f} (n={len(vs)})",
                        flush=True,
                    )
                del full
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
