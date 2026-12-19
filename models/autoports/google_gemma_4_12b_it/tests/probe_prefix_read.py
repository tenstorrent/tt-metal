"""Does a prefill chunk read its prefix from the KV cache? Row B starts at 512 and reads positions [0, 512) from slot
2's blocks: compare its last-row logits when those blocks hold the right text, a different text, and in one call
with the row that writes them (rows by slot order and by start). Setup as tests/test_adapter.py."""
import os

os.environ.setdefault("TT_METAL_TRACE_ALLOC_TRACKING", "1")
import torch
from safetensors import safe_open

import ttnn
from models.autoports.google_gemma_4_12b_it.reference import accuracy as acc
from models.autoports.google_gemma_4_12b_it.tt import kv_cache as kvc
from models.autoports.google_gemma_4_12b_it.tt import prefill as tpf
from models.autoports.google_gemma_4_12b_it.tt.generator_vllm import Gemma4ForCausalLM
from models.autoports.google_gemma_4_12b_it.tt.model_config import WORKER_L1_SIZE

GOLD = "/home/ttuser/bringup-gemma4-12b-p300/goldens"


def main():
    P = int(os.environ.get("PR_P", "600"))
    SB = int(os.environ.get("PR_SB", "512"))
    f = safe_open(f"{GOLD}/gpqa.safetensors", "pt")
    ids = f.get_tensor("ids")
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=512 << 20, worker_l1_size=WORKER_L1_SIZE)
    try:
        M = Gemma4ForCausalLM.initialize_vllm_model(None, mesh, 2, 8192)
        cfg = M.cfg
        Nb = 800
        groups = kvc.vllm_layer_groups(cfg)
        specs = [
            ((Nb, 1, 256, 512) if cfg.is_global(i) else (Nb, 4, 64, 256), torch.bfloat16, groups[i][1])
            for i in range(cfg.n_layers)
        ]
        cache = M.allocate_kv_cache_per_layer(specs)
        M.warmup_model_prefill(cache, enable_trace=False)
        M.warmup_model_decode(cache, enable_trace=False)
        M.warmup_model_prefill(cache, enable_trace=True)
        M.warmup_model_decode(cache, enable_trace=True)
        W = M.W

        def tables(u):
            per_group = {}
            for g in range(6):
                t = torch.zeros(1, W, dtype=torch.int32)
                base = 1 + (g * 4 + u) * 32
                t[0, :32] = torch.arange(base, base + 32)
                per_group[g] = t
            return [per_group[groups[i][0]] for i in range(cfg.n_layers)]

        t2, t3 = tables(2), tables(3)
        shared = []
        for i in range(cfg.n_layers):
            blk = 256 if cfg.is_global(i) else 64
            t = t3[i].clone()
            t[:, : SB // blk] = t2[i][:, : SB // blk]
            shared.append(t)
        tok = ids[:P].reshape(1, -1)
        g = torch.Generator().manual_seed(0)
        bad = torch.randint(300, 200000, (1, P), generator=g)  # another (random) text
        pre = dict(kv_cache=cache, sampling_params=None)

        def run(rows):  # rows: [(tokens, start, end, slot, tables)]
            return M.prefill_forward(
                torch.cat([r[0] for r in rows]),
                prompt_lens=[r[2] for r in rows],
                start_pos=[r[1] for r in rows],
                empty_slots=[r[3] for r in rows],
                page_tables_per_layer=[torch.cat([r[4][i] for r in rows]) for i in range(cfg.n_layers)],
                **pre,
            )

        def kl(a, b):
            k = acc.kl_top1(a, b)
            d = (a.float() - b.float()).abs().max().item()
            return f"KL {k[0].item():.5f} top1 {bool(k[1].item())} max|dlogit| {d:.3f}"

        full = run([(tok, 0, P, 2, t2)])[:, 0]
        b_good = run([(tok, SB, P, 3, shared)])[:, 0]
        print(f"B on the right prefix vs full: {kl(b_good, full)}", flush=True)
        run([(bad, 0, P, 2, t2)])
        b_bad = run([(tok, SB, P, 3, shared)])[:, 0]
        print(f"B on another text's prefix vs full: {kl(b_bad, full)}", flush=True)
        for order in (False, True):
            tpf.ORDER_BY_START = order
            run([(bad, 0, P, 2, t2)])
            run([(tok, 0, 128, 2, t2)])
            o = run([(tok, SB, P, 3, shared), (tok, 128, P, 2, t2)])
            print(
                f"one call, rows by {'start' if order else 'slot'}: reader {kl(o[0:1, 0], full)}, writer {kl(o[1:2, 0], full)}",
                flush=True,
            )
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
