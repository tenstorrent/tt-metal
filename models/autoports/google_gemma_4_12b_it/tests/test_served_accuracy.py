"""Served-path accuracy against the fp32 goldens: the vLLM adapter (tt/generator_vllm.py) called as the plugin calls it,
with the plugin's warmup, trace-allocation tracking on, vLLM-style absolute block tables, prefill in chunks of
SA_CHUNK (2048 = serve.sh --max-num-batched-tokens) and teacher-forced decode with host logits (the traced decode
step, as served; host sampling only to read the logits).

Short positions: each text in SA_SHORT is prefilled to SA_P0 tokens, then decoded token by token to its end.
Long positions: the long32k golden (32768-token prompt + 256 model tokens) is prefilled to 32768 and its 255 next
positions decoded; compared with its tail logits.
env: SA_SHORT (gpqa,code,agentic,math), SA_P0 (16), SA_LONG (1), SA_CHUNK (2048), SA_OUT (json path)
"""
import json
import os
import time

os.environ.setdefault("TT_METAL_TRACE_ALLOC_TRACKING", "1")

import torch
from safetensors import safe_open

import ttnn
from models.autoports.google_gemma_4_12b_it.reference import accuracy as acc
from models.autoports.google_gemma_4_12b_it.tt import kv_cache as kvc
from models.autoports.google_gemma_4_12b_it.tt.generator_vllm import Gemma4ForCausalLM
from models.autoports.google_gemma_4_12b_it.tt.model_config import WORKER_L1_SIZE

GOLD = "/home/ttuser/bringup-gemma4-12b-p300/goldens"
BLK = 64


class Pool:
    """vLLM-like block allocation for one request in slot 0: per group, absolute block index -> pool block. Below
    SA_RING_FROM tokens of max_len, sliding groups keep every block (the window is applied by the model); above it
    (long replays that would not fit DRAM) each sliding group cycles through a ring of RING blocks, which covers
    the window plus a prefill chunk, as vLLM's sliding-window manager recycles blocks."""

    RING = 96

    def __init__(self, M, cfg, nb, ring=False):
        self.groups = kvc.vllm_layer_groups(cfg)
        self.W = M.W
        self.nb = nb
        self.cfg = cfg
        self.ring = ring
        self.gglob = next(self.groups[i][0] for i in range(cfg.n_layers) if cfg.is_global(i))

    @staticmethod
    def blocks_needed(cfg, max_len, ring):
        if not ring:
            return 6 * (max_len // BLK) + 8
        return 5 * Pool.RING + max_len // BLK + 8

    def tables(self, n_tokens):
        per_group = {}
        need = -(-n_tokens // BLK)
        assert need <= self.W, (need, self.W)
        nxt = 1
        for g in range(6):
            t = torch.zeros(1, self.W, dtype=torch.int32)
            if self.ring and g != self.gglob:
                t[0, :need] = nxt + torch.arange(need) % self.RING
                nxt += self.RING
            else:
                t[0, :need] = torch.arange(nxt, nxt + need)
                nxt += need
            per_group[g] = t
        assert nxt <= self.nb, (nxt, self.nb)
        return [per_group[self.groups[i][0]] for i in range(self.cfg.n_layers)]


def prefill(M, cache, ids, end, tabs, chunk):
    s = 0
    out = None
    while s < end:
        e = min(end, s + chunk)
        out = M.prefill_forward(
            ids[:e].reshape(1, -1),
            kv_cache=cache,
            prompt_lens=[e],
            start_pos=[s],
            empty_slots=[0],
            page_tables_per_layer=tabs,
            sampling_params=None,
        )
        s = e
    return out[0, 0]


def decode(M, cache, ids, p0, p1, tabs):
    lgs = []
    for p in range(p0, p1):
        o = M.decode_forward(
            ids[p : p + 1].reshape(1, 1),
            torch.tensor([p]),
            None,
            cache,
            read_from_device=True,
            page_tables_per_layer=tabs,
            sampling_params=None,
            reload_inputs=True,
        )
        lgs.append(o[0, 0])
    return torch.stack(lgs)


def main():
    short = [t for t in os.environ.get("SA_SHORT", "gpqa,code,agentic,math").split(",") if t]
    p0 = int(os.environ.get("SA_P0", "16"))
    do_long = os.environ.get("SA_LONG", "1") == "1"
    chunk = int(os.environ.get("SA_CHUNK", "2048"))
    out_path = os.environ.get("SA_OUT", "")
    replay = [t for t in os.environ.get("SA_REPLAY", "").split(",") if t]  # goldens/replay/<name> (replay_ref.py)
    max_len = int(os.environ.get("SA_MAXLEN", 33280 if (do_long or replay) else 4096))
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=512 << 20, worker_l1_size=WORKER_L1_SIZE)
    report = {"p0": p0, "chunk": chunk}
    try:
        M = Gemma4ForCausalLM.initialize_vllm_model(None, mesh, 1, max_len)
        cfg = M.cfg
        ring = max_len > int(os.environ.get("SA_RING_FROM", "65536"))
        nb = Pool.blocks_needed(cfg, max_len, ring)
        groups = kvc.vllm_layer_groups(cfg)
        specs = [
            (((nb, 1, 256, 512) if cfg.is_global(i) else (nb, 4, 64, 256)), torch.bfloat16, groups[i][1])
            for i in range(cfg.n_layers)
        ]
        cache = M.allocate_kv_cache_per_layer(specs)
        M.warmup_model_prefill(cache, enable_trace=False)
        M.warmup_model_decode(cache, enable_trace=False)
        M.warmup_model_prefill(cache, enable_trace=True)
        M.warmup_model_decode(cache, enable_trace=True)
        pool = Pool(M, cfg, nb, ring)
        for name in short:
            f = safe_open(f"{GOLD}/{name}.safetensors", "pt")
            ids, ref = f.get_tensor("ids"), f.get_tensor("logits")
            role = torch.tensor(json.load(open(f"{GOLD}/{name}.json"))["role"])
            S = ids.shape[0]
            tabs = pool.tables(S + 1)
            t0 = time.time()
            first = prefill(M, cache, ids, p0, tabs, chunk)
            lg = torch.cat([first[None], decode(M, cache, ids, p0, S - 1, tabs)])
            r = acc.compare_logits(lg, ref[p0 - 1 : S - 1].float(), offset=p0 - 1, role=role)
            report[name] = r
            print(f"{name} [{p0-1},{S-1}) {time.time()-t0:.0f}s:", acc.format_report(r), flush=True)
        longs = (["long32k"] if do_long else []) + [f"replay/{r}" for r in replay]
        for lname in longs:
            f = safe_open(f"{GOLD}/{lname}.safetensors", "pt")
            meta = json.load(open(f"{GOLD}/{lname}.json"))
            ids = f.get_tensor("ids")
            tail = f.get_tensor("tail_logits")
            P = meta["n_prompt"]
            n = min(tail.shape[0], ids.shape[0] - P + 1)
            tabs = pool.tables(P + n + 1)
            t0 = time.time()
            first = prefill(M, cache, ids, P, tabs, chunk)
            t1 = time.time()
            lg = torch.cat([first[None], decode(M, cache, ids, P, P + n - 1, tabs)])
            role = torch.tensor(meta["role"])
            r = acc.compare_logits(lg, tail[:n].float(), offset=P - 1, role=role)
            pf = {}
            if lname != "long32k":  # replay: also the reference/TT probability of each forced token
                tgt = ids[P : P + n].long()
                pr = torch.softmax(tail[:n].float(), -1).gather(1, tgt[:, None])[:, 0]
                pt = torch.softmax(lg.float(), -1).gather(1, tgt[:, None])[:, 0]
                pf = dict(ref_mean=pr.mean().item(), tt_mean=pt.mean().item())
                pf.update(ref_tail64=pr[-64:].mean().item(), tt_tail64=pt[-64:].mean().item())
                stops = torch.tensor([1, 106, 50])  # <eos>, <turn|>, <|tool_response>: generation_config's stop ids
                sr = torch.softmax(tail[: n - 1].float(), -1)[:, stops].sum(-1)  # rows before the forced final stop
                st = torch.softmax(lg[: n - 1].float(), -1)[:, stops].sum(-1)
                pf.update(ref_pstop_mean=sr.mean().item(), tt_pstop_mean=st.mean().item())
                pf.update(ref_pstop_max=sr.max().item(), tt_pstop_max=st.max().item())
                if os.environ.get("SA_SAVE_LOGITS"):  # TT logits of the replay rows, for per-position comparison
                    torch.save(lg.float(), f"{os.environ['SA_SAVE_LOGITS']}_{lname.replace('/', '_')}.pt")
                report[lname + ":p_forced"] = pf
            report[lname] = r
            print(
                f"{lname} prefill {P} in {t1-t0:.1f}s, positions [{P-1},{P+n-1}):",
                acc.format_report(r),
                {k: round(v, 4) for k, v in pf.items()},
                flush=True,
            )
        M.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    if out_path:
        json.dump(report, open(out_path, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
