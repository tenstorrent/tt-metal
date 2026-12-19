"""Direct test of tt/generator_vllm.py the way the plugin calls it (no vLLM process):
1. prefill a golden prompt prefix (two chunks: [0, c) then [c, P)) -> device-sampled greedy token vs fp32 argmax;
2. teacher-forced host-logits decode steps P..P+N (reload_inputs every step) vs golden logits (KL, top-1);
3. device-sampled resident greedy decode (reload_inputs=False after the first), async read; batch of 2 slots where
   slot 1 repeats slot 0's request: both must produce the same tokens (batched == solo).
4. trace safety: runs with TT_METAL_TRACE_ALLOC_TRACKING=1 (as served) and the plugin's two-phase warmup; extra
   prefills at unaligned starts (sliding/global splices, 0..3 skipped sliding blocks) after decode capture, a chunked
   row against the same row prefilled at once (host logits KL), then decode replays: any buffer allocated behind the
   traces fails execute_trace.
env: AD_TEXT (gpqa), AD_P (600), AD_N (64)
"""
import os

os.environ.setdefault("TT_METAL_TRACE_ALLOC_TRACKING", "1")  # read once at ttnn import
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


def params(n, temp=0.0, k=64, p=1.0, seed=None):
    return SimpleNamespace(temperature=[temp] * n, top_k=[k] * n, top_p=[p] * n, seed=[seed] * n)


def main():
    text = os.environ.get("AD_TEXT", "gpqa")
    P = int(os.environ.get("AD_P", "600"))
    N = int(os.environ.get("AD_N", "64"))
    f = safe_open(f"{GOLD}/{text}.safetensors", "pt")
    ids = f.get_tensor("ids")
    ref = f.get_tensor("logits")
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 2),
        trace_region_size=int(os.environ.get("AD_TRACE_MB", "512")) << 20,  # as serve.sh (P2 traces need > 256 MB)
        worker_l1_size=WORKER_L1_SIZE,
    )
    try:
        t0 = time.time()
        M = Gemma4ForCausalLM.initialize_vllm_model(None, mesh, 2, 8192)
        cfg = M.cfg
        Nb = 800
        groups = kvc.vllm_layer_groups(cfg)
        specs = []
        for i in range(cfg.n_layers):
            shape = (Nb, 1, 256, 512) if cfg.is_global(i) else (Nb, 4, 64, 256)
            specs.append((shape, torch.bfloat16, groups[i][1]))
        cache = M.allocate_kv_cache_per_layer(specs)
        # the plugin's warmup (model_runner.warmup_model): eager prefill + decode, then traced prefill + decode
        M.warmup_model_prefill(cache, enable_trace=False)
        M.warmup_model_decode(cache, enable_trace=False)
        M.warmup_model_prefill(cache, enable_trace=True)
        M.warmup_model_decode(cache, enable_trace=True)
        print(f"init+warmup {time.time()-t0:.0f}s", flush=True)
        # per-group tables for user u (slot u): disjoint ranges per group and user
        W = M.W

        def tables(users):
            per_group = {}
            nxt = 1
            for g in range(6):
                t = torch.zeros(len(users), W, dtype=torch.int32)
                for r, u in enumerate(users):
                    base = 1 + (g * 4 + u) * 32
                    t[r, :32] = torch.arange(base, base + 32)
                per_group[g] = t
            return [per_group[groups[i][0]] for i in range(cfg.n_layers)]

        # 1. prefill two chunks, slot 0
        c = 256
        tok = ids[:P].reshape(1, -1)
        out1 = M.prefill_forward(
            tok,
            kv_cache=cache,
            prompt_lens=[c],
            start_pos=[0],
            empty_slots=[0],
            page_tables_per_layer=tables([0]),
            sampling_params=None,
        )
        k1 = acc.kl_top1(out1[:, 0], ref[c - 1 : c].float())
        out = M.prefill_forward(
            tok,
            kv_cache=cache,
            prompt_lens=[P],
            start_pos=[c],
            empty_slots=[0],
            page_tables_per_layer=tables([0]),
            sampling_params=params(1),
        )
        print(
            f"prefill chunk1 last-row KL {k1[0].item():.4f} top1 {bool(k1[1].item())}; greedy after P={P}: "
            f"{int(out[0,0])} ref argmax {int(ref[P-1].argmax())}",
            flush=True,
        )
        # 2. teacher-forced host-logits decode
        lgs = []
        for j in range(N):
            p = P + j
            o = M.decode_forward(
                ids[p : p + 1].reshape(1, 1),
                torch.tensor([p]),
                None,
                cache,
                read_from_device=True,
                page_tables_per_layer=tables([0]),
                sampling_params=None,
                reload_inputs=True,
            )
            lgs.append(o[0, 0])
        rep = acc.compare_logits(torch.stack(lgs), ref[P : P + N].float(), offset=P)
        print("decode after prefill:", acc.format_report(rep), flush=True)
        # 4a. after capture: one row prefilled at once vs chunked at unaligned starts, two rows per call
        pre = dict(kv_cache=cache, sampling_params=None)
        full = M.prefill_forward(
            tok, prompt_lens=[P], start_pos=[0], empty_slots=[2], page_tables_per_layer=tables([2]), **pre
        )
        tk2 = torch.cat([tok, tok])
        cuts = [((0, 130), (0, 300)), ((130, 451), (300, 520)), ((451, P), (520, P))]  # rows u=2, u=3
        for (s2, e2), (s3, e3) in cuts:
            o = M.prefill_forward(
                tk2,
                prompt_lens=[e2, e3],
                start_pos=[s2, s3],
                empty_slots=[2, 3],
                page_tables_per_layer=tables([2, 3]),
                **pre,
            )
        kc = acc.kl_top1(o[:, 0], full[:, 0].expand(2, -1))
        print(
            f"after capture: chunked vs at-once prefill (rows 2,3) KL {kc[0].tolist()} top1 {kc[1].tolist()}",
            flush=True,
        )
        # 4b. one call, row 0 eager (a 1500-token chunk: no trace for its bucket) then row 1 traced (200 tokens):
        # no device output of row 0 may be alive at row 1's replay (TT_METAL_TRACE_ALLOC_TRACKING raises otherwise)
        ltok = ids.repeat(1 + 1500 // len(ids))[:1500].reshape(1, -1)
        o = M.prefill_forward(
            torch.cat([ltok, ltok]),
            prompt_lens=[1500, 200],
            start_pos=[0, 0],
            empty_slots=[2, 3],
            page_tables_per_layer=tables([2, 3]),
            **pre,
        )
        solo = M.prefill_forward(
            ltok, prompt_lens=[200], start_pos=[0], empty_slots=[3], page_tables_per_layer=tables([3]), **pre
        )
        kb = acc.kl_top1(o[1:2, 0], solo[:, 0])
        print(
            f"mixed eager+traced rows in one call: row 1 vs solo KL {kb[0].tolist()} top1 {kb[1].tolist()}", flush=True
        )
        # 4c. a shared prefix being written in the same call (vLLM caches blocks at schedule time): row 0 (slot 3) reads
        # positions [0, 512) from slot 2's blocks while row 1 (slot 2) writes [128, P) of them; slot 2's blocks first
        # hold another text, so a reader that runs first sees stale KV. Both rows must match the at-once prefill.
        from models.autoports.google_gemma_4_12b_it.tt import prefill as tpf

        t2, t3 = tables([2]), tables([3])
        shared = []
        for i in range(cfg.n_layers):
            blk = 64 if not cfg.is_global(i) else 256
            t = t3[i].clone()
            t[:, : 512 // blk] = t2[i][:, : 512 // blk]
            shared.append(torch.cat([t, t2[i]]))
        for order_by_start in (False, True):
            tpf.ORDER_BY_START = order_by_start
            M.prefill_forward(
                torch.randint(300, 200000, (1, P), generator=torch.Generator().manual_seed(0)),
                prompt_lens=[P],
                start_pos=[0],
                empty_slots=[2],
                page_tables_per_layer=t2,
                **pre,
            )  # stale content: another (random) text
            M.prefill_forward(tok, prompt_lens=[128], start_pos=[0], empty_slots=[2], page_tables_per_layer=t2, **pre)
            o = M.prefill_forward(
                tk2, prompt_lens=[P, P], start_pos=[512, 128], empty_slots=[3, 2], page_tables_per_layer=shared, **pre
            )
            ks = acc.kl_top1(o[:, 0], full[:, 0].expand(2, -1))
            dl = (o[:, 0].float() - full[:, 0].float()).abs().amax(-1)  # KL alone misses it: the last token is certain
            print(
                f"shared prefix written in the same call, rows by {'start' if order_by_start else 'slot'}: "
                f"reader KL {ks[0][0].item():.5f} max|dlogit| {dl[0].item():.3f}, writer KL {ks[0][1].item():.5f} "
                f"max|dlogit| {dl[1].item():.3f}",
                flush=True,
            )
        # chunked vs at-once differs by ~0.4-0.6 in max |dlogit|; a stale prefix by 7 (probe_prefix_read.py)
        assert dl[0].item() < 2.0, "reader row of a shared prefix differs (rows by start)"
        # 5. time a 128-token prefill (device-sampled first token, as TTFT) and a 900-token suffix on a cached prefix
        for label, (s5, e5) in (("prefill 128", (0, 128)), ("suffix 128 at 448", (448, 576))):
            ts = []
            for _ in range(5):
                t5 = time.time()
                M.prefill_forward(
                    tok,
                    kv_cache=cache,
                    prompt_lens=[e5],
                    start_pos=[s5],
                    empty_slots=[2],
                    page_tables_per_layer=tables([2]),
                    sampling_params=params(1),
                )
                ts.append(time.time() - t5)
            print(f"{label}: {1e3*min(ts):.1f} ms min, {1e3*sorted(ts)[2]:.1f} ms median", flush=True)
        # 3. resident greedy decode, 2 slots with the same request (re-prefill slot 1 from the same prompt)
        M.prefill_forward(
            tok,
            kv_cache=cache,
            prompt_lens=[P],
            start_pos=[0],
            empty_slots=[1],
            page_tables_per_layer=tables([1]),
            sampling_params=params(1),
        )
        first = int(out[0, 0])
        seqs = [[first], [first]]
        tab2 = tables([0, 1])
        handle = M.decode_forward(
            torch.tensor([[first], [first]]),
            torch.tensor([P, P]),
            None,
            cache,
            read_from_device=False,
            page_tables_per_layer=tab2,
            sampling_params=params(2),
            reload_inputs=True,
            reload_sampling_params=True,
            reset_sampling_state=True,
        )
        t1 = time.time()
        for j in range(N):
            h, ev = M.read_decode_output(handle, async_read=True)
            nxt = None
            if j + 1 < N:
                nxt = M.decode_forward(
                    torch.zeros(2, 1, dtype=torch.long),
                    torch.tensor([P, P]),
                    None,
                    cache,
                    read_from_device=False,
                    page_tables_per_layer=tab2,
                    sampling_params=params(2),
                    reload_inputs=False,
                )
            for e in ev:
                ttnn.event_synchronize(e)
            t = M.process_decode_output_host(h, is_tokens=True)
            seqs[0].append(int(t[0, 0]))
            seqs[1].append(int(t[1, 0]))
            handle = nxt
        dt = (time.time() - t1) / N
        print(f"resident greedy {N} steps: {dt*1e3:.2f} ms/step; slots equal {seqs[0] == seqs[1]}", flush=True)
        print(f"  slot0 tokens {seqs[0][:24]}", flush=True)
        print(f"  slot1 tokens {seqs[1][:24]}", flush=True)
        try:
            from transformers import AutoTokenizer

            tk = AutoTokenizer.from_pretrained("google/gemma-4-12B-it")
            print("  text:", repr(tk.decode(seqs[0])), flush=True)
            print("  ref continuation:", repr(tk.decode(ids[P : P + N].tolist())), flush=True)
        except Exception as e:  # noqa: BLE001
            print("tokenizer unavailable", e)
        M.release_persistent_capture()
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
