# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Batched DFlash round time per lane size (users per pass), at a long prompt: the 32-user runner (8-row blocks, a
256-row pass) and runners of fewer users sharing its drafter and MoE weights (share=), each traced and timed on its own.

    BENCH_ISL=8192 BENCH_LANES=4,8,16,32 pytest models/demos/gpt_oss/tests/bench_dflash_lanes.py -s
"""

import os
import time

import torch
import ttnn
from loguru import logger

from models.demos.gpt_oss.demo.dflash_demo import fetch_books, parametrize_dflash_mesh
from models.demos.gpt_oss.tests.test_dflash_batched import book_prompts

ISL = int(os.environ.get("BENCH_ISL", 8192))
NEW = int(os.environ.get("BENCH_NEW", 256))
LANES = [int(x) for x in os.environ.get("BENCH_LANES", "4,8,16,32").split(",")]
PROMPTS = int(os.environ.get("BENCH_PROMPTS", 4))
USERS = 32


@parametrize_dflash_mesh()
def test_bench_lanes(mesh_device, device_params):
    import models.demos.gpt_oss.demo.text_demo as text_demo
    from models.demos.gpt_oss.config import MeshConfig, ModeConfig
    from models.demos.gpt_oss.tt.dflash.batched import BatchedDFlashRunner
    from models.ttt_compat.tt.generator import Generator

    fetch_books(ISL)
    U = USERS
    sb = ISL // 64
    own_n = -(-(NEW + 64 + 8) // 64) + 1
    W = sb + own_n
    base_own = PROMPTS * sb
    base_dummy = base_own + U * own_n
    pool = -(-max(base_dummy + 64, W + 1) // 32) * 32
    table = torch.empty(U, W, dtype=torch.int32)
    for u in range(U):
        table[u, :sb] = (u % PROMPTS) * sb + torch.arange(sb)
        table[u, sb:] = base_own + u * own_n + torch.arange(own_n)

    mesh_config = MeshConfig(mesh_device.shape, decode=ModeConfig(tp=mesh_device.shape[1], ep=1))
    model_args, model, _, kv_cache, tokenizer, processor, _ = text_demo.prepare_gpt_oss_generator_args(
        num_devices=mesh_device.get_num_devices(),
        data_parallel=1,
        mesh_device=mesh_device,
        global_batch_size=32,
        optimizations=None,
        max_seq_len=W * 64,
        page_params={"page_block_size": 64, "page_max_num_blocks_per_dp": pool},
        paged_attention=True,
        mesh_config=mesh_config,
        state_dict=None,
    )
    generator = Generator(model, model_args, mesh_device, processor=processor, tokenizer=tokenizer)
    V = model[0].vocab_size
    prompts = book_prompts(tokenizer, PROMPTS, ISL)
    main = BatchedDFlashRunner(generator, model[0], table, kv_cache, users=U, window=1024, ring=24, cache_users=U + 1)
    runners = {U: main}
    for L in LANES:
        if L != U:
            runners[L] = BatchedDFlashRunner(generator, model[0], table[:L].clone(), kv_cache, users=L, window=1024,
                                             block=8, share=main)  # fmt: skip

    firsts_p = []
    for p in range(PROMPTS):
        row = torch.empty(1, W, dtype=torch.int32)
        row[0, :sb] = p * sb + torch.arange(sb)
        row[0, sb:] = base_dummy + torch.arange(W - sb) % 64
        for rep in range(2 if p == 0 else 1):  # (the first: compile, then timed)
            ttnn.synchronize_device(mesh_device)
            t = time.perf_counter()
            logits = generator.prefill_forward_text(
                torch.tensor([prompts[p]]), page_table=row, kv_cache=kv_cache, prompt_lens=[ISL], empty_slots=[p % 32],
                enable_trace=False, warmup_prefill=False,
            )  # fmt: skip
            ttnn.synchronize_device(mesh_device)
            t_pf = time.perf_counter() - t
        firsts_p.append(int(logits.reshape(-1)[:V].float().argmax()))
        features = main.capture.prefill_features_device()
        t = time.perf_counter()
        for u in list(range(p, U, PROMPTS)) + ([U] if p == 0 else []):
            main.draft.add_prompt_context(features, user=u, n=ISL)
        ttnn.synchronize_device(mesh_device)
        t_ctx = (time.perf_counter() - t) / len(range(p, U, PROMPTS))
        features.deallocate(True)
        logger.info(f"prompt {p}: eager prefill {ISL} tokens {t_pf * 1e3:.0f} ms; drafter context {t_ctx * 1e3:.1f} ms/user")
    firsts = [firsts_p[u % PROMPTS] for u in range(U)]

    for L, r in runners.items():  # (every runner's resident outputs before any capture, as the vLLM class does)
        r._set_inputs([ISL] * L, firsts[:L])
        r.alloc_round_out()
    results = {}
    for L in sorted(runners):
        r = runners[L]
        lens = [ISL] * L
        r._set_inputs(lens, firsts[:L])
        r.capture_traces()
        try:
            t = time.perf_counter()
            toks, accept, times = r.generate([[0] * ISL] * L, NEW, firsts[:L])
            wall = time.perf_counter() - t
        finally:
            r.release_traces()
        if os.environ.get("BENCH_SPLIT"):  # the draft and verify (+ context) passes traced on their own
            r._set_inputs([ISL + 64] * L, firsts[:L])
            for name, fn in (("draft", r._draft_pass), ("verify+ctx", r._verify_pass), ("round", r._round_pass)):
                for t in fn():
                    t.deallocate(True)
                tid = ttnn.begin_trace_capture(mesh_device, cq_id=0)
                outs = fn()
                ttnn.end_trace_capture(mesh_device, tid, cq_id=0)
                ttnn.synchronize_device(mesh_device)
                t0 = time.perf_counter()
                for _ in range(20):
                    ttnn.execute_trace(mesh_device, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh_device)
                logger.info(f"SPLIT lane {L} {name}: {(time.perf_counter() - t0) / 20 * 1e3:.2f} ms")
                ttnn.release_trace(mesh_device, tid)
                for t in outs:
                    t.deallocate(True)
        rounds = len(times)
        acc = sum(sum(a) for a in accept) / sum(len(a) for a in accept)
        ms = wall / rounds * 1e3
        results[L] = (ms, acc)
        logger.info(f"lane {L} users ({r.rows} rows): {rounds} rounds of {ms:.2f} ms, {acc:.2f} tok/round, "
                    f"{acc * 1000 / ms:.1f} tok/s/user, {L * acc * 1000 / ms:.0f} tok/s total; first user's tokens "
                    f"{toks[0][:12]}")  # fmt: skip
    for L, (ms, acc) in results.items():
        logger.info(f"SUMMARY lane {L}: {ms:.2f} ms/round {acc:.2f} tok/round {acc * 1000 / ms:.1f} tok/s/user")
