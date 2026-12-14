# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Batched DFlash (tt/dflash/batched.py BatchedDFlashRunner): greedy DFlash for 32 / 64 / 128 / 256 users on the
batched decode model, every user's block of rows in one pass (32 users: 8-row blocks, a 256-row pass; 64: 4-row blocks,
256 rows; 128: 4-row blocks, a 512-row pass; 256: 2-row blocks, 512 rows). Each user's prompt is the demo's
chat-template book prompt (256 tokens, its book cut at offset 997 p, 32 distinct prompts; user u reads prompt u % 32's
K / V blocks). Checks the DFlash tokens against the target's own greedy
decode, teacher-forced (the batch-32 decode fed DFlash's tokens, its argmax at every position compared with DFlash's
next token; the first and last 32-user groups), and the mean accepted tokens per round; logs the tokens / s / user.

    pytest models/demos/gpt_oss/tests/test_dflash_batched.py -k "users_32 or users_128"   # (as CI; users_64 / users_256
                                                                                         # were gated on a Galaxy ring)
"""

import hashlib
import json
import os
import time

import pytest
import torch
from loguru import logger

from models.demos.gpt_oss.demo import galaxy_dp
from models.demos.gpt_oss.demo.dflash_demo import (
    PROMPT_DATE,
    PROMPT_FILE,
    _no_book,
    fetch_books,
    parametrize_dflash_mesh,
)
from models.ttt_compat.demo.simple_text_demo import load_inputs

ISL = 256  # prompt tokens per user
NEW_TOKENS = 256  # decoded tokens per user
PROMPTS = 32  # distinct prompts (user u reads prompt u % 32)
N_CHECK = 32  # teacher-forced positions per user
# (measured on QuietBox 2, 2026-10-23: agreement 0.96-0.98 over 16 positions; 4.47 / 3.13 tokens per round, 234 / 106
# tok/s/user; on a Galaxy ring, 2026-11-22: 32 / 64 / 128 / 256 users 4.77 / 3.23 / 3.23 / 1.85 tokens per round,
# 19.3 / 18.9 / 29.0 / 31.0 ms per round, 247.3 / 171.1 / 111.3 / 59.8 tok/s/user)
MIN_AGREEMENT = 0.9
# (CI runs users_32 and users_128 on QuietBox 2. The 64 / 256 gates are from the Galaxy ring runs above; on QuietBox 2,
# All Model Tests run 49354055484: 3.23 / 1.86 tokens per round, agreement 0.966 - 0.978)
MIN_ACCEPT = {32: 3.5, 64: 3.0, 128: 2.5, 256: 1.7}
RESULT_ENV = galaxy_dp.RESULT_ENV  # a JSON file to write the run's result to (tests/test_dflash_galaxy_dp.py)
ROWS_ENV = "DFLASH_ROWS_PER_PASS"  # rows per draft / verify pass (BatchedDFlashRunner rows_per_pass; the block follows)
BARRIER_ENV = galaxy_dp.BARRIER_ENV  # "<n>:<dir>": wait for n processes in dir before the timed rounds (galaxy dp)
BARRIER_TIMEOUT = 1800  # seconds


def barrier(spec, timeout=BARRIER_TIMEOUT):
    """Wait for the n processes of spec "<n>:<dir>" to arrive: each creates its own file in dir, then waits until n
    files exist (raises TimeoutError after timeout seconds)."""
    n, d = spec.split(":", 1)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, f"ready.{os.getpid()}"), "w").close()
    end = time.monotonic() + timeout
    while sum(f.startswith("ready.") for f in os.listdir(d)) < int(n):
        if time.monotonic() > end:
            raise TimeoutError(f"barrier {spec}: not all {n} processes ready after {timeout} s")
        time.sleep(0.05)


def book_prompts(tokenizer, n, isl):
    """n prompts of isl token ids: a chat-template user turn ```book cut``` + the prompt file's question, prompt p's
    book cut at token offset 997 p."""
    (question,) = [u["prompt"] for u in json.load(open(PROMPT_FILE))]
    (text,), _ = load_inputs(str(PROMPT_FILE), 1, instruct=True)
    book = text[len("```") : text.rindex("```")]
    if not book:
        _no_book("the prompt's book could not be downloaded (gutenberg.org)")
    mark = "XQXSENTINELXQX"
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": "```" + mark + "```\n\n" + question}],
        add_generation_prompt=True,
        tokenize=False,
        strftime_now=lambda fmt: PROMPT_DATE.strftime(fmt),
    )
    pre, post = (tokenizer.encode(t, add_special_tokens=False) for t in chat.split(mark))
    book_ids = tokenizer.encode(book, add_special_tokens=False)
    n_book = isl - len(pre) - len(post)
    return [pre + book_ids[(997 * p) % (len(book_ids) - n_book) :][:n_book] + post for p in range(n)]


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("users", [32, 64, 128, 256], ids=["users_32", "users_64", "users_128", "users_256"])
@parametrize_dflash_mesh()
def test_dflash_batched(mesh_device, device_params, users):
    import models.demos.gpt_oss.demo.text_demo as text_demo
    from models.demos.gpt_oss.config import MeshConfig, ModeConfig
    from models.demos.gpt_oss.tt.dflash.batched import BatchedDFlashRunner
    from models.ttt_compat.tt.generator import Generator

    fetch_books(ISL)
    U = users
    sb = ISL // 64  # a prompt's 64-position blocks
    own_n = (
        -(-(NEW_TOKENS + 64 + 8) // 64) + 1
    )  # a user's own blocks: the decoded tokens + a block + the compile passes
    W = sb + own_n  # page table width
    base_own = PROMPTS * sb
    base_dummy = base_own + U * own_n  # (the prefills' padding past their prompts)
    pool = -(-max(base_dummy + 64, W + 1) // 32) * 32
    table = torch.empty(U, W, dtype=torch.int32)
    for u in range(U):  # prompt u % 32's blocks, then the user's own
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
    if not model[0].layers[0].batched_decode:
        pytest.skip("batched DFlash needs the batched decode model (gpt-oss-20b, batch 32)")
    generator = Generator(model, model_args, mesh_device, processor=processor, tokenizer=tokenizer)
    V = model[0].vocab_size
    prompts = book_prompts(tokenizer, PROMPTS, ISL)
    rows_per_pass = int(os.getenv(ROWS_ENV, "0")) or None  # (default: the runner's block / rows per pass)
    runner = BatchedDFlashRunner(generator, model[0], table, kv_cache, users=U, rows_per_pass=rows_per_pass)

    # the prompts: prompt p into its blocks (the prefill's page table row: its blocks, then padding); the drafter's
    # context for every user reading it
    firsts_p = []
    for p in range(PROMPTS):
        row = torch.empty(1, W, dtype=torch.int32)
        row[0, :sb] = p * sb + torch.arange(sb)
        row[0, sb:] = base_dummy + torch.arange(W - sb) % 64
        logits = generator.prefill_forward_text(
            torch.tensor([prompts[p]]), page_table=row, kv_cache=kv_cache, prompt_lens=[ISL], empty_slots=[p % 32],
            enable_trace=False, warmup_prefill=False,
        )  # fmt: skip
        firsts_p.append(int(logits.reshape(-1)[:V].float().argmax()))
        features = runner.capture.prefill_features_device()
        for u in range(p, U, PROMPTS):
            runner.draft.add_prompt_context(features, user=u, n=ISL)
        features.deallocate(True)
    firsts = [firsts_p[u % PROMPTS] for u in range(U)]

    # traced DFlash rounds (the acceptance on device)
    lens = [ISL] * U
    runner._set_inputs(lens, firsts)
    runner.capture_traces()
    try:
        if os.getenv(BARRIER_ENV):  # (the data-parallel replicas time their rounds together)
            barrier(os.environ[BARRIER_ENV])
        t_start, t = time.time(), time.perf_counter()
        toks, accept, times = runner.generate([[0] * ISL] * U, NEW_TOKENS, firsts)
        wall = time.perf_counter() - t
        t_end = time.time()
    finally:
        runner.release_traces()
    rounds = len(times)
    mean_accept = sum(sum(a) for a in accept) / sum(len(a) for a in accept)
    round_ms = wall / rounds * 1e3
    logger.info(
        f"batched DFlash: {U} users, {runner.block}-row blocks, {runner.rows}-row passes: {rounds} rounds of "
        f"{round_ms:.1f} ms, {mean_accept:.2f} tokens per round, {mean_accept * 1000 / round_ms:.1f} tok/s/user"
    )

    # teacher-forced against the batch-32 decode (the first and last 32-user groups; positions >= ISL, rewritten in
    # order): toks[u] starts with the prefill's token, dec[u][j] is DFlash's token after position ISL + j (a user's
    # tokens end at its first EOS: its later positions are fed its last token and not compared)
    dec = [t[1:] for t in toks]
    agree = []
    for g in sorted({0, U // 32 - 1}):
        us = range(32 * g, 32 * g + 32)
        a = n = 0
        for j in range(N_CHECK - 1):
            tok_in = [firsts[u] if j == 0 or not dec[u] else dec[u][min(j, len(dec[u])) - 1] for u in us]
            out = generator.decode_forward(
                torch.tensor(tok_in), torch.tensor([ISL + j] * 32), enable_trace=False,
                page_table=table[32 * g : 32 * g + 32], kv_cache=kv_cache, sampling_params=None, reload_inputs=True,
                reload_page_table=True, reload_sampling_params=False, reset_sampling_state=False,
            )  # fmt: skip
            logits = out[0] if isinstance(out, tuple) else out
            arg = logits.reshape(32, -1)[:, :V].float().argmax(-1).tolist()
            a += sum(int(arg[i] == dec[u][j]) for i, u in enumerate(us) if j < len(dec[u]))
            n += sum(j < len(dec[u]) for u in us)
        agree.append(a / n)
    logger.info(f"batched DFlash vs the batch-32 decode, teacher-forced over {N_CHECK - 1} positions: {agree}")
    if os.getenv(RESULT_ENV):  # (the Galaxy data-parallel test reads every replica's result)
        with open(os.environ[RESULT_ENV], "w") as f:
            json.dump(
                {
                    "users": U,
                    "rounds": rounds,
                    "round_ms": round_ms,
                    "tokens_per_round": mean_accept,
                    "tok_s_user": mean_accept * 1000 / round_ms,
                    # the tokens the users kept (after the prefill's, up to EOS or the limit): the Galaxy total
                    "tokens_emitted": sum(max(len(t) - 1, 0) for t in toks),
                    "agreement": agree,
                    "t_start": t_start,  # (wall-clock time.time(): the timed rounds' window)
                    "t_end": t_end,
                    "tokens_sha256": hashlib.sha256(json.dumps(toks).encode()).hexdigest(),
                },
                f,
            )
    assert min(agree) >= MIN_AGREEMENT, f"teacher-forced agreement {agree} < {MIN_AGREEMENT}"
    if rows_per_pass is None:  # (the gates are for the default blocks; another pass size picks another block)
        assert mean_accept >= MIN_ACCEPT[U], f"mean accepted tokens per round {mean_accept:.2f} < {MIN_ACCEPT[U]}"
    else:
        logger.info(f"{ROWS_ENV}={rows_per_pass} ({runner.block}-row blocks): no acceptance gate")
