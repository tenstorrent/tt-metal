# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Two users per DFlash round (dflash/two_user.py) against the one-user runner: each user's generated tokens must
follow the one-user runner's (both are the target's greedy continuation; near-ties can split them late), and the
traced two-user round time and throughput are logged next to the one-user runner's."""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.gpt_oss.demo.dflash_demo import book_prompt, build_dflash, fetch_books, parametrize_dflash_mesh

ISL_A = int(os.environ.get("TWO_ISL_A", "3000"))
ISL_B = int(os.environ.get("TWO_ISL_B", "5000"))
NEW = int(os.environ.get("TWO_NEW", "256"))


def _prefix(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


@pytest.mark.timeout(5400)
@parametrize_dflash_mesh()
def test_two_user_round(mesh_device, device_params):
    from models.demos.gpt_oss.tt.dflash.two_user import TwoUserRunner

    fetch_books(max(ISL_A, ISL_B))
    runner, tokenizer = build_dflash(mesh_device, 16384)
    runner.set_draft_window(1024)
    pt = runner.page_table.reshape(1, -1).int()
    half = pt.shape[1] // 2
    pts = [pt[0].clone(), torch.cat([pt[0, half:], pt[0, :half]])]
    prompts = [book_prompt(tokenizer, ISL_A), book_prompt(tokenizer, ISL_B)]
    rep = ttnn.ReplicateTensorToMesh(mesh_device)
    tu = TwoUserRunner(runner)

    def two_user_run(debug=False):
        firsts = [tu.prefill(u, prompts[u], pts[u]) for u in range(2)]
        starts = [len(p) for p in prompts]
        if debug:  # one round by hand: the verify block's token input and result
            tu.set_inputs(pts, firsts, starts)
            tu.round_pass()
            tok = ttnn.to_torch(ttnn.get_device_tensors(tu.v2.tokens)[0]).reshape(-1).tolist()
            res = ttnn.to_torch(ttnn.get_device_tensors(tu.v2.result)[0]).reshape(-1).tolist()
            pos = ttnn.to_torch(ttnn.get_device_tensors(tu.v2.pos)[0]).reshape(-1).tolist()
            logger.info(f"DEBUG firsts {firsts} starts {starts} tokens {tok} result {res} next pos {pos}")
        return tu.generate(pts, firsts, starts, NEW)

    toks2, acc2, _ = two_user_run(debug=True)
    mean2 = sum(sum(a) for a in acc2) / (2 * len(acc2))
    logger.info(f"two-user eager: {len(acc2)} rounds, {mean2:.2f} tokens per user per round")

    def one_user(u):
        runner.page_table = pts[u].reshape(1, -1)
        rows = torch.stack([pts[u]] * runner.verify.M)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(rows, dtype=ttnn.int32, mesh_mapper=rep), runner.verify.page_table)
        first = runner.prefill(prompts[u])
        return first, runner.generate(prompts[u], NEW, first=first)

    ok = True
    ref = {}
    for u in range(2):
        first, (toks1, acc1, timing1) = one_user(u)
        ref[u] = (toks1, acc1)
        n = _prefix(toks2[u], toks1)
        logger.info(f"user {u}: two-user {len(toks2[u])} tokens, one-user {len(toks1)}, same first {n}; one-user "
                    f"{sum(acc1) / len(acc1):.2f} tokens per round")  # fmt: skip
        logger.info(f"user {u} two-user text: {tokenizer.decode(toks2[u][:120])!r}")
        logger.info(f"user {u} one-user text: {tokenizer.decode(toks1[:120])!r}")
        ok &= n >= 32

    # traced timing: one-user (user 0) then two-user
    runner.capture_traces()
    _, (toks1, acc1, timing1) = one_user(0)
    s1 = sum(sum(r) for r in timing1["rounds"])
    logger.info(f"ONE_USER traced: {sum(acc1) / len(acc1):.2f} tokens per round, {s1 / len(acc1) * 1e3:.3f} ms per "
                f"round, {len(toks1) / s1:.0f} tok/s")  # fmt: skip
    runner.release_traces()
    tu.capture()
    toks2, acc2, times2 = two_user_run()
    s2 = sum(times2[1:])
    n2 = sum(sum(a) for a in acc2[1:])
    logger.info(f"TWO_USER traced: {n2 / (2 * (len(acc2) - 1)):.2f} tokens per user per round, "
                f"{s2 / (len(acc2) - 1) * 1e3:.3f} ms per round, {n2 / s2:.0f} tok/s total, {n2 / s2 / 2:.0f} per user")  # fmt: skip
    for u in range(2):
        logger.info(f"user {u} traced two-user vs one-user: same first {_prefix(toks2[u], ref[u][0])}")
    tu.release()
    assert ok
