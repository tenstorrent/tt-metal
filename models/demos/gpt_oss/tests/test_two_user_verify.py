# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Two users in one 8-row DFlash verify pass (FusedVerify users=2): rows 0-3 user A's block [last, d1 .. d3], rows 4-7
user B's, each with its own KV pages and positions. Each user's target argmaxes must match the one-user verify pass
on that user's own block (rows 0-3 of an 8-row block; the later rows do not affect them, causal attention), up to the
MoE union's exact / rounded expert reads (a row's non-top-1 experts read the exact parts when another row picks them
as top-1)."""

import os

import pytest
import torch
from loguru import logger

from models.demos.gpt_oss.demo.dflash_demo import book_prompt, build_dflash, fetch_books, parametrize_dflash_mesh

ISL_A = int(os.environ.get("TWO_ISL_A", "3000"))
ISL_B = int(os.environ.get("TWO_ISL_B", "5000"))
ROUNDS = int(os.environ.get("TWO_ROUNDS", "8"))


@pytest.mark.timeout(3600)
@parametrize_dflash_mesh()
def test_two_user_verify(mesh_device, device_params):
    from models.demos.gpt_oss.tt.dflash.verify import FusedVerify

    max_seq = 16384
    fetch_books(max(ISL_A, ISL_B))
    runner, tokenizer = build_dflash(mesh_device, max_seq)
    pt = runner.page_table.reshape(1, -1).int()
    half = pt.shape[1] // 2
    pt_a = pt[0].clone()  # positions < half * 64 in the first half of the blocks
    pt_b = torch.cat([pt[0, half:], pt[0, :half]])  # ... in the second half
    ids_a = book_prompt(tokenizer, ISL_A)
    ids_b = book_prompt(tokenizer, ISL_B)[-ISL_B:]
    assert max(len(ids_a), len(ids_b)) + 8 * ROUNDS + 16 < half * 64

    first = {}
    for name, ids, p in (("A", ids_a, pt_a), ("B", ids_b, pt_b)):
        runner.page_table = p.reshape(1, -1)
        first[name] = runner.prefill(ids)
    two = FusedVerify(runner.model, pt, runner.verify.kv_cache, rows=8, users=2)
    one = runner.verify
    rep = __import__("ttnn").ReplicateTensorToMesh(mesh_device)

    def run_one(p, start, block):
        import ttnn

        rows = torch.stack([p] * one.M)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(rows, dtype=ttnn.int32, mesh_mapper=rep), one.page_table)
        one.set_positions(start)
        tok = torch.tensor([block], dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(tok, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), one.tokens
        )
        one.forward()
        return one.read_result()[1]

    match = total = 0
    seq = {"A": list(ids_a), "B": list(ids_b)}
    last = dict(first)
    for rnd in range(ROUNDS):
        # each user's block: its last token + 3 drafts (the prompt's next tokens as stand-in drafts) / + 7 for one-user
        blocks = {u: [last[u]] + seq[u][100 + 7 * rnd : 107 + 7 * rnd] for u in "AB"}
        starts = {u: len(seq[u]) for u in "AB"}
        ref = {u: run_one(pa, starts[u], blocks[u])[:4] for u, pa in (("A", pt_a), ("B", pt_b))}
        two.set_users([pt_a, pt_b], [starts["A"], starts["B"]], blocks["A"][:4] + blocks["B"][:4])
        two.forward()
        got = two.read_result()[1]
        out = {"A": got[:4], "B": got[4:]}
        for u in "AB":
            m = sum(int(a == b) for a, b in zip(out[u], ref[u]))
            match, total = match + m, total + 4
            logger.info(f"round {rnd} user {u}: two-user {out[u]} one-user {ref[u]} ({m}/4)")
            # advance: the target's first prediction is always correct; keep K / V consistent with what was written
            seq[u].append(last[u])
            last[u] = ref[u][0]
    logger.info(f"TWO_USER_VERIFY: {match}/{total} target argmaxes match")
    assert match >= 0.95 * total
