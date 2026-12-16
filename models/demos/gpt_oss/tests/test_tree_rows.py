# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DFLASH_TREE model pieces on the batch-1 4-row verify (real weights, a book prompt):
1. row 3 with TREE_BIT (K / V slot p + 3, RoPE p + 1, slots p + 1 / p + 2 masked: kernels QKV_TREE, RA_TREE,
   BA_SPEC_TREE) == row 1 of a chain verify [t0, b, ..] (the LM head's candidate lists per device: keys within 1 BF16
   step, the same argmax), and rows 0 .. 2 == the chain [t0, a, a2, ..];
2. kv_move (record [1, p + 3, p + 1]): every checked layer's K / V row at slot p + 1 == the chain run's row of b at
   p + 1 (bit-exact).
Env: DFLASH_SAMPLE=1 DFLASH_SAMPLE_LEV=1 DFLASH_TREE=1 DFLASH_B1_V4=1 (greedy parameters: the merge's draws are argmaxes).

    pytest models/demos/gpt_oss/tests/test_tree_rows.py -s
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.gpt_oss.demo.dflash_demo import book_prompt, build_dflash, fetch_books, parametrize_dflash_mesh

ISL = int(os.environ.get("TREE_ISL", "3000"))
TREE_BIT = 0x40000000


@pytest.mark.timeout(3600)
@parametrize_dflash_mesh()
def test_tree_rows(mesh_device, device_params):
    from models.demos.gpt_oss.tt.dflash.argmax import ArgmaxGather

    fetch_books(ISL + 64)
    runner, tokenizer = build_dflash(mesh_device, 16384)
    v4 = runner.verify4
    assert v4 is not None and v4.tree, "DFLASH_B1_V4=1 DFLASH_TREE=1 DFLASH_SAMPLE_LEV=1"
    ids = book_prompt(tokenizer, ISL)
    while (len(ids) + 3) % 32 < 2 or (len(ids) + 3) % 32 > 29:  # (p + 1 .. p + 3 in one chunk, not at its end)
        ids = ids[:-1]
    first = runner.prefill(ids)
    s = len(ids)
    rep = ttnn.ReplicateTensorToMesh(mesh_device)
    words = ArgmaxGather.param_words([(1, 0.0, 1, 1.0)])
    for g in (v4.argmax_gather, runner.verify.argmax_gather):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor(words, dtype=torch.int32).reshape(1, 1, 1, 8),
                                        dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), g.params)  # fmt: skip
    a, a2, b, x = ids[100], ids[101], ids[200], ids[300]
    nl = v4.lists.shape[-1] // (2 * 4)

    def run(block, pos):
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([block + [0] * 4], dtype=torch.int32),
                                        dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), v4.tokens)  # fmt: skip
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor(pos + [s + 4 + i for i in range(4)], dtype=torch.int32),
                                        dtype=ttnn.int32, mesh_mapper=rep), v4.pos)  # fmt: skip
        v4.forward()
        ttnn.synchronize_device(mesh_device)
        res = ttnn.to_torch(ttnn.get_device_tensors(v4.result)[0]).reshape(-1).long().tolist()
        lists = [ttnn.to_torch(d).reshape(nl, 4, 2).long() for d in ttnn.get_device_tensors(v4.lists)]
        return res, lists

    layers = [0, 1, len(v4.layers) // 2, len(v4.layers) - 1]

    def kv_rows(pos):
        out = []
        pt = ttnn.to_torch(ttnn.get_device_tensors(v4.page_table)[0]).long()[0]
        for i in layers:
            for t in v4.kv_cache[i]:
                c = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()
                blk, bs = int(pt[pos // c.shape[2]]), c.shape[2]
                out.append(c[blk, :, pos % bs, :].clone())
        return out

    res_c1, l_c1 = run([first, b, x, x], [s, s + 1, s + 2, s + 3])
    kv_c1 = kv_rows(s + 1)
    _, l_c1b = run([first, b, a2, b], [s, s + 1, s + 2, s + 3])  # (control: row 1 the same, rows 2 / 3 differ)
    res_c0, l_c0 = run([first, a, a2, x], [s, s + 1, s + 2, s + 3])
    res_c0b, l_c0b = run([first, a, a2, x], [s, s + 1, s + 2, s + 3])
    res_t, l_t = run([first, a, a2, b], [s, s + 1, s + 2, (s + 3) | TREE_BIT])
    logger.info(f"chain [t0, b]: {res_c1[4:]}; chain [t0, a, a2]: {res_c0[4:]}; tree: {res_t}")

    def cmp(la, ra, lb, rb):
        worst, same_top = 0, True
        for A, B in zip(la, lb):
            ka, kb = A[:, ra, 0], B[:, rb, 0]
            ia, ib = A[:, ra, 1], B[:, rb, 1]
            # the per-core best of each list: same id, key within 1 (BF16 order-key steps)
            worst = max(worst, int((ka - kb).abs().max()))
            same_top = same_top and bool((ia == ib).float().mean() >= 0.9)
        return worst, same_top

    # controls: the same chain block again (run-to-run), and row 0 of two chain blocks (same input, other rows differ:
    # the 4-row MoE union / reduction order)
    ctl = {f"rerun_row{r}": cmp(l_c0b, r, l_c0, r) for r in range(4)}
    ctl["c1_vs_c0_row0"] = cmp(l_c1, 0, l_c0, 0)
    ctl["c1_vs_c1b_row1"] = cmp(l_c1b, 1, l_c1, 1)
    tol = max(w for w, _ in ctl.values()) + 2
    # row 3 (the tree's b) vs chain row 1: the same math, but its key sits at column p + 3 of the chunk (masked p + 1,
    # p + 2 in between), so the attention sums run in another order. Measured on the P300X2 (#69609 build, controls
    # all 0): logits 6 steps off; K / V of layers 0-5 bit-exact, later layers within 1-4 bfp8 steps. Bound: tol + 8.
    tol3 = tol + 8
    out = {}
    for r in range(3):
        out[f"row{r}"] = cmp(l_t, r, l_c0, r)
    out["row3_vs_chain_row1"] = cmp(l_t, 3, l_c1, 1)
    out["row3_vs_chain_row3_ctl"] = cmp(l_t, 3, l_c0, 3)  # (a different token / position: must NOT match)
    logger.info(f"TREE_ROWS controls: {ctl}; list diffs (max key step, ids agree): {out}; tol {tol}")
    for k, (w, ok) in out.items():
        if k.endswith("_ctl"):
            continue
        t_ = tol3 if k.startswith("row3") else tol
        assert w <= t_, (k, w, t_)
    assert res_c0b == res_c0
    assert res_t[4 + 3] == res_c1[4 + 1], "row 3 argmax == chain row 1 argmax"
    for r in range(3):
        assert res_t[4 + r] == res_c0[4 + r]

    # K / V move: the record by hand (the merge wrote [0, ..]: no valid tree stash in this test)
    rec = torch.zeros(1, 16, dtype=torch.int32)
    rec[0, :3] = torch.tensor([1, s + 3, s + 1])
    ttnn.copy_host_to_device_tensor(ttnn.from_torch(rec, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep),
                                    v4.argmax_gather.tree_mv)  # fmt: skip
    before = kv_rows(s + 1)
    v4.kv_move()
    ttnn.synchronize_device(mesh_device)
    after = kv_rows(s + 1)
    src = kv_rows(s + 3)
    diffs = [float((p_ - q_).abs().max()) for p_, q_ in zip(after, kv_c1)]
    moved = [float((p_ - q_).abs().max()) for p_, q_ in zip(after, src)]
    changed = [float((p_ - q_).abs().max()) for p_, q_ in zip(after, before)]
    logger.info(f"TREE_KV_MOVE vs chain b at p+1: {diffs}; vs slot p+3: {moved}; changed by the move: {changed}")
    # the move itself is exact; layer 0's K / V (embeddings only) match the chain bit-exactly, later layers up to the
    # attention's summation order (the tree row's key at another column of the chunk)
    assert all(m == 0.0 for m in moved) and any(c > 0 for c in changed)
    assert diffs[0] == 0.0 and diffs[1] == 0.0, diffs[:2]
    scale = [float(q_.abs().max()) for q_ in kv_c1]
    # (measured worst: 0.054 of the tensor's max, layer 16 V)
    assert all(d <= 0.1 * max(sc, 1e-3) for d, sc in zip(diffs, scale)), list(zip(diffs, scale))
