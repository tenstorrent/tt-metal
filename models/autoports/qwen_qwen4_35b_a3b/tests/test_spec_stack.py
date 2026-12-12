# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F2 (doc/SPEC_DESIGN.md, STATUS.md ladder): speculative VERIFY rows through the whole 40-layer decode stack vs plain
decode, bitwise.

U = --users requests, user u prefilled into slot u. Prompts: real token ids from --seq (data/f1 sequence jsons, cycled),
P_u = --prompt-len + 8 u tokens (multiples of 4, so the indexer's open group starts empty).

Plain reference: --steps greedy steps of the U users together on the generator's B 8 stack (host-sampling form,
logits read per step), giving tokens x_P+1.. and logits.

Then the slots are restored to their post-prompt state (GDN from the prefill's state blocks, PLE conv history from
the prefill store) and replayed on a chain stack. The chain stack has B = U (K + 1) rows; user u owns rows
u CH .. u CH + K, CH = K + 1 <= 3. It uses GDN chain mode + slot selector, QSA_CHAIN, and the PLE per-row 18-slot
ring. Each verify round:
- row 0 = the committed token; rows 1..K = drafts (the true next tokens, or a wrong token with probability
  --p-wrong).
- per user, greedy acceptance a = the leading drafts equal to the previous row's argmax.
- rows 0..a must equal the plain logits at those positions BITWISE.
- the user's next round starts at pos0 + a + 1. GDN: the next chain head reads the accepted row's slot, no copies.

The chain stack is built with the decode buckets' invariance switches (QMK_XP_IDDEAL / QMK_GR_XL / QMK_GLUE_RB_MIN 4 /
QMK_TINY_MIN 4), whose B <= 4 stacks are bitwise equal to the B 8 stack.

Run (serving env: bin/serve_s.sh's QWEN4_* exports), e.g.:
  QWEN4_GDN_ROWS=16 devjob.sh f2 3600 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_spec_stack \
      --seq $R/data/f1/f0_c1_s16_card_s16_02.json --prompt-len 1024 --steps 24 [--users 4 --seq a.json b.json ...]
"""

import argparse
import json
import os
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import Alloc, Req, prefill, restore, specs
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import head_stage as HS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk import ple_stage as PS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

INVARIANT_ENV = dict(QMK_XP_IDDEAL="1", QMK_GR_XL="1", QMK_GLUE_RB_MIN="4", QMK_TINY_MIN="4")


def bits(t):
    t = t.contiguous().float()
    return t.view(torch.int32)


def plain_run(gen, B, users, steps):
    """greedy host-sampling steps of slots 0..U-1 together. users: [(req, first, P)] -> per user (tokens [steps],
    logits [steps, V])"""
    tok = torch.zeros(B, 1, dtype=torch.int64)
    pos = torch.full((B,), -1, dtype=torch.int64)
    pt = torch.zeros(B, 64, dtype=torch.int32)
    for u, (req, first, P) in enumerate(users):
        tok[u, 0], pos[u], pt[u] = first, P, req.pt[0]
    toks, lgs = [[] for _ in users], [[] for _ in users]
    for k in range(steps):
        h = gen.decode(tok, pos, pt, None, reload_inputs=k == 0, reload_page_table=False,
                       reload_sampling_params=False, reset_sampling_state=False)  # fmt: skip
        t = gen.read_tokens(h)
        for u in range(len(users)):
            toks[u].append(int(t[u]))
            lgs[u].append(h["logits"][u].float().clone())
    return [(toks[u], torch.stack(lgs[u])) for u in range(len(users))]


def probe_run(stack, rows):
    """debug (--probe-pos): the stack's programs one by one (eager), the residual stream rows `rows` after each
    -> [(kind, L, r [len(rows), 8192])]"""
    out = []
    for (kind, L), p in zip(stack.keys, stack.programs):
        p.run()
        ttnn.synchronize_device(stack.mesh)
        out.append((kind, L, stack.stream.get(0)[rows].clone()))
    return out


def snap_state(st, L):
    """debug (--probe-state): QSA layer L's kv / kc / tail on chip 0"""
    ttnn.synchronize_device(st.mesh) if hasattr(st, "mesh") else None
    return {k: st.read_qsa(L, k)[0].clone() for k in ("kv", "kc", "tail")}


def snap_cmp(tag, a_, b_):
    for k in a_:
        x, y = a_[k], b_[k]
        x2, y2 = x.reshape(x.shape[0] if x.dim() > 1 else 1, -1), y.reshape(y.shape[0] if y.dim() > 1 else 1, -1)
        if x2.shape[0] < 64 and x.dim() > 2:  # [1, 1, N, W] style: split on the second to last dim
            x2, y2 = x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1])
        xb = x2.contiguous().view(torch.uint8).reshape(x2.shape[0], -1)
        yb = y2.contiguous().view(torch.uint8).reshape(y2.shape[0], -1)
        diff = (xb != yb).any(1).nonzero().flatten().tolist()
        print(f"[state] {tag} {k} shape {list(x.shape)} {x.dtype}: {len(diff)} differing rows {diff[:40]}", flush=True)


def probe_cmp(tag, pr, pc, i_p, i_c):
    """first program whose stream row differs (plain row i_p vs chain row i_c)"""
    first = None
    for (k, L, a_), (k2, L2, b_) in zip(pr, pc):
        assert (k, L) == (k2, L2), ((k, L), (k2, L2))
        d = (a_[i_p] - b_[i_c]).abs().max().item()
        eq = torch.equal(bits(a_[i_p]), bits(b_[i_c]))
        print(f"[probe] {tag} {k}{'' if L is None else L}: {'EQ' if eq else f'max|d| {d:.4g}'}", flush=True)
        if not eq and first is None:
            first = (k, L)
    print(f"[probe] {tag} first differing program: {first}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, nargs="+", help="data/f1 sequence json (ids), one per user (cycled)")
    ap.add_argument("--users", type=int, default=1, help="users U (chain stack B = U (K + 1)); user u's prompt is "
                    "--prompt-len + 8 u tokens")  # fmt: skip
    ap.add_argument("--prompt-len", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--K", type=int, default=2)
    ap.add_argument("--pad-B", type=int, default=0, help="chain stack rows (>= U (K + 1); the rest idle)")
    ap.add_argument("--p-wrong", type=float, default=0.3)
    ap.add_argument("--p-short", type=float, default=0.0, help="probability that a user has fewer than K "
                    "drafts this round (rows past them idle: position -1)")  # fmt: skip
    ap.add_argument("--nvb", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--lens",
        type=int,
        nargs="+",
        default=None,
        help="explicit per-user prompt lengths (multiples of 4), overriding --prompt-len + 8 u",
    )
    ap.add_argument(
        "--probe-pos",
        type=int,
        nargs="+",
        default=[],
        help="debug: positions (user 0) whose residual stream is compared after every program",
    )
    ap.add_argument(
        "--probe-solo",
        action="store_true",
        help="debug: a round whose row 0 is a probe position runs row 0 alone (drafts idle)",
    )
    ap.add_argument(
        "--probe-state",
        type=int,
        default=None,
        help="debug: QSA layer whose kv / kc / tail are " "compared (plain vs chain) before each probe position's step",
    )
    a = ap.parse_args()
    CH = a.K + 1
    assert 1 <= CH <= 3, "PLE per-row ring: chains of <= 3 rows (K 0: a plain stack of B = --pad-B, control)"
    U = a.users
    Ps = [a.prompt_len + 8 * u for u in range(U)]
    if a.lens:
        assert len(a.lens) == U and all(x % 4 == 0 for x in a.lens), a.lens
        Ps = list(a.lens)
    assert all(P % 4 == 0 for P in Ps), "P must be a multiple of 4 (the indexer tail is not restored)"
    idss = []
    for u in range(U):
        seq = json.load(open(a.seq[u % len(a.seq)]))
        idss.append([int(x) for x in seq["ids"]][: Ps[u]])
        assert len(idss[u]) == Ps[u], f"sequence {a.seq[u % len(a.seq)]} has {len(seq['ids'])} ids < P {Ps[u]}"
    B = 8
    BC = max(U * CH, a.pad_B)
    gslots = int(os.environ.get("QWEN4_GDN_ROWS", B))
    need = B + U * a.K + (BC > U * CH)
    assert gslots >= need, f"QWEN4_GDN_ROWS={gslots}: need >= {need} GDN slots (drafts write B.., padding one more)"
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    ok = True
    try:
        t0 = time.time()
        gen = Qwen4Generator(mesh, max_batch_size=B, max_seq_len=8192)
        gen.allocate(specs(a.nvb), lambda e: isinstance(e[0][0], (tuple, list)))
        gen.capture()
        print(f"[f2] generator ready in {time.time() - t0:.0f} s (buckets {gen.buckets})", flush=True)
        alloc = Alloc(a.nvb)
        reqs, firsts = [], []
        for u in range(U):
            r = Req(idss[u] + [0] * (a.steps + 16), alloc, B)
            cuts = list(range(0, Ps[u], GC.VB)) + [Ps[u]]
            lg = None
            for s0, e in zip(cuts[:-1], cuts[1:]):
                lg = prefill(gen, B, r, u, s0, e, final=e == Ps[u])
            reqs.append(r)
            firsts.append(int(lg.argmax()))
        # ---- plain reference (the U users decoded together on the B 8 stack)
        probes_p = {}  # pos -> plain per-program streams (user 0's row)
        snaps_p = {}  # pos -> plain QSA state (--probe-state) before that step
        if a.probe_state is not None:
            print(f"[state] user 0 block table {[int(v) for v in reqs[0].pt[0][:24]]}", flush=True)
        from models.autoports.qwen_qwen4_35b_a3b.tt.decode import DecodeStack as _DS

        rep0, step_ = _DS.replay, [0]
        if a.probe_pos:  # the plain steps' stack (whichever bucket is resident) runs program by program there

            def rep(self_, blocking=False):
                p_ = Ps[0] + step_[0]
                step_[0] += 1
                if p_ in a.probe_pos:
                    print(f"[probe] plain pos {p_} on the B {self_.B} stack", flush=True)
                    if a.probe_state is not None:
                        ttnn.synchronize_device(self_.mesh)
                        snaps_p[p_] = snap_state(gen.state, a.probe_state)
                    probes_p[p_] = probe_run(self_, [0])
                else:
                    rep0(self_, blocking=blocking)

            _DS.replay = rep
        ref = plain_run(gen, B, [(reqs[u], firsts[u], Ps[u]) for u in range(U)], a.steps)
        _DS.replay = rep0
        xs = [idss[u] + [firsts[u]] + ref[u][0] for u in range(U)]  # xs[u][p] = user u's token at position p
        Ls = [ref[u][1] for u in range(U)]
        for u in range(U):
            print(f"[f2] plain user {u}: {a.steps} greedy steps from P={Ps[u]}: {ref[u][0][:10]}...", flush=True)
        # ---- restore the slots, build the chain stack
        from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import GROUPS

        gpl = [g for g in range(3) if 1 in GROUPS[g]][0]
        rings = []
        for u in range(U):
            restore(gen, u, reqs[u], Ps[u], idss[u])
            rings.append(PS.ring_rows(gen.ple_store[reqs[u].state[gpl]][1], Ps[u]))  # PLE conv history
        st = gen.state
        from models.autoports.qwen_qwen4_35b_a3b.tt.decode import DecodeStack

        sel_host = torch.zeros(1, 32, dtype=torch.int32)
        sel_t = ttnn.from_torch(sel_host, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        gen.ds.park_arena = True
        gen.ds.park_l1()
        env_old = {k: os.environ.get(k) for k in INVARIANT_ENV}
        os.environ.update(INVARIANT_ENV)
        rings_old = st.ple_rings
        st.ple_rings = rings
        try:
            t1 = time.time()
            C = DecodeStack(mesh, BC, st, cache_dir=gen.cache_dir, layers=range(40), tiny=True, probe=False,
                            head=True, gdn_pos=True, verbose=False, ple_table=gen.ds.ple_table, chain=CH,
                            gdn_sel=sel_t if CH > 1 else None)  # fmt: skip
            print(f"[f2] chain stack (B={BC}, CH={CH}, U={U}) built in {time.time() - t1:.0f} s", flush=True)
        finally:
            st.ple_rings = rings_old
            for k, v in env_old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        PS.set_ring(C.ple_handle.ple, rings, pos=Ps)  # 18-slot chain rings at the prompt ends
        gen._set_bt_rows({u * CH + i: reqs[u].pt[0] for u in range(U) for i in range(CH)})
        g = torch.Generator().manual_seed(a.seed)
        # user u: row 0 writes its home slot u, row i >= 1 slot B + u K + i - 1; cur[u] = its committed slot
        dslot = [[u] + [B + u * a.K + i for i in range(a.K)] for u in range(U)]
        cur = list(range(U))
        pos0 = list(Ps)
        rounds = acc_tot = rows_ok = rows_bad = 0
        hist = [0] * CH
        while all(pos0[u] + CH <= Ps[u] + a.steps for u in range(U)):
            tok, pos, ctx = [0] * 32, [-1] * 32, [(GC.EOS_CTX, GC.EOS_CTX)] * 32
            sel_host.zero_()
            inps = []
            for u in range(U):
                x = xs[u]
                inp = [x[pos0[u]]]
                for i in range(1, CH):
                    d = x[pos0[u] + i]
                    if float(torch.rand(1, generator=g)) < a.p_wrong:
                        d = (d + 1 + int(torch.randint(1000, (1,), generator=g))) % 248000  # a wrong draft
                    inp.append(d)
                nv = CH - 1
                if float(torch.rand(1, generator=g)) < a.p_short:
                    nv = int(torch.randint(CH - 1, (1,), generator=g))  # 0 .. K - 1 valid drafts
                if a.probe_solo and pos0[u] in a.probe_pos:
                    nv = 0
                inp = inp[: nv + 1]
                inps.append(inp)
                for i in range(nv + 1):
                    r_, p = u * CH + i, pos0[u] + i
                    tok[r_], pos[r_] = inp[i], p
                    prev = [x[q] if q < pos0[u] else inp[q - pos0[u]] for q in (p - 2, p - 1)]
                    ctx[r_] = (prev[0], prev[1])
                    sel_host[0, r_] = (cur[u] if i == 0 else 0) | (dslot[u][i] << 16)
            junk = B + U * a.K  # idle padding rows (--pad-B) read / write a GDN slot nobody owns
            for r_ in range(U * CH, BC):
                sel_host[0, r_] = junk | (junk << 16)
            rows = HS.DecodeState.rows(tok, [q & 0xFFFFFFFF for q in pos], ctx, [0] * 32, [0.0] * 32, [1] * 32,
                                       [1.0] * 32)  # fmt: skip
            st.decode.set(rows)
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(sel_host, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), sel_t)  # fmt: skip
            C.set_input(tok[:BC], gen.embed)
            pp = [i for i in range(CH) if pos[i] in probes_p]
            if pp:
                if a.probe_state is not None:
                    ttnn.synchronize_device(mesh)
                    sc_ = snap_state(st, a.probe_state)
                    for i in pp:
                        if pos[i] in snaps_p:
                            snap_cmp(
                                f"round {rounds} before pos {pos[i]} (row {i}; chain row 0 at {pos[0]})",
                                snaps_p[pos[i]],
                                sc_,
                            )
                pc = probe_run(C, list(range(CH)))
                for i in pp:
                    probe_cmp(
                        f"round {rounds} pos {pos[i]} row {i} (draft ok {inps[0][i] == xs[0][pos[i]] if i < len(inps[0]) else None})",
                        probes_p[pos[i]],
                        pc,
                        0,
                        i,
                    )
            else:
                C.run()
            ttnn.synchronize_device(mesh)
            lgc = torch.cat([HS.read_logits(C.head.hd, BC, c)[:BC] for c in range(4)], 1)
            if rounds == 0:  # debug: the head's own sampled tokens (state rows) vs the host argmax of the read logits
                dr = st.decode.get(0)
                print(f"[f2] round 0 device S_TOK {[int(v) for v in dr[:BC, HS.S_TOK]]} host argmax "
                      f"{[int(v) for v in lgc.argmax(-1)]} non-finite per row "
                      f"{[int((~torch.isfinite(lgc[r_])).sum()) for r_ in range(BC)]}", flush=True)  # fmt: skip
            accs = []
            for u in range(U):
                inp, lu = inps[u], lgc[u * CH : u * CH + CH]
                acc = 0  # greedy acceptance
                for i in range(1, len(inp)):
                    if int(lu[i - 1].argmax()) == inp[i]:
                        acc += 1
                    else:
                        break
                for i in range(acc + 1):
                    rf = Ls[u][pos0[u] + i - Ps[u]]
                    if torch.equal(bits(lu[i][: rf.numel()]), bits(rf)):
                        rows_ok += 1
                    else:
                        rows_bad += 1
                        ok = False
                        d = (lu[i][: rf.numel()] - rf).abs().max().item()
                        print(f"[f2] MISMATCH round {rounds} user {u} pos {pos0[u] + i}: max|d| {d:.4g} (argmax "
                              f"chain {int(lu[i].argmax())} plain {int(rf.argmax())})", flush=True)  # fmt: skip
                accs.append(acc)
                hist[acc] += 1
                cur[u] = dslot[u][acc]
                pos0[u] += acc + 1
                acc_tot += acc
            print(f"[f2] round {rounds}: accepted per user {accs}", flush=True)
            rounds += 1
        print(f"[f2] accepted-length histogram {hist}")
        print(f"[f2] {rounds} rounds, {acc_tot} drafts accepted, rows bitwise equal {rows_ok}, differing {rows_bad}")
    finally:
        close_mesh(mesh)
    print("ALL PASS" if ok else "SOME FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
