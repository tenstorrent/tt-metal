# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""F3a (STATUS.md ladder): the generator's verify path (tt/spec_gen.py) driven like the vLLM TT plugin drives it.

U users (slots 0..U-1) are prefilled with real ids (--seq jsons, P_u = --prompt-len + 8 u). The plain reference is
--steps greedy steps on the plain stack. The slots are then restored to the post-prompt state and decoded through
Qwen4Generator.spec.verify calls:
  - tokens / start_pos [U, 1 + K]: column 0 = the committed token, then the drafts.
  - Drafts: the true next tokens, or a wrong one (--p-wrong). A user sometimes gets fewer drafts (--p-short).
  - Some steps have no drafts at all (--p-plain): they run the plain stack, so the stack switches spec <-> plain on
    the way.
  - The host walks acceptance on the returned ids like the plugin (greedy argmax_ids). The next call carries the bonus
    token, start position + accepted count, and accepted_counts.
Every committed token must equal the plain reference (token identity: with every bucket invariant,
QWEN4_BUCKET_INVARIANT_MIN=1, the chain stacks are bitwise to the plain ones, F2).

Run (serving env + QWEN4_SPEC_K=2 QWEN4_BUCKET_INVARIANT_MIN=1):
  devjob.sh f3a 3600 python -m models.autoports.qwen_qwen4_35b_a3b.tests.test_spec_gen --seq a.json b.json --users 2
"""

import argparse
import json
import time

import torch

from models.autoports.qwen_qwen4_35b_a3b.tests.test_generator_e2e import Alloc, Req, prefill, restore, specs
from models.autoports.qwen_qwen4_35b_a3b.tests.test_spec_stack import plain_run
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, nargs="+")
    ap.add_argument("--users", type=int, default=2)
    ap.add_argument("--prompt-len", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--p-wrong", type=float, default=0.3)
    ap.add_argument("--p-short", type=float, default=0.2)
    ap.add_argument("--p-plain", type=float, default=0.15)
    ap.add_argument("--nvb", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--join", type=int, default=0,
                    help="at verify call J the last user leaves; after --gap calls a new sequence (--seq[U]) is prefilled "
                         "into its slot while the chain stack is resident, and joins (served greedy c2 s16_00)")  # fmt: skip
    ap.add_argument("--gap", type=int, default=2, help="--join: verify calls with the last slot empty")
    ap.add_argument("--max-seq-len", type=int, default=8192, help="generator max_seq_len (served: 1048576)")
    ap.add_argument(
        "--lens", type=int, nargs="+", default=None, help="per-user prompt lengths (else --prompt-len + 8 u)"
    )
    ap.add_argument(
        "--join-len",
        type=int,
        default=0,
        help="--join / --remap: the joiner's prompt length (default " "--prompt-len + 8 U)",
    )
    ap.add_argument("--remap", type=int, default=0,
                    help="U=2, the served s16_00 schedule: at call R row 0's user leaves and vLLM condenses (slot_remap "
                         "[1, 0], one row, no accepted counts); a new sequence is prefilled into the freed slot 1 with "
                         "the chain resident; at call R + 1 slot_remap [1, 0] again (the joiner to row 0, the old user "
                         "back to row 1), no accepted counts")  # fmt: skip
    ap.add_argument("--mtp", action="store_true",
                    help="drafts from the MTP drafter (QWEN4_SPEC=mtp: gen.spec.propose after every walk, as the "
                         "plugin's propose_draft_tokens) instead of the reference with corruptions")  # fmt: skip
    ap.add_argument(
        "--dry", type=int, default=None, help="QWEN4_SPEC_DRY override (draftless steps on the chain stack)"
    )
    ap.add_argument(
        "--narrow",
        action="store_true",
        help="draftless steps as the adapter's narrow decode: no accepted_counts (acceptance from positions)",
    )
    ap.add_argument("--plugin", action="store_true",
                    help="M4b I5 (QWEN4_SPEC_CHAIN=1, --mtp): the plugin runner's order through verify_chained / "
                         "read_ids / propose_linked (submit n + 1, read n, walk, propose n); --p-drain steps drain "
                         "instead, --p-cap chained steps cap the drafts at 1 (the model's host fallback)")  # fmt: skip
    ap.add_argument("--prof", type=int, default=0,
                    help="--plugin: afterwards time every piece of a chained call N times each (pipelined replays, one "
                         "sync; the state is garbage after it: timing only)")  # fmt: skip
    ap.add_argument("--p-drain", type=float, default=0.15)
    ap.add_argument("--p-cap", type=float, default=0.1)
    ap.add_argument(
        "--chain",
        action="store_true",
        help="M4b (QWEN4_SPEC_CHAIN=1, --mtp): call 1 unchained, then every call chained (rows built on "
        "device from the unread previous verify); the snapshot's commits are checked against plain decode",
    )
    a = ap.parse_args()
    U = a.users
    assert not (a.join and a.remap) and (not a.remap or a.users == 2)
    NS = U + (
        1 if (a.join or a.remap) else 0
    )  # sequences: the joiner is sequence U (reference in slot U, served in slot U - 1)
    Ps = [a.prompt_len + 8 * u for u in range(NS)]
    if a.lens:
        assert len(a.lens) == U, a.lens
        Ps[:U] = a.lens
    if NS > U and a.join_len:
        Ps[U] = a.join_len
    idss = []
    for u in range(NS):
        ids = [int(x) for x in json.load(open(a.seq[u % len(a.seq)]))["ids"]][: Ps[u]]
        assert len(ids) == Ps[u]
        idss.append(ids)
    B = 8
    mesh = open_mesh("torus", trace_region_size=256 << 20)
    ok = True
    try:
        t0 = time.time()
        gen = Qwen4Generator(mesh, max_batch_size=B, max_seq_len=a.max_seq_len)
        gen.allocate(specs(a.nvb), lambda e: isinstance(e[0][0], (tuple, list)))
        gen.capture()
        sp = gen.spec
        assert sp is not None, "QWEN4_SPEC_K must be > 0"
        K = sp.K
        if a.dry is not None:
            sp.dry_max = a.dry
        print(f"[f3a] generator ready in {time.time() - t0:.0f} s (buckets {gen.buckets}, spec users {sp.users}, "
              f"K {K})", flush=True)  # fmt: skip
        alloc = Alloc(a.nvb)
        reqs, firsts = [], []
        for u in range(NS):
            r = Req(idss[u] + [0] * (a.steps + 16), alloc, B)
            cuts = list(range(0, Ps[u], GC.VB)) + [Ps[u]]
            lg = None
            for s0, e in zip(cuts[:-1], cuts[1:]):
                lg = prefill(gen, B, r, u, s0, e, final=e == Ps[u])
            reqs.append(r)
            firsts.append(int(lg.argmax()))
        ref = plain_run(gen, B, [(reqs[u], firsts[u], Ps[u]) for u in range(NS)], a.steps)
        xs = [idss[u] + [firsts[u]] + ref[u][0] for u in range(NS)]
        seq = list(range(U))  # row -> sequence
        live = [True] * U
        for u in range(U):
            restore(gen, u, reqs[u], Ps[u], idss[u])
        pt = torch.zeros(U, 64, dtype=torch.int32)
        for u in range(U):
            pt[u] = reqs[u].pt[0]
        g = torch.Generator().manual_seed(a.seed)
        pos0 = list(Ps)
        col0 = list(firsts)
        accn = [1] * U
        hist = [0] * (K + 1)
        mtp_d, mtp_nv = torch.zeros(U, K, dtype=torch.int64), torch.zeros(U, dtype=torch.int64)
        assert not a.mtp or sp.mtp is not None, "--mtp needs QWEN4_SPEC=mtp"
        calls = committed = bad = 0
        t1 = time.time()
        if a.chain:
            assert a.mtp and not (a.join or a.remap), "--chain: with --mtp, no join / remap"
            tokens = torch.zeros(U, K + 1, dtype=torch.int64)
            start = torch.zeros(U, K + 1, dtype=torch.int64)
            for u in range(U):
                tokens[u, 0], start[u] = col0[u], pos0[u] + torch.arange(K + 1)
            sp.verify(tokens, start, pt, None, torch.zeros(U, dtype=torch.int64), torch.tensor(accn),
                      reload_sampling_params=False, reset_sampling_state=False)  # fmt: skip
            calls = 1
            # the chained rows' block-table rows (call 1 had no drafts: it set row s CH only; verify_chained uploads)
            gen._set_bt_rows({u * (K + 1) + i: pt[u] for u in range(U) for i in range(K + 1)})
            while all(pos0[u] + 2 * (K + 1) <= Ps[u] + a.steps for u in range(U)):
                sp.chain_call()
                calls += 1
                res = sp.chain_read()
                for u in range(U):
                    d = res.get(u)
                    if d is None or d["inputs"][0] != col0[u] or d["pos"][0] != pos0[u] + 1:
                        ok = False
                        bad += 1
                        print(f"[f3a] CHAIN STATE call {calls} user {u}: snapshot {d}, host col0 {col0[u]} pos0 "
                              f"{pos0[u]}", flush=True)  # fmt: skip
                        continue
                    c = d["c"]
                    new = d["inputs"][1:c] + [d["draws"][c - 1]]
                    for j, t in enumerate(new):
                        p = pos0[u] + 1 + j
                        committed += 1
                        if t != xs[u][p]:
                            bad += 1
                            ok = False
                            print(f"[f3a] MISMATCH call {calls - 1} user {u} pos {p}: got {t}, plain {xs[u][p]} "
                                  f"(chained, committed {c})", flush=True)  # fmt: skip
                    hist[c - 1] += 1
                    col0[u] = new[-1]
                    pos0[u] += c
                    if calls <= 4:
                        print(f"[f3a] chain call {calls} user {u}: predecessor committed {c} {new}, drafts "
                              f"{d['drafts']} (reference {[xs[u][pos0[u] + 1 + i] for i in range(K)]})", flush=True)  # fmt: skip
                if bad > 8:
                    break
        if a.plugin:
            assert a.mtp and not (a.join or a.remap), "--plugin: with --mtp, no join / remap"
            assert sp.mtp.cd, "--plugin needs QWEN4_SPEC_CHAIN=1 QWEN4_MTP_DEV=1"
            tokens = torch.zeros(U, K + 1, dtype=torch.int64)
            start = torch.zeros(U, K + 1, dtype=torch.int64)
            for u in range(U):
                tokens[u, 0], start[u] = col0[u], pos0[u] + torch.arange(K + 1)
            nv0 = torch.zeros(U, dtype=torch.int64)
            ids0 = sp.verify(tokens, start, pt, None, nv0, torch.tensor(accn), reload_sampling_params=False,
                             reset_sampling_state=False)  # fmt: skip
            sp.note_sync(tokens, start, nv0, ids0)
            V = dict(out=ids0, rows={u: (pos0[u], [col0[u]]) for u in range(U)})
            calls, nchain, ndrain, ncap = 1, 0, 0, 0
            while all(V["rows"][u][0] + 3 * (K + 1) <= Ps[u] + a.steps for u in range(U)) and bad <= 8:
                chain = float(torch.rand(1, generator=g)) >= a.p_drain
                capped = chain and float(torch.rand(1, generator=g)) < a.p_cap
                if chain:  # the runner's placeholders: an accept-all predecessor's positions, the step's draft cap
                    st = torch.stack([V["rows"][u][0] + K + 1 + torch.arange(K + 1) for u in range(U)])
                    nvc = torch.full((U,), 1 if capped else K, dtype=torch.int64)
                    out = sp.verify_chained(torch.full((U, K + 1), -1, dtype=torch.int64), st, pt, None, nvc,
                                            reload_sampling_params=False, reset_sampling_state=False)  # fmt: skip
                    calls += 1
                    nchain += 1
                    ncap += int(capped)
                ids = V["out"] if isinstance(V["out"], torch.Tensor) else sp.read_ids(V["out"])
                cs = {}
                ct = torch.zeros(U, K + 1, dtype=torch.int64)
                cp = torch.full((U, K + 1), -1, dtype=torch.int64)
                for u in range(U):  # the runner's id walk + commit
                    p0, toks = V["rows"][u]
                    c = 1
                    while c < len(toks) and toks[c] == int(ids[u, c - 1]):
                        c += 1
                    for j in range(c):
                        committed += 1
                        if int(ids[u, j]) != xs[u][p0 + 1 + j]:
                            bad += 1
                            ok = False
                            print(f"[f3a] MISMATCH call {calls} user {u} pos {p0 + 1 + j}: got {int(ids[u, j])}, plain "
                                  f"{xs[u][p0 + 1 + j]} (committed {c}, rows {toks})", flush=True)  # fmt: skip
                    cs[u] = c
                    hist[c - 1] += 1
                    ct[u, :c] = ids[u, :c]
                    cp[u, :c] = p0 + 1 + torch.arange(c)
                acc = torch.tensor([cs[u] for u in range(U)])
                linked = sp.link is not None
                d, nvp = (sp.propose_linked if linked else sp.propose)(K, ct, cp, acc)
                if chain != linked:
                    ok = False
                    bad += 1
                    print(f"[f3a] LINK call {calls}: chained {chain}, propose linked {linked}", flush=True)
                rows = {}
                for u in range(U):
                    n = min(int(nvc[u]), int(nvp[u])) if chain else int(nvp[u])
                    rows[u] = (V["rows"][u][0] + cs[u], [int(ids[u, cs[u] - 1])] + [int(x) for x in d[u, :n]])
                if chain:
                    V = dict(out=out, rows=rows)
                else:  # drained: an ordinary verify from the proposal
                    ndrain += 1
                    tokens = torch.full((U, K + 1), -1, dtype=torch.int64)
                    start = torch.full((U, K + 1), -1, dtype=torch.int64)
                    nvs = torch.zeros(U, dtype=torch.int64)
                    for u, (p0, toks) in rows.items():
                        tokens[u, : len(toks)] = torch.tensor(toks)
                        start[u, : len(toks)] = p0 + torch.arange(len(toks))
                        nvs[u] = len(toks) - 1
                    ids2 = sp.verify(tokens, start, pt, None, nvs, acc, reload_sampling_params=False,
                                     reset_sampling_state=False)  # fmt: skip
                    sp.note_sync(tokens, start, nvs, ids2)
                    calls += 1
                    V = dict(out=ids2, rows=rows)
                if calls <= 5:
                    print(f"[f3a] plugin call {calls} chained {chain} capped {capped}: counts {cs}, next rows {rows}",
                          flush=True)  # fmt: skip
            if a.prof:  # M4c: device time of each piece of a chained call (ms per replay, pipelined)
                import ttnn as _tt

                F = sp.mtp.fd[gen.ds.B]
                ds_ = gen.ds
                pieces = [("chain_pre", lambda: F.replay("chain_pre"))]
                for nm, fn in (("seg0", lambda: ds_.replay_seg(0)), ("save_h", lambda: F.replay("save_h")),
                               ("seg1", lambda: ds_.replay_seg(1)), ("fuse_h", lambda: F.replay("fuse_h")),
                               ("seg3", lambda: ds_.replay_seg(3)), ("save_s1", lambda: F.replay("save_s1")),
                               ("seg4", lambda: ds_.replay_seg(4))):  # fmt: skip
                    pieces.append((nm, fn))
                cd_ = sp.mtp.cd[ds_.B]
                pieces += [
                    ("seg2", lambda: ds_.replay_seg(2)),
                    ("whole", lambda: sp.chain_call()),
                    ("eager_run_a", cd_.run_a),
                    ("eager_run_b", cd_.run_b),
                    ("eager_embed", cd_.embed),
                    ("eager_fuse_s1_chain", lambda: F.fuse("s1", chain=True)),
                ]  # eager last (allocates)
                prof = {}
                for nm, fn in pieces:
                    fn()
                    _tt.synchronize_device(gen.mesh)
                    t0 = time.time()
                    for _ in range(a.prof):
                        fn()
                    _tt.synchronize_device(gen.mesh)
                    prof[nm] = round((time.time() - t0) / a.prof * 1e3, 3)
                prof["sum_traced"] = round(sum(v for k, v in prof.items() if k in ("chain_pre", "seg0", "save_h", "seg1",
                                                                                  "fuse_h", "seg3", "save_s1", "seg4")), 3)  # fmt: skip
                print(f"[f3a] PROF U={U} ms per replay: {prof}", flush=True)
            print(f"[f3a] plugin order: {calls} calls, {nchain} chained ({ncap} capped), {ndrain} drained; timing "
                  f"{ {k: v for k, v in sp.timing.items() if k.startswith('chain')} }", flush=True)  # fmt: skip
        while not (a.chain or a.plugin) and all(pos0[u] + K + 1 <= Ps[seq[u]] + a.steps for u in range(U) if live[u]):
            nb, remap_now, acc_none = U, None, False

            def swap01():
                for lst in (seq, pos0, col0, accn, live):
                    lst[0], lst[1] = lst[1], lst[0]
                for t_ in (mtp_d, mtp_nv, pt):
                    t_[[0, 1]] = t_[[1, 0]]

            if a.remap and calls == a.remap:  # row 0's user leaves; row 1's user -> row 0 (one row)
                live[0] = False
                swap01()
                nb, remap_now, acc_none = 1, [1, 0] + list(range(2, B)), True
                print(f"[f3a] call {calls}: row 0 leaves, slot_remap [1, 0] with 1 row", flush=True)
            if a.remap and calls == a.remap + 1:  # joiner prefilled into slot 1, then swapped to row 0
                J = U
                r = Req(idss[J] + [0] * (a.steps + 16), alloc, B)
                cuts = list(range(0, Ps[J], GC.VB)) + [Ps[J]]
                for s0, e in zip(cuts[:-1], cuts[1:]):
                    lg = prefill(gen, B, r, 1, s0, e, final=e == Ps[J])
                fj = int(lg.argmax())
                assert fj == firsts[J], "joiner's first token differs from the reference prefill"
                seq[1], live[1], pos0[1], col0[1], accn[1] = J, True, Ps[J], fj, 1
                mtp_nv[1] = 0
                pt[1] = r.pt[0]
                swap01()
                nb, remap_now, acc_none = 2, [1, 0] + list(range(2, B)), True
                print(f"[f3a] call {calls}: sequence {J} prefilled into slot 1 (spec resident {sp.res}), slot_remap "
                      f"[1, 0] with 2 rows", flush=True)  # fmt: skip
            if a.join and calls == a.join:  # the last user leaves (vLLM frees the slot)
                live[U - 1] = False  # (served: nothing is called on a finish; the join's prefill calls spec.admitted)
                print(f"[f3a] call {calls}: user {U - 1} leaves", flush=True)
            if a.join and calls == a.join + a.gap:  # a new request is prefilled into the freed slot, then joins
                J = U
                r = Req(idss[J] + [0] * (a.steps + 16), alloc, B)
                cuts = list(range(0, Ps[J], GC.VB)) + [Ps[J]]
                for s0, e in zip(cuts[:-1], cuts[1:]):
                    lg = prefill(gen, B, r, U - 1, s0, e, final=e == Ps[J])
                fj = int(lg.argmax())
                print(f"[f3a] call {calls}: sequence {J} prefilled into slot {U - 1} (spec resident {sp.res}); first "
                      f"{fj} (reference {firsts[J]})", flush=True)  # fmt: skip
                assert fj == firsts[J], "joiner's first token differs from the reference prefill"
                seq[U - 1], live[U - 1] = J, True
                pos0[U - 1], col0[U - 1], accn[U - 1] = Ps[J], fj, 1
                mtp_nv[U - 1] = 0
                pt[U - 1] = r.pt[0]
            plain = float(torch.rand(1, generator=g)) < a.p_plain
            tokens = torch.full((U, K + 1), -1, dtype=torch.int64)
            start = torch.full((U, K + 1), -1, dtype=torch.int64)
            nv = torch.zeros(U, dtype=torch.int64)
            for u in range(U):
                if not live[u]:
                    continue
                n = 0 if plain else K
                if not plain and float(torch.rand(1, generator=g)) < a.p_short:
                    n = int(torch.randint(K, (1,), generator=g))
                if a.mtp:
                    n = 0 if plain else int(mtp_nv[u])
                nv[u] = n
                tokens[u, 0], start[u, 0] = col0[u], pos0[u]
                for i in range(1, n + 1):
                    d = xs[seq[u]][pos0[u] + i]
                    if a.mtp:
                        d = int(mtp_d[u, i - 1])
                    elif float(torch.rand(1, generator=g)) < a.p_wrong:
                        d = (d + 1 + int(torch.randint(1000, (1,), generator=g))) % 248000
                    tokens[u, i], start[u, i] = d, pos0[u] + i
            if plain and a.narrow:  # tt/generator_vllm.py decode_forward, ordinary decode on the chain stack
                for u in range(U):
                    tokens[u, 1:], start[u, 1:] = tokens[u, 0], pos0[u] + torch.arange(1, K + 1)
            no_acc = (plain and a.narrow) or acc_none
            ids = sp.verify(tokens[:nb], start[:nb], pt[:nb], None, nv[:nb],
                            None if no_acc else torch.tensor(accn[:nb]), reload_sampling_params=False,
                            reset_sampling_state=False,
                            slot_remap=None if remap_now is None else torch.tensor(remap_now, dtype=torch.int32))  # fmt: skip
            calls += 1
            cblk = torch.zeros(U, K + 1, dtype=torch.int64)
            cpos = torch.zeros(U, K + 1, dtype=torch.int64)
            for u in range(U):
                if not live[u]:
                    continue
                n = int(nv[u])
                acc = 0
                while acc < n and int(ids[u, acc]) == int(tokens[u, acc + 1]):
                    acc += 1
                hist[acc] += 1
                new = [int(tokens[u, i]) for i in range(1, acc + 1)] + [int(ids[u, acc])]
                for j, t in enumerate(new):
                    p = pos0[u] + 1 + j
                    committed += 1
                    if t != xs[seq[u]][p]:
                        bad += 1
                        ok = False
                        print(f"[f3a] MISMATCH call {calls} user {u} (seq {seq[u]}) pos {p}: got {t}, plain {xs[seq[u]][p]} "
                              f"({'plain' if plain else 'verify'} step, nv {n}, accepted {acc})", flush=True)  # fmt: skip
                for j, t in enumerate(new):
                    cblk[u, j], cpos[u, j] = t, pos0[u] + 1 + j
                col0[u] = new[-1]
                pos0[u] += acc + 1
                accn[u] = acc + 1
            if a.mtp:  # the plugin's propose_draft_tokens after the commit
                d_, nv_ = sp.propose(K, cblk[:nb], cpos[:nb], torch.tensor(accn[:nb]))
                mtp_d, mtp_nv = torch.zeros(U, K, dtype=torch.int64), torch.zeros(U, dtype=torch.int64)
                mtp_d[:nb], mtp_nv[:nb] = d_.to(torch.int64)[:nb], nv_.to(torch.int64)[:nb]
                if calls <= 3:
                    print(f"[f3a] mtp drafts after call {calls}: {mtp_d.tolist()} nv {mtp_nv.tolist()} (reference "
                          f"{[[xs[u][pos0[u] + 1 + i] for i in range(K)] for u in range(U)]})", flush=True)  # fmt: skip
            if bad > 8:
                break
        dt = time.time() - t1
        print(f"[f3a] {calls} calls, {committed} tokens committed, {bad} differ from plain decode; accepted-draft "
              f"histogram {hist}; {committed / dt:.1f} tok/s (host-driven, incl. checks)", flush=True)  # fmt: skip
        print(f"[f3a] spec timing {sp.timing}", flush=True)
        if sp.mtp is not None:
            print(f"[f3a] mtp timing {sp.mtp.timing}; tokens per verify call per user {committed / max(calls * U, 1):.3f}",
                  flush=True)  # fmt: skip
    finally:
        close_mesh(mesh)
    print("ALL PASS" if ok else "SOME FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
