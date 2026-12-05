# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP2 S2 / G1 / G3: the MTP k=1 verify round (ttnn/mtp_rows.py ``MtpModel``) on ONE chip, real converter weights, existing kernels only.

  shift   RowShift (exact 0/1 matmuls) on the carrier shapes [1,1,32,3136] and [1,4,32,2048] vs torch.
  rows    one round [x, d] at position P vs two plain steps (x at P, d at P+1): R rows, GDN state after the round (== after plain step 2) and after the
          rollback (== after plain step 1), the y0 / y1 argmax rows; both for d == the true next token and a wrong d (accept / reject).
  g1      ``generate_mtp`` (prefill + rounds, forced accept / reject patterns, then the model's own drafts) vs plain ``generate`` of the SAME build.
  g3      the traced round: replay-only microseconds per round (all stages back to back) and of the rollback copies.

    chips.sh run b5-model -- python run_mtp_round.py rows --layers 4 --live 4

Slice mode: identity all-reduce (one chip's partial stands in for the reduced one: deterministic, not meaningful), ``SliceGatherHooks`` for the token row.
"""

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"
ACC = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc")


def _term(*_):
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _term)

import torch  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_rows import MtpModel, RowShift  # noqa: E402


def emit(**kw):
    print(json.dumps(kw), flush=True)


def build(mesh, a, **opt_kw):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3

    gdn_p3.configure()
    opts = M.ModelOptions(
        context=a.context,
        live=a.live,
        split_trace=not a.fused_trace,
        ple_mode="mmap",
        **opt_kw,
    )
    t0 = time.time()
    m = MtpModel(
        mesh,
        CFG,
        a.root,
        chip=a.chip,
        layer_ids=(
            [int(i) for i in a.layer_ids.split(",") if i != ""] if a.layer_ids is not None else list(range(a.layers))
        ),
        options=opts,
        hooks=M.SliceGatherHooks(a.chip),
    )
    emit(ev="built", layers=a.layers, live=a.live, secs=round(time.time() - t0, 1))
    return m


def prompts_for(a, n):
    g = torch.Generator().manual_seed(a.seed)
    return torch.randint(0, CFG.vocab_size, (n, a.prompt_len), generator=g).tolist()


# ------------------------------------------------------------------------------------------------------------------------ shift
def run_shift(mesh, a):
    B = a.live
    sh = RowShift(mesh, B)
    ok = True
    for shape in ((1, 1, 32, 3136), (1, 4, 32, 2048)):
        x = torch.randn(shape).bfloat16()
        t = ttnn.from_torch(
            x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        up, dn = ttnn.to_torch(sh.up(t)), ttnn.to_torch(sh.down(t))
        ref_up, ref_dn = torch.zeros_like(x), torch.zeros_like(x)
        ref_up[..., :B, :] = x[..., B : 2 * B, :]
        ref_dn[..., B : 2 * B, :] = x[..., :B, :]
        e_up, e_dn = int((up != ref_up).sum()), int((dn != ref_dn).sum())
        ok &= e_up == 0 and e_dn == 0
        emit(ev="shift", shape=list(shape), up_mismatch=e_up, down_mismatch=e_dn)
    emit(ev="shift_done", ok=bool(ok))


# ------------------------------------------------------------------------------------------------------------------------ rows
def snap_states(m):
    return [layer.mix.state_host().clone() for layer in m.layers if layer.kind == "gdn"]


def max_diff(a, b):
    return float((a.float() - b.float()).abs().max())


def run_rows(mesh, a):
    B = a.live
    m = build(mesh, a, use_trace=False)
    P0, nP = a.prompt_len, 4  # four consecutive start positions: every pos mod 4 (GDN ring phase, QSA block edge)
    pr = torch.as_tensor(prompts_for(argparse.Namespace(seed=a.seed, prompt_len=P0 + nP), B), dtype=torch.int64)
    users = m.opts.users
    host = m.parts.ple_host

    def pad(t):
        out = torch.zeros(users, dtype=torch.int64)
        out[:B] = t
        return out

    def prefill(P, x):
        """P plain prompt steps + the MTP draft slots 0..P-1 (slot P-1 takes ``x`` as its next token); plain mode."""
        m.set_mode(False)
        m.reset_state()
        for t in range(P):
            m.step(pad(pr[:, t]), t)
            m._draft_slot(pad(pr[:, t + 1] if t + 1 < P else x), t)

    def chain(P, x, toks):
        """Plain reference: P prompt steps (+ MTP slots 0..P-1, slot P-1 takes x), then the tokens ``toks`` one plain step each at P, P+1, ...
        with the MTP draft slot after every step.  Per step: R rows, main token, draft R rows, draft id, GDN states."""
        prefill(P, x)
        out = []
        for k, tok in enumerate(toks):
            r = m.step(pad(tok), P + k)
            R = ttnn.to_torch(m.R_head).float()[0, :, :B]
            S = snap_states(m)
            m._draft_slot(pad(r.tokens[:B]), P + k)
            out.append(
                dict(R=R, y=r.tokens[:B].clone(), S=S, dR=ttnn.to_torch(m.draft.R_out).float()[0, :, :B],
                     d=m.draft.read_draft()[:B].clone())  # fmt: skip
            )
        return out

    def check(res, tag, ro, ref_x, ref_d):
        full = ttnn.to_torch(m.R_head).float()[0]
        dfull = ttnn.to_torch(m.draft.R_out).float()[0]
        res[f"{tag}R_x"] = max_diff(full[:, :B], ref_x["R"])
        res[f"{tag}R_d"] = max_diff(full[:, B : 2 * B], ref_d["R"])
        res[f"{tag}draftR_x"] = max_diff(dfull[:, :B], ref_x["dR"])
        res[f"{tag}draftR_d"] = max_diff(dfull[:, B : 2 * B], ref_d["dR"])
        res[f"{tag}tok_draft_eq"] = bool(
            (ro.y0 == ref_x["y"]).all() and (ro.y1 == ref_d["y"]).all()
            and (ro.d0 == ref_x["d"]).all() and (ro.d1 == ref_d["d"]).all()
        )  # fmt: skip

    for P in range(P0, P0 + nP):
        for case in ("accept", "reject"):
            x = pr[:, P - 1].roll(1)  # any valid ids (position P)
            y0 = chain(P, x, [x])[0]["y"]
            d = y0.clone() if case == "accept" else (y0 + 1) % CFG.vocab_size
            c1 = chain(P, x, [x, d])
            prefill(P, x)
            m.set_mode(True)
            ro, ctx_after = m.round(x, d, P)
            res = dict(ev="rows", pos=P, case=case, live=B, layers=a.layers)
            check(res, "r1_", ro, c1[0], c1[1])
            res["state_S2_maxdiff"] = max(max_diff(s, t) for s, t in zip(snap_states(m), c1[1]["S"]))
            acc = bool((ro.y0 == d).all())
            adv = 2 if acc else 1
            res["acc_all"] = acc
            if not acc:
                m.rollback(P)
                res["state_rollback_S1_maxdiff"] = max(max_diff(s, t) for s, t in zip(snap_states(m), c1[0]["S"]))
            # second round from the advanced / rolled-back state with the model's own token and draft: checks the MTP KV and every carried state
            xn, dn = (ro.y1, ro.d1) if acc else (ro.y0, ro.d0)
            c2 = chain(P, x, [x, d, xn, dn] if acc else [x, xn, dn])
            prefill(P, x)
            m.set_mode(True)
            _, ctx1 = m.round(x, d, P)
            if (
                not acc and a.mutate != "rollback"
            ):  # mutation sanity: without the rollback the second round must NOT match
                m.rollback(P)
            host.contexts[:B] = ctx1[:, adv]
            ro2, _ = m.round(xn, dn, P + adv)
            check(res, "r2_", ro2, c2[adv], c2[adv + 1])
            emit(**res)


# ------------------------------------------------------------------------------------------------------------------------ g1
def batch_prompts(a, batch):
    """First B users x ``--prompt-len`` tokens of an accuracy batch (``acc/tokens[_<batch>].pt``); ``random`` = seeded random ids."""
    if batch == "random":
        return prompts_for(a, a.live)
    f = ACC / ("tokens.pt" if batch == "main" else f"tokens_{batch}.pt")
    return torch.load(f)[: a.live, : a.prompt_len].tolist()


def run_g1(mesh, a):
    B = a.live
    m = build(mesh, a, use_trace=False)
    res_all = {}
    for batch in a.batches.split(","):
        prompts = batch_prompts(a, batch)
        t0 = time.time()
        ref = m.generate(prompts, a.new_tokens).tokens
        emit(ev="plain_done", batch=batch, secs=round(time.time() - t0, 1), tokens=[r[:8] for r in ref[:2]])
        # forced patterns first (accept / reject / partial accept with the true next token as the draft), then the model's own drafts
        pats = [lambda u: True, lambda u: u != 0, lambda u: False, lambda u: True]

        def hook(rnd, emitted, d):
            k = pats[rnd % len(pats)]
            out = d.clone()
            for u in range(len(emitted)):
                nxt = ref[u][len(emitted[u])] if len(emitted[u]) < len(ref[u]) else 0
                out[u] = nxt if k(u) else (nxt + 1) % CFG.vocab_size
            return out

        for name, h in (("forced", hook), ("own", None)):
            t0 = time.time()
            res = m.generate_mtp(prompts, a.new_tokens, draft_hook=h)
            same = [res.tokens[u] == ref[u] for u in range(B)]
            adv = [r["advance"] for r in res.rounds]
            acc_user = [sum(r["acc"][u] for r in res.rounds) / len(res.rounds) for u in range(B)]
            row = dict(ev="g1", batch=batch, drafts=name, equal=bool(all(same)), per_user_equal=same, rounds=len(adv),
                       advance2=adv.count(2), tokens_per_round=round(sum(adv) / len(adv), 3),
                       draft_acceptance_per_user=[round(x, 3) for x in acc_user], secs=round(time.time() - t0, 1))  # fmt: skip
            res_all[f"{batch}/{name}"] = row
            emit(**row)
            if not all(same):
                u = same.index(False)
                k = next(i for i, (p, q) in enumerate(zip(res.tokens[u], ref[u])) if p != q)
                emit(
                    ev="g1_first_diff",
                    user=u,
                    index=k,
                    mtp=res.tokens[u][max(0, k - 2) : k + 3],
                    plain=ref[u][max(0, k - 2) : k + 3],
                )
    emit(ev="g1_done", all_equal=all(r["equal"] for r in res_all.values()))


# ------------------------------------------------------------------------------------------------------------------------ g3
def run_g3(mesh, a):
    """The traced round: eager prefill, then rounds at ``--warm`` consecutive positions (first call of each variant = eager + capture, second = replay),
    replay-only microseconds of every stage back to back, the GDN rollback trace, and the wall of a host-driven round loop.
    """
    B = a.live
    m = build(mesh, a, use_trace=True)
    pr = torch.as_tensor(prompts_for(a, B), dtype=torch.int64)
    P, users = a.prompt_len, m.opts.users
    m.opts.use_trace = False  # prefill eager (no plain trace is captured)
    m.set_mode(False)
    m.reset_state()
    for t in range(P):
        tok = torch.zeros(users, dtype=torch.int64)
        tok[:B] = pr[:, t]
        m.step(tok, t)
    m.opts.use_trace = True
    plain = None
    if a.plain:  # the plain step of the same build, same positions (variants captured on the second pass)
        for _ in range(2):
            for k in range(a.warm):
                tok = torch.zeros(users, dtype=torch.int64)
                tok[:B] = pr[:, k]
                m.step(tok, P + k)
        plain = {P + k: m.replay_only_us(P + k, reps=a.reps, windows=a.windows) for k in range(a.warm)}
        m.reset_state()
        m.opts.use_trace = False
        for t in range(P):
            tok = torch.zeros(users, dtype=torch.int64)
            tok[:B] = pr[:, t]
            m.step(tok, t)
        m.opts.use_trace = True
    m.set_mode(True)
    x, d = pr[:, -1].clone(), pr[:, -2].clone()
    t0 = time.time()
    for _ in range(2):
        for k in range(a.warm):
            m.round(x, d, P + k)
    emit(ev="g3_captured", secs=round(time.time() - t0, 1), variants=len(m._traces))
    out = {}
    for k in range(a.warm):
        out[P + k] = m.replay_only_us(P + k, reps=a.reps, windows=a.windows)
    m.rollback(P)  # eager once, then the capture
    m.rollback(P)
    rb = m.rollback_us()
    walls = []
    for k in range(a.rounds):
        walls.append(m.round(x, d, P + k % a.warm)[0].wall_s)
    walls.sort()
    emit(ev="g3", live=B, layers=a.layers, layer_ids=a.layer_ids, plain=plain, chip=a.chip, rows=2 * B, replay=out, rollback_us=round(rb, 1),
         round_wall_median_ms=round(walls[len(walls) // 2] * 1e3, 3), round_wall_min_ms=round(walls[0] * 1e3, 3))  # fmt: skip
    m.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["shift", "rows", "g1", "g3"])
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--layer-ids", default=None, help="comma list overriding --layers (empty = embedding + head only)")
    ap.add_argument("--plain", action="store_true", help="g3: also time the plain step of the same build (replay-only)")
    ap.add_argument("--live", type=int, default=4)
    ap.add_argument("--chip", type=int, default=0)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--prompt-len", type=int, default=8)
    ap.add_argument("--new-tokens", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--fused-trace", action="store_true")
    ap.add_argument("--batches", default="random", help="g1: random | main | docs0 .. docs7 (comma list)")
    ap.add_argument("--mutate", choices=["none", "rollback"], default="none")
    ap.add_argument("--trace-mb", type=int, default=512)
    ap.add_argument("--l1-small", type=int, default=0)
    ap.add_argument("--warm", type=int, default=3, help="g3: positions whose variants are captured / timed")
    ap.add_argument("--rounds", type=int, default=30, help="g3: host-driven rounds for the wall figure")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--windows", type=int, default=5)
    a = ap.parse_args()
    torch.set_num_threads(1)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=a.trace_mb << 20, l1_small_size=a.l1_small)
    try:
        {"shift": run_shift, "rows": run_rows, "g1": run_g1, "g3": run_g3}[a.mode](mesh, a)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
