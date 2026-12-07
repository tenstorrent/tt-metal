# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP2b gates (ttnn/mtp_v2.py ``MtpV2Model``: MTP k=1 with PER-USER advance) on ONE chip slice, real converter weights, existing kernels only.

  plain   plain greedy tokens of the same build (``Qwen4Model.generate``; QSA pair users = ``--pair-users``) -> ``--out`` json (the reference of g1).
  g1      G1': ``generate_mtp`` vs the plain tokens, EVERY user: forced drafts (each user independently correct / wrong every round, seeded) then the model's own drafts;
          ``--mutate {gdn,ple,qsa}``: a wrong per-lane ring role / PLE slot / QSA position must FAIL the gate.
  g3      G3': traced round: replay-only microseconds of the round (A | P | B) and of the commit trace, wall per round.

    chips.sh run b5-model -- python run_mtp_v2.py plain --live 4 --layers 40 --out ref_B4.json
    chips.sh run b5-model -- python run_mtp_v2.py g1 --live 4 --layers 40 --ref ref_B4.json
"""

import argparse
import faulthandler
import json
import os
import signal
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = "/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1"
ACC = Path("/home/ttuser/ssinghal/qwen4_program/b5/b5-model/acc")


def _term(*_):
    raise SystemExit(143)


signal.signal(signal.SIGTERM, _term)
faulthandler.register(
    signal.SIGTERM, all_threads=True, chain=True
)  # a window step killed by its timeout dumps every thread's Python stack into the log first (where it was stuck)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from cells_util import ref_rows  # noqa: E402

import ttnn  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import MtpV2Model  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_vk import MtpVkModel  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.phase_log import phase  # noqa: E402


def emit(**kw):
    print(json.dumps(kw), flush=True)


def build(mesh, a, lanes: bool, **opt_kw):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3

    gdn_p3.configure()
    opts = M.ModelOptions(
        context=a.context, live=a.live, split_trace=True, ple_mode="mmap", mtp_lanes=lanes,
        mtp_pair_users=a.pair_users or None, mtp_k=a.k, **opt_kw,
    )  # fmt: skip
    ids = [int(i) for i in a.layer_ids.split(",") if i != ""] if a.layer_ids is not None else list(range(a.layers))
    t0 = time.time()
    phase("construct_start", lanes=lanes, layers=len(ids), live=a.live)
    cls = (MtpV2Model if a.k == 1 else MtpVkModel) if lanes else M.Qwen4Model
    m = cls(mesh, CFG, a.root, chip=a.chip, layer_ids=ids, options=opts, hooks=M.SliceGatherHooks(a.chip))
    phase("construct_done")
    emit(
        ev="built",
        lanes=lanes,
        layers=len(ids),
        live=a.live,
        pair_users=m.opts.mtp_pair_users,
        secs=round(time.time() - t0, 1),
    )
    return m


GSM = Path("/home/ttuser/ssinghal/qwen4_program/b6/gsm8k")


def gsm_group(variant: str, g: int, B: int):
    """WP4: the GSM8K QUESTIONS as prompts.  The 96 examples of the b6 batches ordered by question length; group ``g`` = the ``B`` users ``[g B, (g + 1) B)`` of that order (a narrow
    length window), every prompt cut to the group's longest question (the shorter ones carry the first tokens of their reference solution as a forced prefix, <= ~10 tokens).
    Returns [B, L] token lists."""
    toks = torch.cat([torch.load(GSM / f"tokens_{variant}{i}.pt") for i in range(3)])
    plen = torch.cat([torch.as_tensor(torch.load(GSM / f"meta_{variant}{i}.pt")) for i in range(3)])
    order = torch.argsort(plen, stable=True)[g * B : (g + 1) * B]
    return toks[order, : int(plen[order].max())].tolist()


def batch_prompts(a, batch):
    ps = _batch_prompts(a, batch)
    if getattr(
        a, "dup_prompt", False
    ):  # --dup-prompt: every user gets prompt 0 (B = 2 dup prompt = the B = 1 cost proxy: same experts, same SPMD programs)
        ps = [ps[0]] * a.live
    return ps


def _batch_prompts(a, batch):
    if batch == "random":
        g = torch.Generator().manual_seed(a.seed)
        return torch.randint(0, CFG.vocab_size, (a.live, a.prompt_len), generator=g).tolist()
    if batch.startswith("gsm"):  # gsm0 / gsm1 / gsm2: group index of the clean variant (gsm8kclean)
        return gsm_group("gsm8kclean", int(batch[3:]), a.live)
    f = ACC / ("tokens.pt" if batch == "main" else f"tokens_{batch}.pt")
    return torch.load(f)[: a.live, : a.prompt_len].tolist()


def run_plain(mesh, a, builder=None):
    m = builder(False) if builder else build(mesh, a, lanes=False, use_trace=False)
    out = {}
    for batch in a.batches.split(","):
        t0 = time.time()
        out[batch] = m.generate(batch_prompts(a, batch), a.new_tokens + a.margin).tokens
        emit(ev="plain_done", batch=batch, secs=round(time.time() - t0, 1), tokens=[r[:6] for r in out[batch][:2]])
    json.dump(
        dict(
            live=a.live,
            layers=a.layers,
            new_tokens=a.new_tokens,
            prompt_len=a.prompt_len,
            pair_users=a.pair_users,
            tokens=out,
        ),
        open(a.out, "w"),
    )
    m.close()


def spreads(rounds, B):
    """How far the users diverge: max position spread, rounds where the users sit in different GDN phases (pos mod 4) / PLE phases (mod 9) / QSA blocks (pos // 4)."""
    sp = [max(r["pos"]) - min(r["pos"]) for r in rounds]
    div = lambda f: sum(len({f(p) for p in r["pos"]}) > 1 for r in rounds)  # noqa: E731
    return dict(max_spread=max(sp), rounds_divergent=sum(s > 0 for s in sp), gdn_phase_mixed=div(lambda p: p % 4), ple_phase_mixed=div(lambda p: p % 9), qsa_block_mixed=div(lambda p: p // 4))  # fmt: skip


def run_g1(mesh, a, builder=None):
    B = a.live
    ref_all = json.load(open(a.ref))
    canary = getattr(
        a, "canary", False
    )  # audit-2 F2 diagnostic (report only): the tracker counts per cell, the L1 canary runs after it
    if canary:
        import v2_diag

        tr = v2_diag.tracker()
        if tr is not None:
            tr.cur = f"g1_B{B}"
    m = builder(True) if builder else build(mesh, a, lanes=True, use_trace=a.trace)
    armed = (
        v2_diag.arm(mesh) if canary and a.trace else None
    )  # the informative canary: after the build, BEFORE the first capture (generate_mtp)
    if a.mutate == "ple":
        m.ple_lane.slot_offset = 1
    elif a.mutate == "qsa":
        m.lane_mutation = a.qsa_offset
    elif a.mutate == "gdn":
        m.v2.mutate_ring = True
    res_all = {}
    for batch in a.batches.split(","):
        prompts = batch_prompts(a, batch)
        ref = ref_all["tokens"][batch]
        naive = None
        if ref_all.get(
            "pair_dup"
        ):  # ring: rows u (pair 0) and 16 + u (pair 1) carry prompt u; V2 user u sits on pair u // (B / 2)
            h = m.h  # users per pair (B // 2, or the explicit pair_users of B = 1 / odd B)
            dup = getattr(a, "dup_prompt", False)
            naive, ref = ref[:B], [ref[r] for r in ref_rows(B, h, dup)]
            if dup:
                naive = [naive[0]] * B
        for name, p_ok in (("forced", a.p_correct), ("forced_lo", 0.25), ("forced_hi", 0.9), ("own", None)):
            rng = np.random.default_rng(a.seed + len(name))

            def hook(
                rnd, emitted, d, rng=rng, p_ok=p_ok
            ):  # every user independently correct (p_ok) or wrong in every round
                out = d.clone()
                for u in range(B):
                    if a.k > 1:  # k drafts: each independently right (the plain stream after x) or wrong
                        for j in range(a.k):
                            i = len(emitted[u]) + j
                            nxt = ref[u][i] if i < len(ref[u]) else 0
                            out[u, j] = nxt if rng.random() < p_ok else (nxt + 1) % CFG.vocab_size
                        continue
                    nxt = ref[u][len(emitted[u])] if len(emitted[u]) < len(ref[u]) else 0
                    out[u] = nxt if rng.random() < p_ok else (nxt + 1) % CFG.vocab_size
                return out

            t0 = time.time()
            res = m.generate_mtp(prompts, a.new_tokens, draft_hook=None if p_ok is None else hook)
            same = [
                res.tokens[u] == ref[u][: a.new_tokens] for u in range(B)
            ]  # (the reference is longer: users that run ahead consult it)
            n = len(res.rounds)
            acc = np.array([r["acc"] for r in res.rounds])
            if (
                naive is not None
            ):  # informational: against the pair-0-only plain run (every user's attention on devices 0, 1)
                row_naive = dict(equal_pair0_plain=[res.tokens[u] == naive[u][: a.new_tokens] for u in range(B)])
            else:
                row_naive = {}
            row = dict(ev="g1", dead_rows=m.v2.dead_rows, batch=batch, drafts=name, mutate=a.mutate, equal=bool(all(same)), per_user_equal=same, rounds=n, **row_naive,
                       tokens_per_round_per_user=round(float(1 + acc.mean()), 3), acc_per_user=[round(float(x), 3) for x in acc.mean(0)],
                       **spreads(res.rounds, B), secs=round(time.time() - t0, 1))  # fmt: skip
            res_all[f"{batch}/{name}"] = row
            emit(**row)
            for u in range(B):
                if not same[u]:
                    k = next(i for i, (p, q) in enumerate(zip(res.tokens[u], ref[u])) if p != q)
                    emit(
                        ev="g1_first_diff",
                        user=u,
                        index=k,
                        v2=res.tokens[u][max(0, k - 2) : k + 3],
                        plain=ref[u][max(0, k - 2) : k + 3],
                    )
                    break
    shards = [getattr(layer, "mix", None) for layer in m.layers if layer.kind == "qsa"] + (
        [m.draft.layer] if m.draft is not None else []
    )
    fast = [
        bool(getattr(s, "_fast_tables", None) and s._fast_tables[1] is not None) for s in shards
    ]  # WP7a: the vectorised partial feed ran (QWEN4_FEED_FULL=1: none)
    emit(ev="g1_done", dead_rows=m.v2.dead_rows, mutate=a.mutate, all_equal=all(r["equal"] for r in res_all.values()),
         feed_full=os.environ.get("QWEN4_FEED_FULL") == "1", qsa_shards_on_fast_feed=f"{sum(fast)}/{len(fast)}")  # fmt: skip
    if canary:
        v2_diag.report(emit, mesh, m, f"g1_B{B}", armed)
    m.close()
    return all(r["equal"] for r in res_all.values())


def run_g3(mesh, a):
    B = a.live
    m = build(mesh, a, lanes=True, use_trace=True)
    prompts = batch_prompts(a, "random")
    t0 = time.time()
    hook = (
        (lambda rnd, emitted, d: torch.tensor([e[-1] for e in emitted])) if a.d_eq_x else None
    )  # d row = x token: both rows of a user route alike
    res = m.generate_mtp(
        prompts, a.new_tokens, draft_hook=hook
    )  # eager prefill; first round of each variant = eager + capture, the rest replay
    emit(
        ev="g3_run",
        secs=round(time.time() - t0, 1),
        rounds=len(res.rounds),
        variants=len(m._traces),
        commit_traced=m._cm is not None,
        **spreads(res.rounds, B),
    )
    if (
        a.stats
    ):  # the slice-0 timing investigation: is the 4H residual after layer 39 finite / how large (data-dependent kernels)?
        R = ttnn.to_torch(m.R_head).float()[0]  # [4, 32, 2048]
        rows = R[:, : 2 * B]
        emit(ev="r_stats", chip=a.chip, finite=bool(torch.isfinite(R).all()), nan=int(torch.isnan(R).sum()), inf=int(torch.isinf(R).sum()),
             absmax=float(rows.abs().max()), rms_per_row=[round(float(x), 2) for x in rows.pow(2).mean(dim=(0, 2)).sqrt()],
             dead_rows_absmax=float(R[:, 2 * B :].abs().max()))  # fmt: skip

    def set_flags(
        acc,
    ):  # the commit's flags are DATA (a host upload outside the trace); the per-layer where chain does not care what they are
        if m.committer is not None:
            m.committer.set_accept(acc)
        else:
            m.v2.set_accept(acc)

    typical = np.arange(B) % 4 != 3  # alpha 0.75: one lane in four rejected
    set_flags(typical)
    rnd, com = m.round_us(reps=a.reps, windows=a.windows)
    set_flags(
        np.zeros(B, dtype=bool)
    )  # the worst case of the batched program (every lane rejected: the full state copy)
    _, com_reject = m.round_us(reps=a.reps, windows=a.windows)
    emit(ev="g3_all_reject", live=B, layers=a.layers, commit_us=round(com_reject, 1))
    set_flags(typical)
    res = m.generate_mtp(
        prompts, a.new_tokens, draft_hook=hook
    )  # second pass: every variant replays (steady-state host-driven rounds: uploads + replay + token read + commit)
    wall = res.rounds_s / max(1, len(res.rounds))
    emit(ev="g3", accept="alpha75", live=B, layers=a.layers, chip=a.chip, pair_users=m.h, round_us=round(rnd, 1), commit_us=round(com, 1),
         total_ms=round((rnd + com) / 1e3, 3), wall_per_round_ms=round(wall * 1e3, 3))  # fmt: skip
    m.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["plain", "g1", "g3"])
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--layer-ids", default=None)
    ap.add_argument("--live", type=int, default=4)
    ap.add_argument(
        "--pair-users",
        type=int,
        default=-1,
        help="live users of the slice's QSA pair; default: plain / g1 min(B, 8) (every user the pair can serve, both builds identical), g3 B / 2 (balanced, 0)",
    )
    ap.add_argument(
        "--k",
        type=int,
        default=int(os.environ.get("QWEN4_MTP_K", "1")),
        help="WP6: drafts per round (1 | 2 | 3); >= 2 needs QWEN4_MTP_NO_DRAFT=1 and a QSA-free trunk (--layer-ids 0,1,2)",
    )
    ap.add_argument("--chip", type=int, default=0)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--new-tokens", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--batches", default="random")
    ap.add_argument("--out", default="ref.json")
    ap.add_argument("--ref", default="ref.json")
    ap.add_argument("--p-correct", type=float, default=0.6)
    ap.add_argument(
        "--margin",
        type=int,
        default=48,
        help="plain: extra tokens (users that run ahead need the reference past new-tokens)",
    )
    ap.add_argument("--mutate", choices=["none", "gdn", "ple", "qsa"], default="none")
    ap.add_argument("--qsa-offset", type=int, default=1, help="--mutate qsa: user 1 lane positions off by this much")
    ap.add_argument(
        "--d-eq-x",
        action="store_true",
        help="g3: the draft is the current token (both rows of a user carry the same token: MoE routing overlaps)",
    )
    ap.add_argument("--stats", action="store_true", help="g3: residual statistics (finite, absmax, rms)")
    ap.add_argument("--trace", action="store_true", help="g1: traced rounds")
    ap.add_argument("--trace-mb", type=int, default=512)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--windows", type=int, default=5)
    a = ap.parse_args()
    if a.pair_users < 0:
        a.pair_users = 0 if a.mode == "g3" else min(a.live, 8)
    torch.set_num_threads(1)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=a.trace_mb << 20)
    try:
        {"plain": run_plain, "g1": run_g1, "g3": run_g3}[a.mode](mesh, a)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
