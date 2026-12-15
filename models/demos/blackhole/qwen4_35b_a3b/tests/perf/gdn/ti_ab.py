# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-A (D-722): the TOKEN-IDENTITY A/B harness of the user sign-off gate TI (KA_DESIGN.md 7.1) for the chunked GDN verify round.  NOT RUN by the builder (needs the real kernel, ``gdn_step.KERNEL_REAL``, and the chips:
``ti_ab_window.sh`` is the G2 window); the pure parts are host tested (``tests/test_ti_ab_no_device.py``).

Three arms, every arm its own process (the arm is an environment: DEPTH_OUT is an import-time constant), the SAME prompts (>= 100) and the same greedy decode of ``--new-tokens`` (>= 256) tokens each:

* A  non-speculative AR decode (``Qwen4Model.generate``: the production plain path, no MTP, no verify rows) -> the REFERENCE token stream; with ``--margins`` it also records the top-1 / top-2 logit gap of every
     generated position (eager steps, ``head_logits`` read back; self-checked against the emitted token).
* B  ``QWEN4_WIDE=8 QWEN4_WIDE_GDN=chunk`` (K = 7, the chunked verify + V2 pending-record commit): ``MtpWideModel.generate_wide`` with ORACLE drafts and TEACHER FORCING.
* C  ``QWEN4_WIDE=8`` (K = 7, the SERIAL verify + the where-chain / K-B1 commit): the same loop, same drafts, same forcing: the acceptance reference of gate (4) and the noise floor of the others.

Why teacher forcing: a free-running A/B compares streams that diverge for good at the first flipped argmax (every later token is a different context), so "token agreement" would measure how early the first near-tie falls,
not how often the chunked numerics flip a token.  Here the drafts are arm A's next ids (corrupted at the deterministic ``mixed`` pattern, so every advance 1 .. W occurs, or none, ``full``: all W rows verify) and the loop
commits ONLY arm A's stream: a verify row whose argmax is not arm A's token is a MISMATCH (recorded at the generated-stream index), the round is cut there (``adv`` = its index + 1, ``x_next`` = arm A's token) and the next round continues from
arm A's context.  Every committed position is compared exactly once, in the context of arm A's prefix, through the chunked rows + V2 replay + commit of the real round, at every ADV value.  The prefill is the K-H forced-accept rounds
(the chunked kernel too); its last token (generated index 0) is compared and forced like the others.

The gate (KA_DESIGN.md 7.1, numbers the user signs off; ``THRESH``):  (1) the first 32 tokens of every prompt equal arm A's; (2) agreement over all prompts >= 99.5 %; (3) every mismatch is a near-tie of arm A: its top-2
logit gap at that position < 0.1 (needs ``--margins`` in arm A; absent = UNDETERMINED, not PASS); (4) the acceptance of arm B within 2 % (absolute) of arm C's under the same drafts; (5) no NaN / Inf (token ids in range,
the GDN states finite) and, ``--idle-probe``, an idle lane's state bit-unchanged over rounds committed with its table word 0.  Coverage (>= 100 prompts x >= 256 tokens) is part of the verdict.  While ``KERNEL_REAL`` is
False (the census stub) arm B records ``kernel_real: false`` and the verdict is ``STUB`` (plumbing only), never PASS.

    python ti_ab.py run --arm A --prompts-file P.json --prompt-len 128 --count 100 --new-tokens 256 --margins --out arm_a.json
    QWEN4_WIDE=8 QWEN4_WIDE_GDN=chunk QWEN4_GDN_COMMIT_WIDE=1 QWEN4_QSA_INDEX_K2=1 python ti_ab.py run --arm B ... --ref arm_a.json --out arm_b.json
    QWEN4_WIDE=8 QWEN4_QSA_INDEX_K2=1 python ti_ab.py run --arm C ... --ref arm_a.json --out arm_c.json
    python ti_ab.py compare --a arm_a.json --b arm_b.json --c arm_c.json [--out verdict.json]      (host only; exit 0 PASS | 1 FAIL | 3 INCOMPLETE | 5 STUB)
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time

import numpy as np

# ---- the gate (KA_DESIGN.md 7.1 "Token-identity gate TI") ---------------------------------------------------------------------------------------------------
THRESH = dict(prompts=100, new_tokens=256, first_n=32, agree=0.995, near_tie=0.1, accept_tol=0.02)
PATTERNS = ("mixed", "full")
ARMS = ("A", "B", "C")


# ---- pure helpers (host tested) ----------------------------------------------------------------------------------------------------------------------------
def target_accept(rnd: int, u: int, k: int, pattern: str = "mixed") -> int:
    """Drafts the oracle keeps right at (round, user) (g1_run.target_accept for ``mixed``: cycles 0 .. k, users out of phase, so every advance 1 .. k + 1 occurs); ``full``: all k (no corruption)."""
    if pattern == "full":
        return k
    return (rnd * 3 + u * 2 + rnd // (k + 1)) % (k + 1)


def top2(rows) -> np.ndarray:
    """``rows`` [n, V] logits -> [n, 3] float64 ``(top-1 id, top-2 id, top-1 - top-2)`` (ties: the lower id first, like the device tie break)."""
    r = np.asarray(rows, dtype=np.float64)
    if r.ndim != 2 or r.shape[1] < 2:
        raise ValueError(f"logit rows must be [n, V >= 2], got {r.shape}")
    order = np.argsort(-r, axis=1, kind="stable")[:, :2]
    v = np.take_along_axis(r, order, axis=1)
    return np.concatenate([order.astype(np.float64), (v[:, 0] - v[:, 1])[:, None]], axis=1)


class TeacherForce:
    """The drafts and the forcing of arms B / C (``MtpWideModel.generate_wide(..., draft_hook=tf.hook, force=tf)``).  ``ref`` [B][L] = arm A's generated ids of THIS batch (L >= new_tokens + W); ``vocab`` bounds the
    sanity check of the target ids.  Records, per round and user: the cap (drafts the pattern keeps right), the observed accepted drafts, and every mismatch at its generated-stream index.
    """

    def __init__(self, ref, k: int, vocab: int, pattern: str = "mixed", users=None):
        if pattern not in PATTERNS:
            raise ValueError(f"pattern {pattern!r}: one of {PATTERNS}")
        self.ref = [[int(t) for t in r] for r in ref]
        self.B, self.k, self.vocab, self.pattern = len(self.ref), int(k), int(vocab), pattern
        self.users = list(range(self.B)) if users is None else list(users)  # global prompt index of each lane
        self.cap, self.acc, self.adv, self.mismatches, self.bad_ids = [], [], [], [], 0
        self._caps = None

    def _want(self, u: int, i: int):
        return self.ref[u][i] if 0 <= i < len(self.ref[u]) else None

    def first(self, x):
        """The prefill's first token (generated index 0): compared, then forced."""
        out = np.asarray(x, dtype=np.int64).copy()
        for u in range(self.B):
            self.bad_ids += int(not 0 <= out[u] < self.vocab)
            want = self._want(u, 0)
            if want is not None and int(out[u]) != want:
                self.mismatches.append(dict(user=self.users[u], i=0, got=int(out[u]), want=want, round=-1))
                out[u] = want
        return out

    def hook(self, rnd: int, emitted, d):
        """Drafts [B, k]: the next k ids of arm A after each user's last committed one, wrong from the ``target_accept``-th on."""
        out = np.zeros((self.B, self.k), dtype=np.int64)
        self._caps = [target_accept(rnd, u, self.k, self.pattern) for u in range(self.B)]
        for u in range(self.B):
            n = len(emitted[u])
            for j in range(self.k):
                out[u, j] = self.ref[u][n + j] if n + j < len(self.ref[u]) else 0
            if self._caps[u] < self.k:
                out[u, self._caps[u]] = (int(out[u, self._caps[u]]) + 1) % self.vocab
        return out

    def verdict(self, rnd: int, emitted, v, d, y):
        """Cut the round at the first committed token that is not arm A's (``adv`` shortens to that index + 1, ``x_next`` = arm A's token): the committed stream stays arm A's."""
        y = np.asarray(y, dtype=np.int64)
        self.bad_ids += int(((y < 0) | (y >= self.vocab)).sum())
        a, adv, x_next, p_next = (np.array(v.a), np.array(v.adv), np.array(v.x_next), np.array(v.p_next))
        em = [list(e) for e in v.emitted]
        for u in range(self.B):
            n = len(emitted[u])
            self.cap.append(self._caps[u] if self._caps is not None else self.k)
            self.acc.append(int(v.a[u]))
            for j in range(int(v.adv[u])):
                want = self._want(u, n + j)
                if want is None or em[u][j] == want:
                    continue
                self.mismatches.append(dict(user=self.users[u], i=n + j, got=int(em[u][j]), want=want, round=rnd))
                a[u], adv[u], x_next[u] = j, j + 1, want
                p_next[u] = v.p_next[u] - v.adv[u] + adv[u]
                em[u] = [self.ref[u][n + t] for t in range(j + 1)]
                break
            self.adv.append(int(adv[u]))
        return dataclasses.replace(v, a=a, adv=adv, x_next=x_next, p_next=p_next, emitted=em)

    def summary(self) -> dict:
        n = max(len(self.acc), 1)
        lost = sum(max(c - a, 0) for c, a in zip(self.cap, self.acc))
        return dict(
            round_users=len(self.acc),
            accepted_drafts=int(sum(self.acc)),
            cap_drafts=int(sum(self.cap)),
            lost_drafts=int(lost),
            accept_rate=round(sum(self.acc) / (self.k * n), 6),
            cap_rate=round(sum(self.cap) / (self.k * n), 6),
            adv_hist=[self.adv.count(w) for w in range(1, self.k + 2)],
            bad_ids=int(self.bad_ids),
        )


def merge(parts: list) -> dict:
    """Sum the ``TeacherForce.summary()`` of the batches (accept rates re-derived from the sums)."""
    out = dict(round_users=0, accepted_drafts=0, cap_drafts=0, lost_drafts=0, bad_ids=0, adv_hist=None)
    for p in parts:
        for k in ("round_users", "accepted_drafts", "cap_drafts", "lost_drafts", "bad_ids"):
            out[k] += p[k]
        out["adv_hist"] = (
            p["adv_hist"] if out["adv_hist"] is None else [a + b for a, b in zip(out["adv_hist"], p["adv_hist"])]
        )
    k = len(out["adv_hist"] or [0]) - 1
    n = max(out["round_users"], 1)
    out["accept_rate"] = round(out["accepted_drafts"] / (k * n), 6) if k else 0.0
    out["cap_rate"] = round(out["cap_drafts"] / (k * n), 6) if k else 0.0
    return out


def batches(prompts: list, B: int) -> list:
    """``[(global indices, prompts)]`` in groups of B; the last group is padded by repeating its first prompt (the pad lanes are marked ``None`` in the index list and ignored by every statistic)."""
    out = []
    for i in range(0, len(prompts), B):
        idx = list(range(i, min(i + B, len(prompts))))
        grp = [prompts[j] for j in idx]
        while len(grp) < B:
            grp.append(grp[0])
            idx.append(None)
        out.append((idx, grp))
    return out


def select_prompts(all_prompts: list, prompt_len: int, count: int) -> list:
    """The first ``count`` prompts with at least ``prompt_len`` ids, cut to ``prompt_len`` (one length per batch is a ``generate_wide`` contract)."""
    keep = [list(map(int, p[:prompt_len])) for p in all_prompts if len(p) >= prompt_len]
    if len(keep) < count:
        raise ValueError(f"{len(keep)} prompts of >= {prompt_len} ids, the run needs {count}")
    return keep[:count]


# ---- the verdict (host only) -----------------------------------------------------------------------------------------------------------------------------
def margin_of(margins, user: int, i: int):
    """``(gap, top2 id)`` of arm A at generated index ``i`` of prompt ``user``; None when arm A recorded no margins."""
    if not margins:
        return None
    try:
        row = margins[user][i]
    except (IndexError, KeyError, TypeError):
        return None
    if row is None:
        return None
    return float(row[2]), int(row[1])


def verdict(a: dict, b: dict, c: dict | None = None, thresh: dict | None = None) -> dict:
    """The five gates of TI from the three arms' records.  ``a``: ``meta`` + ``margins`` (+ ``margin_check``); ``b`` / ``c``: ``meta``, ``mismatches``, ``accept``, ``states_finite``, ``idle`` (B / C of ``run``).
    ``result``: PASS | FAIL | INCOMPLETE (coverage short, margins missing, an arm lacks a field) | STUB (the census stub ran: plumbing only).
    """
    t = dict(THRESH, **(thresh or {}))
    meta = b["meta"]
    n_p, n_t = int(meta["prompts"]), int(meta["new_tokens"])
    total = n_p * n_t
    mism = [m for m in b["mismatches"] if m["i"] < n_t and m["user"] is not None]
    g = {}
    g["coverage"] = dict(
        ok=n_p >= t["prompts"] and n_t >= t["new_tokens"],
        prompts=n_p,
        new_tokens=n_t,
        need=[t["prompts"], t["new_tokens"]],
    )
    early = sorted({m["user"] for m in mism if m["i"] < t["first_n"]})
    g["first_n"] = dict(ok=not early, n=t["first_n"], users_with_early_mismatch=early[:20], count=len(early))
    agree = 1.0 - len(mism) / total if total else 0.0
    g["agreement"] = dict(
        ok=agree >= t["agree"], value=round(agree, 6), need=t["agree"], mismatches=len(mism), positions=total
    )
    margins = a.get("margins")
    mc = a.get("margin_check")
    valid = margins is not None and (mc is None or mc.get("total", 0) == 0 or mc.get("matched", 0) == mc.get("total"))
    ties, notie, unknown, runner_up = [], [], 0, 0
    for m in mism:
        r = margin_of(margins, m["user"], m["i"]) if valid else None
        if r is None:
            unknown += 1
            continue
        (ties if r[0] < t["near_tie"] else notie).append(dict(m, gap=round(r[0], 4)))
        runner_up += int(m["got"] == r[1])
    if not mism:
        near = dict(ok=True, note="no mismatch")
    elif unknown:
        near = dict(
            ok=None,
            note=f"UNDETERMINED: {unknown} of {len(mism)} mismatches have no valid arm-A margin (run arm A with --margins)"
            + ("" if valid else "; the margin self-check failed" if margins is not None else ""),
        )
    else:
        near = dict(
            ok=not notie,
            near_ties=len(ties),
            not_near_ties=notie[:20],
            not_near_count=len(notie),
            runner_up_flips=runner_up,
            need_gap_below=t["near_tie"],
        )
    g["near_tie"] = near
    if c is None:
        g["accept"] = dict(ok=None, note="UNDETERMINED: no arm C (the serial-verify acceptance reference)")
    else:
        ab, ac = b["accept"]["accept_rate"], c["accept"]["accept_rate"]
        g["accept"] = dict(
            ok=abs(ab - ac) <= t["accept_tol"],
            arm_b=ab,
            arm_c=ac,
            diff=round(ab - ac, 6),
            need_within=t["accept_tol"],
            cap_rate=b["accept"]["cap_rate"],
        )
    idle = b.get("idle")
    finite = b.get("states_finite")
    if b["accept"]["bad_ids"] or finite is False or (idle is not None and idle.get("bit_equal") is not True):
        fi_ok = False
    else:  # not read / not run = undetermined (the idle probe is part of gate 5)
        fi_ok = None if finite is None or idle is None else True
    g["finite_idle"] = dict(
        ok=fi_ok,
        bad_ids=b["accept"]["bad_ids"],
        states_finite=finite,
        idle_probe=idle if idle is not None else "not run (--idle-probe)",
    )
    floor = None
    if c is not None:
        cm = [m for m in c["mismatches"] if m["i"] < n_t and m["user"] is not None]
        in_c = {(m["user"], m["i"]) for m in cm}
        shared = sum((m["user"], m["i"]) in in_c for m in mism)
        floor = dict(
            arm_c_mismatches=len(cm),
            arm_c_agreement=round(1.0 - len(cm) / total, 6) if total else None,
            b_mismatches_also_in_c=shared,  # the reference path itself (prefill route, near-flat logits): not the chunked kernel's
            b_only_mismatches=len(mism) - shared,
        )
    oks = [
        x["ok"] for k, x in g.items() if k != "coverage"
    ]  # short coverage is missing data, never a FAIL of the numerics
    if not meta.get("kernel_real", False):
        res = "STUB"
    elif any(o is False for o in oks):
        res = "FAIL"
    elif any(o is None for o in oks) or not g["coverage"]["ok"]:
        res = "INCOMPLETE"
    else:
        res = "PASS"
    return dict(result=res, gates=g, noise_floor=floor, thresh=t)


def verdict_lines(v: dict) -> list:
    g = v["gates"]
    word = {True: "PASS", False: "FAIL", None: "UNDETERMINED"}
    lines = [
        f"(0) coverage {g['coverage']['prompts']} prompts x {g['coverage']['new_tokens']} tokens (need >= {g['coverage']['need'][0]} x {g['coverage']['need'][1]}): {word[g['coverage']['ok']]}",
        f"(1) first {g['first_n']['n']} tokens identical on every prompt: {word[g['first_n']['ok']]} ({g['first_n']['count']} prompts differ early)",
        f"(2) token agreement {g['agreement']['value']:.4%} (need >= {g['agreement']['need']:.1%}; {g['agreement']['mismatches']} mismatches / {g['agreement']['positions']}): {word[g['agreement']['ok']]}",
        f"(3) every mismatch a near-tie (top-2 gap < {v['thresh']['near_tie']}): {word[g['near_tie']['ok']]} {g['near_tie'].get('note', '')}".rstrip(),
        f"(4) acceptance B vs C: {word[g['accept']['ok']]} {g['accept'].get('note', '') or 'B %.4f C %.4f diff %+.4f (need within %.2f)' % (g['accept']['arm_b'], g['accept']['arm_c'], g['accept']['diff'], g['accept']['need_within'])}".rstrip(),
        f"(5) no NaN / Inf, idle lane bit-unchanged: {word[g['finite_idle']['ok']]} (bad ids {g['finite_idle']['bad_ids']}, states finite {g['finite_idle']['states_finite']}, idle {g['finite_idle']['idle_probe'] if not isinstance(g['finite_idle']['idle_probe'], dict) else g['finite_idle']['idle_probe'].get('bit_equal')})",
    ]
    if v.get("noise_floor"):
        nf = v["noise_floor"]
        lines.append(
            f"noise floor (arm C, serial verify, same loop): {nf['arm_c_mismatches']} mismatches, agreement {nf['arm_c_agreement']}; of arm B's mismatches {nf['b_mismatches_also_in_c']} are also arm C's (the reference path), {nf['b_only_mismatches']} are the chunked kernel's"
        )
    lines.append(
        "TI "
        + v["result"]
        + {
            "STUB": " (the census stub ran: plumbing only, no claim)",
            "INCOMPLETE": " (a gate is undetermined: see above)",
            "FAIL": " -> fallback 1 of KA_DESIGN.md section 8",
            "PASS": "",
        }[v["result"]]
    )
    return lines


# ---- arm A: the margin probe (device; checked against the emitted token) --------------------------------------------------------------------------------------
class MarginProbe:
    """Wraps ``parts.head_logits`` of the plain model (eager steps): every call reads the logits of the live lanes back and keeps ``top2`` per lane.  ``steps`` [step][lane] -> (top-1 id, top-2 id, gap)."""

    def __init__(self, parts, read_rows, lanes: int):
        self.parts, self.read_rows, self.lanes, self.steps = parts, read_rows, lanes, []
        self._orig = parts.head_logits
        parts.head_logits = self._wrapped

    def _wrapped(self, R):
        logits = self._orig(R)
        self.steps.append(top2(self.read_rows(logits)[: self.lanes]))
        return logits

    def close(self):
        self.parts.head_logits = self._orig

    def take(self, P: int, tokens: list, new_tokens: int):
        """Per lane the margins of generated index 0 .. new_tokens - 1 (step P - 1 + i predicts index i) and the self-check count (the probe's top-1 id == the emitted token)."""
        rows, matched, total = [[] for _ in range(self.lanes)], 0, 0
        for u in range(self.lanes):
            for i in range(new_tokens):
                s = P - 1 + i
                if s >= len(self.steps):
                    rows[u].append(None)
                    continue
                r = self.steps[s][u]
                rows[u].append([int(r[0]), int(r[1]), float(r[2])])
                total += 1
                matched += int(int(r[0]) == int(tokens[u][i]))
        self.steps = []
        return rows, matched, total


# ---- the device part ------------------------------------------------------------------------------------------------------------------------------------------
def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", choices=ARMS, required=True)
    r.add_argument("--root", default=None)
    r.add_argument("--context", type=int, default=2048)
    r.add_argument("--layers", type=int, default=None)
    r.add_argument("--users", type=int, default=4, help="B (the compiled lanes)")
    r.add_argument("--prompts-file", required=True, help="json list of token-id lists (or strings: the tokenizer)")
    r.add_argument("--prompt-len", type=int, required=True)
    r.add_argument("--count", type=int, default=THRESH["prompts"])
    r.add_argument("--new-tokens", type=int, default=THRESH["new_tokens"])
    r.add_argument("--ref", default=None, help="arms B / C: arm A's json")
    r.add_argument("--pattern", choices=PATTERNS, default="mixed")
    r.add_argument(
        "--margins", action="store_true", help="arm A: record the top-2 logit gap of every position (eager steps)"
    )
    r.add_argument(
        "--idle-probe",
        type=int,
        default=0,
        help="arm B: N extra rounds with the last lane idle (its table word 0): its GDN state must stay bit-unchanged",
    )
    r.add_argument(
        "--allow-stub",
        action="store_true",
        help="run arm B on the census stub (plumbing check only: the verdict is STUB)",
    )
    r.add_argument("--trace-mb", type=int, default=768)
    r.add_argument("--l1-small", type=int, default=4096)
    r.add_argument("--torch-threads", type=int, default=1)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--c", default=None)
    c.add_argument("--out", default=None)
    return ap.parse_args(argv)


def env_check(arm: str, env=None) -> None:
    """Arm B must run the chunk flag, arm C must not (a window that mixes them up would compare an arm with itself)."""
    env = os.environ if env is None else env
    chunk = str(env.get("QWEN4_WIDE_GDN", "")).strip().lower() == "chunk"
    if arm == "B" and not chunk:
        raise SystemExit("arm B needs QWEN4_WIDE_GDN=chunk (and QWEN4_WIDE=8, QWEN4_GDN_COMMIT_WIDE=1)")
    if arm == "C" and chunk:
        raise SystemExit("arm C is the SERIAL verify: unset QWEN4_WIDE_GDN")
    if arm == "A" and (env.get("QWEN4_WIDE") or env.get("QWEN4_DFL_K") or chunk):
        raise SystemExit("arm A is the plain production path: unset QWEN4_WIDE / QWEN4_DFL_K / QWEN4_WIDE_GDN")
    if arm in "BC" and not env.get("QWEN4_WIDE"):
        raise SystemExit(f"arm {arm} needs QWEN4_WIDE=<W> (K = 7: 8)")


def load_prompts(path: str):
    prompts = json.load(open(path))
    if prompts and isinstance(prompts[0], str):  # text prompts need the tokenizer (the demo's loader)
        from models.demos.blackhole.qwen4_35b_a3b.demo import decode_demo as dd

        prompts = dd.load_prompts(argparse.Namespace(prompts_file=path, users=len(prompts), seed=0, prompt_len=0))
    return prompts


def read_logit_rows():
    """Device logits (vocab sharded over the ring, chip order) -> host rows [rows, V] fp32.  UNTESTED on silicon: the arm-A margin self-check (top-1 == emitted token) is the guard."""

    def read(logits):
        import torch

        import ttnn

        per = [ttnn.to_torch(t).float().reshape(-1, t.shape[-1]) for t in ttnn.get_device_tensors(logits)]
        return torch.cat(per, dim=-1).numpy()

    return read


def run(a):
    import torch

    import ttnn
    from models.demos.blackhole.qwen4_35b_a3b.demo import decode_demo as dd
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M

    env_check(a.arm)
    torch.set_num_threads(a.torch_threads)
    B, root, layers = a.users, a.root or dd.ROOT, a.layers or dd.CFG.num_hidden_layers
    prompts = select_prompts(load_prompts(a.prompts_file), a.prompt_len, a.count)
    gdn_p3.configure()
    M.apply_lever_defaults(B, v2=True, ring=True)
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step

    kernel_real = bool(gdn_step.KERNEL_REAL)
    if a.arm == "B" and not kernel_real and not a.allow_stub:
        raise SystemExit(
            "gdn_step.KERNEL_REAL is False: the census stub's tokens are not the serial path's (--allow-stub for a plumbing run, its verdict is STUB)"
        )
    ref = json.load(open(a.ref)) if a.ref else None
    if a.arm != "A":
        if ref is None:
            raise SystemExit("arms B / C need --ref (arm A's json)")
        m = ref["meta"]
        if (m["prompt_len"], m["prompts"]) != (a.prompt_len, len(prompts)):
            raise SystemExit(
                f"--ref was made for {m['prompts']} prompts of {m['prompt_len']} ids, this run has {len(prompts)} of {a.prompt_len}"
            )
    mesh, ms, hooks = dd.open_ring(argparse.Namespace(trace_mb=a.trace_mb, l1_small=a.l1_small))
    model = None
    t0 = time.perf_counter()
    try:
        if a.arm == "A":
            opts = M.ModelOptions.best(
                live=B,
                context=a.context,
                use_trace=not a.margins,
                ring_devices=len(dd.RING_CHIPS),
                mesh_chips=dd.RING_CHIPS,
            )
            kw = dict(
                chip=dd.RING_CHIPS[0],
                layer_ids=list(range(layers)),
                options=opts,
                hooks=hooks,
                log=lambda s: print("  " + s, flush=True),
            )
            kw.update(msl.ring_factories(ms))
            ms.install()
            try:
                model = M.Qwen4Model(mesh, dd.CFG, root, **kw)
            finally:
                ms.uninstall()
            probe = MarginProbe(model.parts, read_logit_rows(), B) if a.margins else None
            n_gen = (
                a.new_tokens + 16
            )  # the verify rounds of arms B / C read up to W - 1 ids past the last compared position
            tokens, margins, matched, total = [], [], 0, 0
            for idx, grp in batches(prompts, B):
                res = model.generate(grp, n_gen, pipelined=False)
                for lane, gi in enumerate(idx):
                    if gi is not None:
                        tokens.append([int(t) for t in res.tokens[lane][:n_gen]])
                if probe is not None:
                    rows, mt, tt = probe.take(a.prompt_len, res.tokens, n_gen)
                    margins.extend(r for r, gi in zip(rows, idx) if gi is not None)
                    matched, total = matched + mt, total + tt
                print(json.dumps(dict(ev="batch", done=len(tokens), of=len(prompts))), flush=True)
            out = dict(
                meta=dict(
                    arm="A",
                    prompts=len(prompts),
                    prompt_len=a.prompt_len,
                    new_tokens=a.new_tokens,
                    gen_tokens=n_gen,
                    layers=layers,
                    wall_s=round(time.perf_counter() - t0, 1),
                ),
                tokens=tokens,
            )
            if probe is not None:
                probe.close()
                out.update(margins=margins, margin_check=dict(matched=matched, total=total))
        else:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import chunk_plan as CP
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan as WP
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_wide import MtpWideModel

            W = WP.width_from_env()
            opts = M.ModelOptions(
                live=B,
                context=a.context,
                split_trace=True,
                use_trace=True,
                share_qsa_inputs=True,
                ple_mode=os.environ.get("QWEN4_PLE_MODE", "mmap"),
                mtp_lanes=True,
                ring_devices=len(dd.RING_CHIPS),
                mesh_chips=dd.RING_CHIPS,
            )
            kw = dict(
                chip=dd.RING_CHIPS[0],
                layer_ids=list(range(layers)),
                options=opts,
                hooks=hooks,
                log=lambda s: print("  " + s, flush=True),
            )
            kw.update(msl.ring_factories(ms, draft=False))
            ms.install()
            try:
                model = MtpWideModel(mesh, dd.CFG, root, **kw)
            finally:
                ms.uninstall()
            model.phase_s = {}
            parts, mism = [], []
            vocab = dd.CFG.vocab_size
            for idx, grp in batches(prompts, B):
                gref = [ref["tokens"][gi if gi is not None else idx[0]] for gi in idx]
                tf = TeacherForce(gref, W - 1, vocab, a.pattern, users=idx)
                model.generate_wide(grp, a.new_tokens, width=W, draft_hook=tf.hook, force=tf)
                parts.append(tf.summary())
                mism.extend(m for m in tf.mismatches if m["user"] is not None)
                print(
                    json.dumps(dict(ev="batch", done=max(g for g in idx if g is not None) + 1, mismatches=len(mism))),
                    flush=True,
                )
            states = states_finite(model)
            idle = idle_probe(model, grp, a.idle_probe) if a.idle_probe else None
            out = dict(
                meta=dict(
                    arm=a.arm,
                    prompts=len(prompts),
                    prompt_len=a.prompt_len,
                    new_tokens=a.new_tokens,
                    width=W,
                    pattern=a.pattern,
                    kernel_real=kernel_real,
                    chunk=CP.active(),
                    layers=layers,
                    wall_s=round(time.perf_counter() - t0, 1),
                ),
                mismatches=mism,
                accept=merge(parts),
                states_finite=states,
                idle=idle,
            )
        with open(a.out, "w") as f:
            json.dump(out, f)
        print(json.dumps(dict(ev="done", out=a.out, **{k: v for k, v in out["meta"].items()})), flush=True)
        return 0
    finally:
        if model is not None:
            model.close()
        msl.MeshSlices.reset_programs()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def gdn_shards(model):
    return [layer.mix for layer in model.layers if layer.kind == "gdn"]


def states_finite(model) -> bool:
    """Every GDN layer's recurrent state is finite (host read of the lane-major fp32 state)."""
    return all(bool(np.isfinite(s.state_host().float().numpy()).all()) for s in gdn_shards(model))


def idle_probe(model, grp, rounds: int) -> dict:
    """The last lane idle (commit table word 0) for ``rounds`` extra rounds after the main loop: its state in every GDN layer must be bit-equal before / after.  Chunked rounds only (the serial commit has no idle lane)."""
    B, w = model.B, model.W
    lane = B - 1
    before = [s.state_host().float().numpy()[lane].copy() for s in gdn_shards(model)]
    live = np.ones(B, dtype=bool)
    live[lane] = False
    x = np.zeros(B, dtype=np.int64)
    pos = np.full(B, len(grp[0]) + 4, dtype=np.int64)
    import torch

    for _ in range(rounds):
        model.round(torch.as_tensor(x), torch.zeros(B, w - 1, dtype=torch.int64), pos, width=w)
        model.commit_wide(pos, np.ones(B, dtype=np.int64), live=live)
    after = [s.state_host().float().numpy()[lane] for s in gdn_shards(model)]
    return dict(rounds=rounds, lane=lane, bit_equal=all(np.array_equal(b, a) for b, a in zip(before, after)))


# ---- host entries ------------------------------------------------------------------------------------------------------------------------------------------------
def compare(a) -> int:
    arm_a, arm_b = json.load(open(a.a)), json.load(open(a.b))
    arm_c = json.load(open(a.c)) if a.c else None
    v = verdict(arm_a, arm_b, arm_c)
    for line in verdict_lines(v):
        print(line)
    if a.out:
        json.dump(v, open(a.out, "w"), indent=1)
    return {"PASS": 0, "FAIL": 1, "INCOMPLETE": 3, "STUB": 5}[v["result"]]


def main(argv=None) -> int:
    a = parse(sys.argv[1:] if argv is None else argv)
    if a.cmd == "compare":
        return compare(a)
    import faulthandler
    import signal

    faulthandler.register(
        signal.SIGTERM, all_threads=True, chain=True
    )  # a window's SIGTERM timeout leaves the stacks in the log
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
