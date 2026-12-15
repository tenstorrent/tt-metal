# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G2 (K-H + K-E): K-H's wide verify loop (``MtpWideModel.generate_wide``: launch_wide / read_wide / commit_wide, the oracle ``draft_hook`` of ``g1_run*.py``) with the REAL on-device Dflash2 drafter (K-E ``Drafter.step``) in the loop.

    per round r:  verify (W = 8 rows per user, B = 4, the real chunked GDN kernel)  ->  verdict (accepted / ADV on the host from the verify argmax)  ->  commit_wide
                  ->  ``Drafter.step(taps, RoundIn(pos, adv, x_next, live), k = 7)``: the verify tap rows of round r (``model.taps`` = K-G's five [1, 1, 32, 2048] slots) are appended to the draft ring (D5), the block runs, the
                      selector proposes K ids per user                                      ->  the proposals are the drafts of round r + 1 (read back in ``draft_hook``)
    The seams of K-H are untouched: ``DraftInLoop`` wraps ``model.reset_state`` / ``round`` / ``commit_wide`` on the INSTANCE (restored by ``uninstall``) and is the ``draft_hook`` / ``on_round`` of ``generate_wide``.
    D and the verify run SERIALIZED on the 1 x 4 mesh (one queue order: the draft's device work is enqueued after the commit and read before the next launch).

    D-733 (found by the mock 1 x 4 smoke): the verify model's MeshDevice and the drafter's 1 x 1 submesh are parent and child of ONE physical cq 0 on chip 0, and tt-metal allows one MeshDevice per hardware CQ at a time
    (``mesh_device.cpp``: 'cq ID 0 is in use by child submesh' at the parent's close; ``quiesce_devices`` = drain + reset the event ids / in-use state of the mesh and its submeshes). ``sync`` (``mesh.quiesce_devices``,
    ``--no-quiesce`` turns it off) runs at the two hand-offs (after the commit before the taps are read, after the proposals are read) and once before the mesh closes; ``sync_ms`` per round is reported. NOT measured on silicon yet:
    the window's smoke cell is the first test (rounds of parent writes -> submesh steps -> parent writes; a hang there = the op timeout, exit 7).

D-733 PLAN OF RECORD OF THIS TREE (wt/qwen4_wide_g2b = K-H h5 line + K-E): the verify loop runs with QWEN4_WIDE_PLE_BATCH=1, QWEN4_WIDE_COMMIT_BATCH=1 (D-737), QWEN4_WIDE_FEED=dev, QWEN4_V2_READ0=8 and the real chunked GDN kernel (``run`` sets these with
``setdefault`` before the model is built: anything exported wins), the drafter is the LOCKSTEP drafter below. READ THE NUMBERS RIGHT: G-E2b's 3.315 ms is ONE tp rank (one quarter of the draft: 4 q heads, 1 KV head, 1/4 of the MLP and of the
lm_head), which on its own does not produce proposals (the 12 partial sums need the ring all-reduce). The lockstep drafter runs the 4 ranks one after the other on chip 0, so its measured ``draft_ms`` is ~4 x 3.3 = ~13 ms [E] (+ the
taps hop, + the host merge) and the loop wall / tok/s/user measured here are NOT the production figures: the verdict carries ``projection`` = tok/s/user at D = 3.315 (the one-rank bound, no CCL, no merge: unreachable) and D = 5.04 (the
measured mesh drafter, ``--drafter mesh``, G-E4 17:50Z) from the same rounds: round_D = loop_ms - draft_ms + D.

HOW THE DRAFT RANK RUNS (v1): the drafter is ``LockstepDrafter``: its tp = 4 ranks (``DraftFused``, the v3 default config of G-E2b) run one after the other on a 1 x 1 SUBMESH of chip 0 (``mesh.create_submesh``); the five tap slots are
copied chip 0 -> host -> the submesh (~0.6 ms [E]; ``SubmeshTapsFeed``). So the measured D is ~ tp x the per-rank figure of G-E2b (3.32 ms / rank on its own chip, PAR) and is reported as ``draft_ms`` (serial); the figures that
matter here are AL, the tokens and the loop wiring. A mesh drafter (rank r on chip r, ttnn all-reduce on the ring) is K-E phase 3. ``--trace-draft`` captures the append + block of the 4 ranks in ONE trace (the selector merge reads the host: eager).

--drafter mesh (K-E phase 3, ``ttnn/draft/mesh.py``): ONE SPMD ``DraftFused`` rank object on the model's OWN 1 x 4 ring mesh (draft rank r on chip r; no submesh): per-chip weight / lm_head shards (``PerDevice`` uploads), the tp = 4
all-reduces of the block (10) and of the codebook rows (2) as ``ttnn.all_reduce`` on the ring, the five tap slots of K-G consumed on device (NO host hop: ``feed = model.taps.slots``), the model's own embedding table (``model.parts.emb.table``; ``--drafter-embed
own`` uploads a private replicated copy, +1 GB / chip), per-chip top-16 + ONE small host merge per round, two traces (``--trace-draft``: A = append .. top-16, B = codebook rows .. walk). The measured ``draft_ms`` is then the per-round D of the production
arrangement (G-E2b 3.32 ms per rank + the ring all-reduces + the merge round trip); verify and draft still SERIALIZE on the one mesh (one queue), and the proposals are still read to the host (``draft_hook``: the next verify's tokens are host arrays).

RING / PREFIX:  --ring prefill (default)  the draft ring is built from position 0 by the prefill rounds themselves (each verify round of the prompt appends its taps rows: ``adv`` = the rows that are real; the prefill-side fill of
                                          K-E's design, no record needed);  --ring cold  nothing of the prompt reaches the ring: the lanes start at the end of the prompt (prefix-cache miss: ``start_lane(u, P, None)``, the first draft has no taps)
                                          and the draft sees only what it appended itself (K-I measured the cold loss: 11.5 % of AL).

PROMPTS: ``g0/ti_prompts_v1.json`` (K-A's TI set, 26 quartets x 4 equal-length prompts; --kinds agentx = the 60 AgentX prompts).  TOKENS: free-running greedy decode of this loop vs K-A's TI arm A stream (``arm_a.json``, plain
AR decode) of the same prompt, up to the first position arm B (the same chunked kernel, teacher forced) recorded as a mismatch (a near-tie flip of the chunked numerics): equal there, else the gate fails (rc 4).

    g2_run.py --out g2.jsonl --rounds-out g2_rounds.jsonl [--kinds agentx --quartets 6 --new-tokens 128 --ring prefill|cold --trace-draft --ti-dir <dir>]      (env of ``g2_window.sh``)
Exit: 0 PASS (no crash, AL >= --al-gate on the pooled batches, tokens equal where references exist) | 1 AL below the gate | 4 a token gate failed | 2 crash.
``--token-gate info``: the token gates (TI arm A / B, ``--tokens-ref``) are reported, never fail the run (the D-733 window: the chunk kernel and PLE_BATCH ids vs the serial path are informational);
``--tokens-out F`` writes the committed ids of every main-pass prompt, ``--tokens-ref F`` compares this run's ids with such a file (the PLE_BATCH=0 / feed off reference cell).
Pure helpers + ``DraftInLoop`` first (host tested: tests/test_g2_run_no_device.py, ttsim: tests/g2_loop_sim.py); the device part is ``run``."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G0 = "/home/ttuser/ssinghal/qwen4_program/g0"
TI_DIR = "/home/ttuser/ssinghal/qwen4_program/dfl_ka/ti"
PROMPTS_SHA = "3abd7d70fcb184958a787d2d5a1cc0389999c3b560112c0d5192434b8317df99"  # g0/ti_prompts_v1.json (K-A, D-726)
SKIP = 4  # first decode rounds capture the verify traces / warm the programs: left out of the steady figures (g1_run.SKIP_ROUNDS)
PLAN_ENV = (
    ("QWEN4_WIDE_PLE_BATCH", "1"),
    (
        "QWEN4_WIDE_COMMIT_BATCH",
        "1",
    ),  # D-737 (K-H h5 33b192f7159): the commit trace's ring write as one gather matmul + one where; needs the batched PLE pass
    ("QWEN4_WIDE_FEED", "dev"),
    ("QWEN4_V2_READ0", "8"),
)  # D-733: batched PLE pass, device feed, device-0 verdict reads (K-H h5 line)
AL_GATE = 3.0  # AgentX pooled AL floor of G2 (K-I pooled lower bound 2.96; CPU 3.13)


# ---- prompts / batches -------------------------------------------------------------------------------------------------------------------------------------
def select_quartets(prompts: list, meta: dict, kinds=None, first: int = 0, count: int | None = None) -> list:
    """The batches of B = 4 equal-length prompts (quartet q = prompts 4q .. 4q + 3 of the TI file) of the given kinds ('agentx', 'gsm8k', 'code', 'long-context'; None = all), ``first`` / ``count`` of them."""
    qs = [(q, m) for q, m in enumerate(meta["quartets"]) if not kinds or m["kind"] in kinds]
    qs = qs[first : None if count is None else first + count]
    out = []
    for q, m in qs:
        idx = list(range(meta["batch"] * q, meta["batch"] * (q + 1)))
        ps = [prompts[i] for i in idx]
        if {len(p) for p in ps} != {m["length"]}:
            raise ValueError(f"quartet {q}: lengths {[len(p) for p in ps]} != {m['length']}")
        out.append(dict(q=q, kind=m["kind"], length=m["length"], idx=idx, prompts=ps))
    return out


def context_for(batches: list, new_tokens: int, step: int = 256) -> int:
    """The KV context of the build: longest prompt + the tokens + 16 + 32 (the verify rows and the paged EXTRA), rounded up (ti_prompts_v1_README)."""
    need = max(b["length"] for b in batches) + new_tokens + 16 + 32
    return -(-need // step) * step


# ---- token gate ----------------------------------------------------------------------------------------------------------------------------------------------
def token_gate(ours: list, ref: list | None, mism: list, n: int) -> dict:
    """``ours`` = the ids this loop committed for one prompt, ``ref`` = TI arm A's stream of the same prompt, ``mism`` = arm B's mismatch records of that prompt (``i`` = generated index, ``got`` = the token the chunked round
    produced). Arm B committed ONLY arm A's stream (teacher forcing), so a free-running decode on the same kernel must equal arm A up to the first index arm B recorded (a near-tie flip of the chunked numerics) and
    is only informative from there: ``ok`` = equal on [0, min(n, first mismatch)); ``at_mismatch`` = our token at the first mismatch vs arm B's ``got`` (informational).
    """
    if ref is None:
        return dict(ok=None, note="no arm A stream")
    first = min((m["i"] for m in mism), default=None)
    end = n if first is None else min(first, n)
    m = min(len(ours), len(ref), end)
    div = next((i for i in range(m) if ours[i] != ref[i]), None)
    out = dict(ok=div is None and m == end, compared=m, want=end, first_div=div, arm_b_first_mismatch=first)
    if out["ok"] and first is not None and first < min(n, len(ours)):
        got = [x.get("got") for x in mism if x["i"] == first]
        out["at_mismatch"] = dict(i=first, ours=ours[first], arm_b_got=got[0] if got else None, arm_a=ref[first])
    return out


def load_ti(ti_dir: str | None) -> dict:
    """K-A's TI arm files of ``ti_dir`` (``arm_a.json`` tokens + meta, ``arm_b.json`` mismatches), {} when absent."""
    out = {}
    if not ti_dir:
        return out
    pa, pb = Path(ti_dir) / "arm_a.json", Path(ti_dir) / "arm_b.json"
    if pa.is_file():
        out["a"] = json.load(open(pa))
    if pb.is_file():
        out["b"] = json.load(open(pb))
    return out


# ---- the drafter in the loop ----------------------------------------------------------------------------------------------------------------------------------
class DraftInLoop:
    """The real drafter as the ``draft_hook`` of ``MtpWideModel.generate_wide`` (see the module docstring). ``model`` needs ``reset_state`` / ``round`` / ``commit_wide`` (wrapped on the instance), ``drafter`` the
    ``Drafter`` interface (``step`` / ``start_lane`` / ``reset_lane``), ``taps_feed()`` -> what ``Drafter.step`` takes as ``taps`` (the five slots, or a copy of them on the drafter's device).
    """

    def __init__(
        self,
        model,
        drafter,
        k: int,
        B: int,
        *,
        ring: str = "prefill",
        taps_feed=None,
        sync=None,
        clock=time.perf_counter,
    ):
        if ring not in ("prefill", "cold"):
            raise ValueError("ring: prefill | cold")
        self.m, self.dr, self.k, self.B, self.ring, self.clock = model, drafter, k, B, ring, clock
        self.feed = taps_feed or (lambda: model.taps.slots)
        self.sync = sync  # D-733: a callable run at the two hand-offs between the verify mesh and the drafter's submesh (``mesh.quiesce_devices()``), None = no-op
        self._orig, self.rec, self.rounds_total = {}, [], 0
        self._clear()

    def _clear(self):
        self.pending = self.pos_next = self.last_y = self._stamp = None
        self.hook_calls = 0
        self.verify_s = (
            self.commit_s
        ) = self.step_s = self.prev_step_s = self.read_s = self.pre_draft_s = self.sync_s = 0.0
        self.prefill_rounds = 0

    # ---- wrappers ---------------------------------------------------------------------------------------------------------------------------------------------
    def install(self):
        for name in ("reset_state", "round", "commit_wide"):
            self._orig[name] = getattr(self.m, name)
        self.m.reset_state, self.m.round, self.m.commit_wide = self._reset, self._round, self._commit
        return self

    def uninstall(self):
        for name, f in self._orig.items():
            setattr(self.m, name, f)
        self._orig.clear()

    def _reset(self, *a, **kw):
        r = self._orig["reset_state"](*a, **kw)
        self._clear()
        for u in range(
            self.B
        ):  # a new generation: every lane starts at position 0 with an empty ring (the prefill rounds fill it)
            self.dr.reset_lane(u)
            self.dr.start_lane(u, 0, None)
        return r

    def _round(self, x, d, pos, width=None):
        out = self._orig["round"](x, d, pos, width=width)
        self.last_y, self.verify_s = np.asarray(out[0].y), float(out[0].wall_s)
        return out

    def _commit(self, pos, adv, live=None):
        t0 = self.clock()
        r = self._orig["commit_wide"](pos, adv) if live is None else self._orig["commit_wide"](pos, adv, live)
        t1 = self.clock()
        self.commit_s = t1 - t0
        pos_a, adv_a = np.asarray(pos, np.int64), np.asarray(adv, np.int64)
        self.pos_next = pos_a + adv_a
        self.rounds_total += 1
        if self.ring == "cold" and self.hook_calls == 0:  # the prompt never reaches the draft
            self.prefill_rounds += 1
            return r
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import RoundIn

        x_next = self.last_y[
            np.arange(self.B), adv_a - 1
        ]  # y[u, a] = y[u, adv - 1]: the next anchor (also the first generated token after the tail prefill round)
        self._sync()  # the verify mesh is done: drain + reset its command queue (and the submesh's) before the drafter's device ops use chip 0's queue
        self.pending = self.dr.step(self.feed(), RoundIn(pos_a, adv_a, x_next, np.ones(self.B, bool)), self.k)
        self.step_s = self.clock() - t1
        if self.hook_calls == 0:
            self.prefill_rounds += 1
            self.pre_draft_s += self.step_s
        return r

    def _sync(self):
        if self.sync is not None:
            t = self.clock()
            self.sync()
            self.sync_s += self.clock() - t

    # ---- the loop's callbacks -----------------------------------------------------------------------------------------------------------------------------------
    def hook(self, rnd, emitted, d):
        """``draft_hook(round, emitted, d) -> d [B, k]``: the proposals of the step after the previous commit (cold ring: the first draft is anchored at the end of the prompt with no taps)."""
        t0 = self.clock()
        if self.hook_calls == 0 and self.ring == "cold":
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import RoundIn

            for u in range(self.B):
                self.dr.start_lane(u, int(self.pos_next[u]), None)
            x = np.array([e[-1] for e in emitted], np.int64)
            self.pending = self.dr.step(
                None, RoundIn(self.pos_next, np.ones(self.B, np.int64), x, np.ones(self.B, bool)), self.k
            )
        d_new, _ = self.pending.read()  # blocks on the draft's device work
        self.read_s = self.clock() - t0
        self._sync()  # the drafter is done: drain + reset the submesh's queue before the verify mesh's next round
        self.hook_calls += 1
        return d_new.astype(np.int64)

    def on_round(self, r, ro):
        """``on_round(round dict, WideRound)``: one record per decode round (the host side of the split: loop = verify + commit + draft + host)."""
        now = self.clock()
        loop_s = None if self._stamp is None else now - self._stamp
        self._stamp = now
        self.rec.append(
            dict(
                round=len(self.rec),
                pos=list(map(int, r["pos"])),
                acc=list(map(int, r["acc"])),
                adv=list(map(int, r["adv"])),
                verify_ms=round(float(ro.wall_s) * 1e3, 3),
                commit_ms=round(self.commit_s * 1e3, 3),
                draft_ms=round(
                    (self.read_s + self.prev_step_s) * 1e3, 3
                ),  # this round's proposals: the previous step's enqueue + the wait for them
                loop_ms=None if loop_s is None else round(loop_s * 1e3, 3),
                sync_ms=round(self.sync_s * 1e3, 3),
            )
        )
        self.prev_step_s = self.step_s
        self.sync_s = 0.0


def summarize(rec: list, skip: int = SKIP) -> dict:
    """AL / acceptance of every decode round and the steady split (medians over the rounds after ``skip``): round = loop wall including the draft."""
    if not rec:
        return dict(rounds=0)
    adv = np.array([r["adv"] for r in rec])
    out = dict(
        rounds=len(rec),
        al=round(float(adv.mean()), 4),
        al_users=[round(float(x), 3) for x in adv.mean(0)],
        adv_hist=[int((adv == a).sum()) for a in range(1, int(adv.max()) + 1)],
        acc_mean=round(float(np.mean([r["acc"] for r in rec])), 4),
    )
    st = [r for r in rec[skip:] if r["loop_ms"] is not None]
    if st:
        med = lambda k: round(statistics.median(r[k] for r in st), 3)
        loop, ver, com, dr = med("loop_ms"), med("verify_ms"), med("commit_ms"), med("draft_ms")
        al_st = float(np.mean([r["adv"] for r in st]))
        out.update(
            steady=len(st),
            loop_ms=loop,
            verify_ms=ver,
            commit_ms=com,
            draft_ms=dr,
            sync_ms=med("sync_ms"),
            host_ms=round(loop - ver - com - dr, 3),
            al_steady=round(al_st, 4),
            tok_s_user=round(al_st / (loop / 1e3), 2),
            tok_s_users=[round(float(x) / (loop / 1e3), 2) for x in np.mean([r["adv"] for r in st], 0)],
        )
    return out


D_PROJECT = (
    3.315,
    5.04,
)  # ms: one tp rank of G-E2b v3 (a bound: no CCL, no merge) / the measured mesh drafter (ke_ge4 traced 17:50Z)


def project(s: dict, ds=D_PROJECT) -> dict:
    """tok/s/user of the steady rounds of ``summarize`` if the draft took ``D`` ms instead of the measured ``draft_ms``: round_D = loop_ms - draft_ms + D (verify, commit and host unchanged)."""
    if "loop_ms" not in s:
        return {}
    return {
        f"{d:g}": dict(round_ms=round(s["loop_ms"] - s["draft_ms"] + d, 3), tok_s_user=round(s["al_steady"] / ((s["loop_ms"] - s["draft_ms"] + d) / 1e3), 2))
        for d in ds
    }  # fmt: skip


# ---- the device parts ---------------------------------------------------------------------------------------------------------------------------------------
class SubmeshTapsFeed:
    """chip 0's copy of the five tap slots -> host -> five persistent [1, 1, 32, hidden] buffers on the drafter's device (the verify's mesh tensors and the drafter's 1 x 1 submesh are separate devices)."""

    def __init__(self, taps, dev, hidden: int):
        import torch

        import ttnn

        self.taps, self.h = taps, hidden
        self.slots = [
            ttnn.from_torch(
                torch.zeros(1, 1, 32, hidden),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=dev,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for _ in range(5)
        ]

    def __call__(self):
        import ttnn

        host = self.taps.read_host(0)  # [5, 32, hidden] bf16 (replicated: any chip)
        for i, s in enumerate(self.slots):
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(
                    host[i][:, : self.h]
                    .reshape(1, 1, 32, self.h)
                    .contiguous(),  # (crop: a no-op at the real hidden 2048; the smoke's tiny fixture is 512 wide)
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                ),
                s,
            )
        return self.slots


def traced_lockstep(base, warm: int = 2):
    """``LockstepDrafter`` whose ``_block`` (append + block of every rank) is ONE captured trace after ``warm`` eager steps; a failing capture is reported in ``trace_error`` and the drafter stays eager."""

    class Traced(base):
        trace_error = None

        def _block(self, taps):
            import ttnn

            self._n = getattr(self, "_n", 0) + 1
            if taps is None or self.trace_error or self._n <= warm and getattr(self, "_tid", None) is None:
                return super()._block(taps)
            if getattr(self, "_tid", None) is None:
                tid = None
                try:
                    tid = ttnn.begin_trace_capture(self.dev, cq_id=0)
                    hid = super()._block(taps)
                    ttnn.end_trace_capture(self.dev, tid, cq_id=0)
                except Exception as e:  # noqa: BLE001
                    if (
                        tid is not None
                    ):  # leave capture mode (a device left capturing would record, not run, every later op)
                        try:
                            ttnn.end_trace_capture(self.dev, tid, cq_id=0)
                            ttnn.release_trace(self.dev, tid)
                        except Exception:  # noqa: BLE001
                            pass
                    self.trace_error = (
                        f"{type(e).__name__}: {str(e).strip().splitlines()[0][:300] if str(e).strip() else ''}"
                    )
                    return super()._block(taps)
                self._tid, self._hid, self._taps_ids = tid, hid, [id(t) for t in taps]
            elif [id(t) for t in taps] != self._taps_ids:
                raise RuntimeError(
                    "traced drafter: the taps tensors changed since the capture (persistent buffers only)"
                )
            ttnn.execute_trace(self.dev, self._tid, cq_id=0, blocking=False)
            return self._hid

    return Traced


def build_drafter(mesh, a, say):
    """``LockstepDrafter`` of the real draft (g0/draft, the v3 default ``FusedOpts``) on a 1 x 1 submesh of chip 0 of ``mesh``; real target embedding / lm_head tables."""
    import torch

    import ttnn

    sys.path.insert(0, a.g0)
    import eval_al as E

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import DraftConfig
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import DraftFused, FusedOpts
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import LockstepDrafter
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw, shard_weights

    cfg, raw = DraftConfig.from_json(f"{a.g0}/draft"), load_raw(f"{a.g0}/draft")
    emb, head = (
        t.clone() for t in E.load_target_tables()
    )  # anonymous memory (the mmap'd safetensors view hangs ttnn.from_torch)
    dev = mesh.create_submesh(ttnn.MeshShape(1, 1))
    say("drafter submesh", dev)
    emb_t = ttnn.from_torch(
        emb.to(torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    tp, per, B = 4, cfg.vocab // 4, a.users
    opts = FusedOpts.from_spec(a.fused)
    ranks = [
        DraftFused(
            dev,
            shard_weights(raw, cfg, tp, r),
            cfg,
            lanes=B,
            embed=emb_t,
            lm_head_shard=head[r * per : (r + 1) * per],
            opts=opts,
        )
        for r in range(tp)
    ]
    dr = (traced_lockstep(LockstepDrafter) if a.trace_draft else LockstepDrafter)(ranks)
    say(f"drafter up: {tp} ranks on {dev}, opts {opts}, trace={a.trace_draft}")
    return dr, dev, cfg


DRAFT_WARM_DECODE = 12  # eager drafter steps after the first decode round before its traces are captured (the model's own captures: one per stage variant in the first decode rounds)


def draft_warm(a, batches, W: int) -> int:
    """Eager steps of the MESH drafter before its traces (A, B) are captured. D-738 capture-order rule: the verify model captures its traces in its first decode rounds (``generate_wide`` runs the prefill rounds eager), and a tensor
    allocated after a capture that is alive at that trace's replay can be overwritten by it (tt-metal's 'unsafe allocation'; the load_ring bug class): the drafter captures AFTER the model, and allocates nothing that outlives its capture
    (every tensor it holds across a replay is allocated at build, before the model's first capture). So: ``warm`` = the prefill rounds of the first batch (ring prefill; one drafter step each) + ``DRAFT_WARM_DECODE`` decode rounds;
    ``--draft-warm N`` overrides (0 = capture at once)."""
    if a.draft_warm >= 0:
        return a.draft_warm
    pre = -(-len(batches[0]["prompts"][0]) // W) if a.ring == "prefill" else 0
    return pre + DRAFT_WARM_DECODE


def tracker_lines(say):
    """TT_METAL_TRACE_ALLOC_TRACKING=1 (``draft.trackernotes``): the hazards (drafter-owned buffers alive at a replay, anything alive at a drafter replay but the model's by-design holders) and the model's own known post-capture buffers, with
    the allocating op / code site / holding names. Printed even when the run dies (the first lines of the log tell WHICH tensor).
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import trackernotes

    n = trackernotes.NOTES
    if not n.installed:
        return
    say(f"TRACKER flagged replays {n.flagged} hazard_replays {n.hazard_replays}")
    for line in n.hazards(6):
        say(f"TRACKER HAZARD {line}")
    for line in n.known():
        say(f"TRACKER known (verify model, by design) {line}")


def build_mesh(model, mesh, a, K, say):
    """The MESH drafter (see the module docstring): ``MeshDrafter`` of the real draft on the model's own ring mesh. ``a.drafter_embed`` = ``model`` shares ``model.parts.emb.table`` (replicated bf16 [vocab, hidden] on every chip),
    ``own`` uploads a private replicated table. Returns (drafter, mesh, cfg); the taps are ``model.taps.slots`` as they are.
    """
    sys.path.insert(0, a.g0)
    import eval_al as E

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.config import DraftConfig
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.dflash2f import FusedOpts
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.mesh import build_mesh_drafter
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.weights import load_raw

    cfg, raw = DraftConfig.from_json(f"{a.g0}/draft"), load_raw(f"{a.g0}/draft")
    emb, head = (
        t.clone() for t in E.load_target_tables()
    )  # anonymous memory (the mmap'd safetensors view hangs ttnn.from_torch)
    embed = model.parts.emb.table if a.drafter_embed == "model" else emb
    dr = build_mesh_drafter(
        mesh,
        raw,
        cfg,
        embed,
        head,
        tp=4,
        B=a.users,
        opts=FusedOpts.from_spec(a.fused),
        spmd=True,
        trace=a.trace_draft,
        warm=2,
        ks=(K,),
        merge=a.draft_merge,
        lane_rows=K + 1 if a.users > 4 else None,
    )
    dr.profile = True
    say(f"mesh drafter up: 1 SPMD rank on {mesh}, opts {dr.ranks[0].o}, embed={a.drafter_embed}, trace={a.trace_draft}")
    return dr, mesh, cfg


def run_batches(model, loop, batches, a, ti, rec, W) -> int:
    """The measured part of ``run`` (host tested with a fake model / drafter): every batch of ``batches`` (+ the cold-ring re-runs) through ``generate_wide`` with the drafter in the loop; per-batch / per-round records,
    the token gates against TI arm A / B (``ti`` = ``load_ti``: gated only when both arms exist), the pooled AL gate and the verdict line. Returns the exit code (0 / 1 / 4).
    """
    ti_ok = bool(ti.get("a")) and bool(ti.get("b")) and ti["a"]["meta"].get("prompt_len") in (a.prompt_len, 0, None)
    drafter = loop.dr
    kinds = [k for k in a.kinds.split(",") if k]
    pooled, gate_bad, first_tokens, main_rec, cold_pool = [], False, {}, {}, []
    info = getattr(a, "token_gate", "hard") == "info"  # the token gates are reported, they do not fail the run
    ids_ref = None
    if getattr(a, "tokens_ref", None):
        ids_ref = {int(k): v for k, v in json.load(open(a.tokens_ref)).items()}
    ids_out, ids_cmp = {}, []
    for bi, b in enumerate(batches + batches[: a.cold_quartets]):
        cold = bi >= len(batches)
        loop.ring = "cold" if cold else a.ring
        loop.rec = []
        t0 = time.perf_counter()
        res = model.generate_wide(b["prompts"], a.new_tokens, width=W, draft_hook=loop.hook, on_round=loop.on_round)
        wall = time.perf_counter() - t0
        s = summarize(loop.rec)
        if (
            cold
        ):  # the same prompts again with the ring cold: AL vs the main pass; tokens may differ only through near ties (the verify decides them)
            rec(ev="batch_cold", q=b["q"], kind=b["kind"], length=b["length"], al=s["al"], al_main=summarize(main_rec[b["q"]])["al"], tokens_equal_main=res.tokens == first_tokens[b["q"]],
                loop_ms=s.get("loop_ms"), draft_ms=s.get("draft_ms"))  # fmt: skip
            cold_pool.extend(loop.rec)
            continue
        first_tokens[b["q"]] = res.tokens
        main_rec[b["q"]] = list(loop.rec)
        for u, gi in enumerate(b["idx"]):
            ids_out[gi] = [int(t) for t in res.tokens[u]]
            if (
                ids_ref is not None and gi in ids_ref
            ):  # informational: this run's committed ids vs the reference cell's (the same prompt)
                n = min(len(ids_out[gi]), len(ids_ref[gi]))
                div = next((i for i in range(n) if ids_out[gi][i] != ids_ref[gi][i]), None)
                ids_cmp.append(dict(prompt=gi, compared=n, equal=div is None, first_div=div))
        if ids_ref is not None:
            rec(ev="ids_ref", q=b["q"], prompts=[c for c in ids_cmp if c["prompt"] in b["idx"]])
        gates = []
        for u, gi in enumerate(b["idx"]):
            if not ti_ok:
                gates.append(dict(user=u, prompt=gi, ok=None))
                continue
            mism = [m for m in ti["b"].get("mismatches", []) if m.get("user") == gi]
            gates.append(
                dict(user=u, prompt=gi, **token_gate(res.tokens[u], ti["a"]["tokens"][gi], mism, a.new_tokens))
            )
        bad = [g for g in gates if g["ok"] is False]
        gate_bad |= bool(bad)
        pooled.extend(loop.rec)
        rec(ev="batch", i=bi, q=b["q"], kind=b["kind"], length=b["length"], prompts=b["idx"], wall_s=round(wall, 2), prefill_s=round(res.prefill_s, 2),
            prefill_rounds=loop.prefill_rounds, prefill_draft_s=round(loop.pre_draft_s, 2), decode_s=round(res.rounds_s, 2),
            token_gate=gates, trace_error=getattr(drafter, "trace_error", None), **s)  # fmt: skip
        if a.rounds_out:
            with open(a.rounds_out, "a") as f:
                for r in loop.rec:
                    al = float(np.mean(r["adv"]))
                    host = (
                        None
                        if r["loop_ms"] is None
                        else round(r["loop_ms"] - r["verify_ms"] - r["commit_ms"] - r["draft_ms"], 3)
                    )
                    tps = None if not r["loop_ms"] else round(al / (r["loop_ms"] / 1e3), 2)
                    f.write(
                        json.dumps(
                            dict(batch=bi, q=b["q"], kind=b["kind"], host_ms=host, al=round(al, 3), tok_s_user=tps, **r)
                        )
                        + "\n"
                    )
    tot = summarize(pooled)
    if cold_pool:
        main_same = [r for q in {b["q"] for b in batches[: a.cold_quartets]} for r in main_rec[q]]
        rec(ev="cold_loss", quartets=a.cold_quartets, al_main=summarize(main_same)["al"], al_cold=summarize(cold_pool)["al"],
            loss_pct=round(100 * (1 - summarize(cold_pool)["al"] / summarize(main_same)["al"]), 2))  # fmt: skip
    al_ok = tot.get("al", 0.0) >= a.al_gate
    if getattr(a, "tokens_out", None):
        json.dump(ids_out, open(a.tokens_out, "w"))
    fail_tokens = gate_bad and not info
    split = (
        drafter.prof_summary() if hasattr(drafter, "prof_summary") else None
    )  # the mesh drafter's host split of a round (enqueue A, read + merge + stage, enqueue B)
    ids_ok = None if not ids_cmp else all(c["equal"] for c in ids_cmp)
    proj = project(tot)
    proj_txt = (
        "; tok/s/user if D were " + ", ".join(d + " ms: " + str(v["tok_s_user"]) for d, v in proj.items())
        if proj
        else ""
    )
    rec(ev="verdict", draft_split_ms=split, drafter=getattr(a, "drafter", "lockstep"), pooled=tot, projection=proj, al_gate=a.al_gate, al_ok=al_ok, tokens_ok=None if not ti_ok else not gate_bad, token_gate="info" if info else "hard",
        ids_ref_ok=ids_ok, ids_ref_prompts=len(ids_cmp), trace_error=getattr(drafter, "trace_error", None), trace_unsafe=list(getattr(drafter, "trace_unsafe", (0, []))), trace_known=list(getattr(drafter, "trace_known", [])), draft_merge=getattr(a, "draft_merge", "host"), merge_mismatch=getattr(drafter, "merge_mismatch", None), merge_diff=getattr(drafter, "merge_diff", None), traces_live=getattr(drafter, "traces_live", None),
        line=f"G2 {'PASS' if al_ok and not fail_tokens else 'FAIL'}: pooled AL {tot.get('al')} (gate >= {a.al_gate}) on {len(batches)} quartets ({','.join(kinds) or 'all'}), ring={a.ring}, "
        f"round {tot.get('loop_ms')} ms = verify {tot.get('verify_ms')} + commit {tot.get('commit_ms')} + draft {tot.get('draft_ms')} ({'mesh drafter: D' if getattr(a, 'drafter', 'lockstep') == 'mesh' else 'serial lockstep'}) + host {tot.get('host_ms')}, tok/s/user {tot.get('tok_s_user')}; "
        f"tokens vs TI arm A/B: {'n/a (no arm files)' if not ti_ok else (('DIFFER (informational)' if info else 'FAIL') if gate_bad else 'equal')}"
        + ("" if ids_ok is None else f"; ids vs the reference cell: {'equal' if ids_ok else 'DIFFER (informational)'} on {len(ids_cmp)} prompts")
        + proj_txt)  # fmt: skip
    return 4 if fail_tokens else (0 if al_ok else 1)


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--users", type=int, default=4)
    ap.add_argument("--prompts-file", default=f"{G0}/ti_prompts_v1.json")
    ap.add_argument(
        "--kinds",
        default="agentx",
        help="comma list of quartet kinds of the TI file (agentx gsm8k code long-context), '' = all",
    )
    ap.add_argument("--first", type=int, default=0, help="first quartet (of the selected kinds)")
    ap.add_argument(
        "--quartets", type=int, default=None, help="how many quartets (batches of 4); default all of the kind"
    )
    ap.add_argument(
        "--prompt-len",
        type=int,
        default=0,
        help="0 = verbatim (mixed lengths, the TI v2 files); N: cut to N ids and drop shorter prompts (ti_ab v1)",
    )
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--context", type=int, default=0, help="0 = derived (longest prompt + tokens + 48, up to 256)")
    ap.add_argument("--ring", choices=("prefill", "cold"), default="prefill")
    ap.add_argument(
        "--cold-quartets",
        type=int,
        default=0,
        help="after the main pass, re-run the first N batches with the cold ring (the prompt never reaches the draft): the cold AL loss of K-I on silicon",
    )
    ap.add_argument(
        "--drafter",
        choices=("lockstep", "mesh"),
        default="lockstep",
        help="lockstep: the 4 tp ranks serial on a 1 x 1 submesh of chip 0 (taps bounced through the host); mesh: K-E phase 3, one SPMD rank on the model's own ring (see the docstring)",
    )
    ap.add_argument(
        "--draft-merge",
        default=os.environ.get("QWEN4_DRAFT_MERGE", "host"),
        choices=["host", "dev", "check", "devk", "checkk"],
        help="mesh drafter, D-738 2b (``draft/devmerge.py``): the per-chip top-16 merge on the host (measured) / on the device (all_gather + one top-k, trace A ends with trace B's inputs) / 'check' = host merge feeds B, the device merge is compared with it every round (merge_mismatch); env QWEN4_DRAFT_MERGE sets the default (a window's XENV)",
    )
    ap.add_argument(
        "--drafter-embed",
        choices=("model", "own"),
        default="model",
        help="mesh drafter: share model.parts.emb.table or upload its own replicated copy",
    )
    ap.add_argument(
        "--fused",
        default=os.environ.get("QWEN4_DRAFT_FUSED", "v3"),
        help="FusedOpts spec of the draft ranks (dflash2f.FusedOpts.from_spec); default: env QWEN4_DRAFT_FUSED (D-749: the window passes the drafter flags this way)",
    )
    ap.add_argument(
        "--trace-draft",
        action="store_true",
        help="capture the append + block of the 4 ranks in one trace (after 2 eager steps)",
    )
    ap.add_argument(
        "--ti-dir", default=TI_DIR, help="K-A's TI arm files (arm_a.json / arm_b.json); absent = no token gate"
    )
    ap.add_argument("--al-gate", type=float, default=AL_GATE)
    ap.add_argument(
        "--token-gate",
        choices=("hard", "info"),
        default="hard",
        help="hard: tokens != TI arm A (before arm B's first mismatch) fail the run (rc 4); info: reported only",
    )
    ap.add_argument(
        "--tokens-out",
        default=None,
        help="write the committed ids of every main-pass prompt (json {prompt index: ids})",
    )
    ap.add_argument(
        "--tokens-ref",
        default=None,
        help="compare this run's ids with such a file (informational ``ids_ref`` records + the verdict)",
    )
    ap.add_argument("--g0", default=G0)
    ap.add_argument("--trace-mb", type=int, default=768)
    ap.add_argument(
        "--draft-warm",
        type=int,
        default=-1,
        help="mesh drafter: eager steps before its traces are captured (-1 = after the model's first decode rounds, see draft_warm)",
    )
    ap.add_argument(
        "--no-quiesce",
        action="store_true",
        help="lockstep drafter: skip mesh.quiesce_devices() at the verify <-> drafter hand-offs (default: on; tt-metal allows ONE MeshDevice per hardware CQ at a time)",
    )
    ap.add_argument(
        "--no-model-trace",
        action="store_true",
        help="host smoke on a MOCK cluster only (trace capture segfaults there): the verify model runs eager (use_trace=False)",
    )
    ap.add_argument("--l1-small", type=int, default=4096)
    ap.add_argument("--torch-threads", type=int, default=1)
    ap.add_argument("--no-prompts-sha", action="store_true")
    ap.add_argument("--out", default=None, help="append every record as one json line")
    ap.add_argument(
        "--rounds-out",
        default=None,
        help="one json line per decode round: draft / verify / commit / host ms, accepted per user, AL, tok/s/user",
    )
    return ap.parse_args(argv)


def run(a) -> int:
    import torch

    import ttnn
    from models.demos.blackhole.qwen4_35b_a3b.demo import decode_demo as dd
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_p3
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model as M
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan as WP
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_wide import MtpWideModel

    torch.set_num_threads(a.torch_threads)

    def rec(**k):
        print(json.dumps(k), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(k) + "\n")

    def say(*s):
        print("  ", *s, flush=True)

    for k, v in PLAN_ENV:  # D-733: the plan-of-record verify loop (exported values win; the window exports them too)
        os.environ.setdefault(k, v)
    W = WP.width_from_env()
    if W is None:
        raise SystemExit("QWEN4_WIDE=<W> must be set (8: K = 7)")
    K, B = W - 1, a.users
    if (
        B > 4 and B * W != 32
    ):  # D-759: B = 8 -> W = 4 (K <= 3), B = 16 -> W = 2 (K = 1): B * W fills the 32-row verify tile
        raise SystemExit(f"--users {B} needs QWEN4_WIDE={32 // B} (B * W = 32), got W={W}")
    if B != 4:
        raise SystemExit("G2 v1: B = 4 (the drafter packs 8 B rows into the 32-row tile)")
    if os.environ.get("QWEN4_DFL_TAPS") != "1":
        raise SystemExit("QWEN4_DFL_TAPS=1 is required (the drafter reads the tap slots)")
    raw = open(a.prompts_file, "rb").read()
    if (
        not a.no_prompts_sha
        and a.prompts_file == f"{G0}/ti_prompts_v1.json"
        and hashlib.sha256(raw).hexdigest() != PROMPTS_SHA
    ):
        raise SystemExit("ti_prompts_v1.json: sha256 differs from K-A's (D-726)")
    prompts = json.loads(raw)
    meta = json.load(open(Path(a.prompts_file).with_name(Path(a.prompts_file).stem + "_meta.json")))
    if (
        a.prompt_len
    ):  # ti_ab v1: the first prompts of >= N ids, cut to N (indices are into the kept list, as arm A / B saw them)
        prompts = [p[: a.prompt_len] for p in prompts if len(p) >= a.prompt_len]
        meta = dict(meta, quartets=[dict(kind="all", length=a.prompt_len)] * (len(prompts) // 4))
    kinds = (
        [] if a.prompt_len else [k for k in a.kinds.split(",") if k]
    )  # (--prompt-len rebuilds the quartets: one kind)
    batches = select_quartets(prompts, meta, kinds, a.first, a.quartets)
    context = a.context or context_for(batches, a.new_tokens)
    ti = load_ti(a.ti_dir)
    ti_ok = bool(ti.get("a")) and ti["a"]["meta"].get("prompt_len") in (a.prompt_len, 0, None) and bool(ti.get("b"))
    gdn_p3.configure()  # BEFORE gdn_step is imported (its P3 preset is read at import): the mock smoke caught the import-first order
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step

    M.apply_lever_defaults(B, v2=True, ring=True)
    kernel_real = bool(gdn_step.KERNEL_REAL)
    if not kernel_real and os.environ.get("QWEN4_WIDE_GDN") == "chunk":
        raise SystemExit("gdn_step.KERNEL_REAL is False: the census stub's tokens are not the serial path's")
    mesh, ms, hooks = dd.open_ring(a)
    model = loop = ddev = None
    try:
        opts = M.ModelOptions(
            live=B,
            context=context,
            split_trace=True,
            use_trace=not a.no_model_trace,
            share_qsa_inputs=True,
            ple_mode=os.environ.get("QWEN4_PLE_MODE", "mmap"),
            ple_warm=os.environ.get("QWEN4_PLE_WARM", "1") == "1",
            mtp_lanes=True,
            ring_devices=len(dd.RING_CHIPS),
            mesh_chips=dd.RING_CHIPS,
        )
        kw = dict(
            chip=dd.RING_CHIPS[0],
            layer_ids=list(range(a.layers or dd.CFG.num_hidden_layers)),
            options=opts,
            hooks=hooks,
            log=lambda s: print("  " + s, flush=True),
        )
        kw.update(msl.ring_factories(ms, draft=False))
        ms.install()
        try:
            model = MtpWideModel(mesh, dd.CFG, a.root or dd.ROOT, **kw)
        finally:
            ms.uninstall()
        model.phase_s = {}
        rec(ev="built", build_s=round(model.build_s, 1), B=B, W=W, K=K, context=context, quartets=len(batches), kinds=kinds, ring=a.ring, kernel_real=kernel_real,
            gdn=os.environ.get("QWEN4_WIDE_GDN", "serial"), plan_env={k: os.environ.get(k) for k, _ in PLAN_ENV}, ti_refs=ti_ok, fused=a.fused, trace_draft=a.trace_draft, drafter=a.drafter)  # fmt: skip
        if a.drafter == "mesh":
            drafter, ddev, dcfg = build_mesh(model, mesh, a, K, say)
            drafter.warm = draft_warm(a, batches, W)
            say(f"mesh drafter: traces captured after {drafter.warm} eager steps (trace={a.trace_draft})")
            feed = None  # the slots of the verify model ARE the drafter's taps (same mesh, no host hop)
        else:
            drafter, ddev, dcfg = build_drafter(mesh, a, say)
            feed = SubmeshTapsFeed(model.taps, ddev, dcfg.hidden)
        sync = None if a.drafter == "mesh" or a.no_quiesce else mesh.quiesce_devices
        loop = DraftInLoop(model, drafter, K, B, ring=a.ring, taps_feed=feed, sync=sync).install()
        try:
            return run_batches(model, loop, batches, a, ti, rec, W)
        finally:
            tracker_lines(say)
    finally:
        if loop is not None:
            loop.uninstall()
        if model is not None:
            model.close()
        msl.MeshSlices.reset_programs()
        if (
            ddev is not None and ddev is not mesh
        ):  # the parent and its drafter submesh both used cq 0 of chip 0: drain + reset them or the parent's close throws ('cq is in use by child submesh')
            mesh.quiesce_devices()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


def main(argv=None) -> int:
    import faulthandler
    import signal

    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
    return run(parse(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    sys.exit(main())
