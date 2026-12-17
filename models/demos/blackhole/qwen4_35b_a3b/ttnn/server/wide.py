# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-F (DFLASH2_PLAN 3.7): the K-draft generalisation of the plugin adapter, behind ``QWEN4_DFL_K=<K>`` (default off: unset / '' / '0' = today's width-2 path, untouched).

Pure Python + numpy (no ttnn / torch import), so the host tests and ``spec_plan`` (config time, no devices) can use it.  The adapter (``adapter.py``) calls everything here through the module (``wide.f(...)``), never ``from wide import f``.

Contract with the plugin (read from vllm_tt_plugin, SPEC_DECODE_CONTRACT.md 4-4g; the plugin is NOT changed):
* the verify block is ``[B, 1 + K]``: column 0 = the row's last committed token at its position ``p``, columns 1..nv = its drafts at ``p + 1 .. p + nv``, the columns past ``nv`` = PLACEHOLDER (-1) / position -1.  ``nv`` in [0, K]
  (< K when the drafter offered less, the scheduler budgeted less, ``SpecPlan.draft_cap(live rows)`` cut it, or the row just joined: nv 0);
* the plugin walks acceptance on the host (``accept_greedy_drafts``), so ``accepted_counts`` handed to ``propose_draft_tokens`` is the committed token count ``c = 1 + a`` of this round, a = accepted drafts in [0, nv]: ``c`` in [1, nv + 1];
* ``propose_draft_tokens(K, committed [B, 1+K], positions, counts [B])`` is called after every verify with the verify's rows (padding rows included); the adapter commits the model by ``c`` rows and returns ``[B, K]`` drafts + ``num_valid``.

Model-side interface (what K-B / K-A / K-H implement; the host tests stub it): ``model.wide_widths`` (compiled round widths, ascending, the last = 1 + K), ``model.round_wide(x, d, pos, width) -> WideOut`` and
``model.commit_wide(pos, adv)`` (advance every lane's state by ``adv`` rows, adv in [1, width]; an idle lane gets 1).  Drafter interface (K-E implements; stub in tests): ``drafter.propose(ro, adv, live, K) -> DraftResult``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import numpy as np

ENV = "QWEN4_DFL_K"  # K drafts per verify (width W = 1 + K); unset / '' / '0' = off
ENV_DRAFTER = "QWEN4_DFL_DRAFTER"  # 1 with QWEN4_DFL_K=1: W = 2 fed by the Dflash2 drafter (the only width a B = 16 tile holds), not by the in-model MTP head
ENV_KBR = "QWEN4_DFL_KBR"  # optional per-concurrency draft cap, "max_rows:k,..." ascending ("4:7,8:3" = K 7 up to 4 live rows, 3 up to 8): ``SpecPlan.k_by_rows``
TILE_ROWS = 32  # one verify round holds B x W rows in the 32-row tile (B = 4: W <= 8, B = 8: W <= 4, B = 16: W <= 2)


def dfl_k(environ=None):
    """K from ``QWEN4_DFL_K``; None = off."""
    raw = str((os.environ if environ is None else environ).get(ENV, "")).strip()
    if raw in ("", "0"):
        return None
    try:
        k = int(raw)
    except ValueError:
        k = 0
    if k < 1:
        raise ValueError(f"{ENV}={raw!r}: an integer number of drafts K >= 1 (unset or 0 = off)")
    return k


def spec_k(environ=None):
    """K of the drafter-fed served round (the K-draft model: no MTP head, the mesh drafter, 10 pool layers): ``QWEN4_DFL_K`` >= 2, or K = 1 with ``QWEN4_DFL_DRAFTER=1``; None = today's MTP / flag off.  The one predicate every K-S server site asks."""
    env = os.environ if environ is None else environ
    k = dfl_k(env)
    if k is None or (k == 1 and str(env.get(ENV_DRAFTER, "0")).strip() != "1"):
        return None
    return k


def rows_limit() -> int:
    """Verify rows a round may hold: 32 (the tile), 64 / 128 behind ``QWEN4_WIDE_ROWS64`` / ``QWEN4_WIDE_ROWS128`` (D-796, ``dfl.iface.max_rows``)."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface

    return iface.max_rows()


def k_max(B) -> int:
    """The most drafts a batch of B users can verify: B x (1 + K) rows must fit the verify rows (one tile, or 2 / 4 with the multi-tile flags)."""
    return max(0, rows_limit() // int(B) - 1)


def required_extra(K) -> int:
    """Rows past a request's last token the decode may write: the W = 1 + K rows of the last round (``paged_kv.EXTRA`` is 2 = W at K = 1; K-D raises it from this flag)."""
    return 1 + int(K)


def parse_kbr(raw, K, B):
    """``"4:7,8:3"`` -> ((4, 7), (8, 3)); '' / None -> (); ValueError when it is not what ``SpecPlan.k_by_rows`` accepts (ascending positive max_rows, 1 <= k <= K, the largest k = K, the last max_rows >= B)."""
    if raw is None or not str(raw).strip():
        return ()
    try:
        table = tuple((int(a), int(b)) for a, b in (e.split(":") for e in str(raw).split(",")))
    except ValueError as e:
        raise ValueError(f"{ENV_KBR}={raw!r}: 'max_rows:k,...' integers ({e})") from e
    prev = 0
    for rows, k in table:
        if rows <= prev:
            raise ValueError(f"{ENV_KBR}={raw!r}: max_rows must be positive and strictly ascending")
        if not 1 <= k <= K:
            raise ValueError(f"{ENV_KBR}={raw!r}: k must be in [1, K={K}], got {k}")
        prev = rows
    if max(k for _, k in table) != K:
        raise ValueError(f"{ENV_KBR}={raw!r}: the largest k must be K={K} (SpecPlan.effective_k)")
    if table[-1][0] < B:
        raise ValueError(f"{ENV_KBR}={raw!r}: the last max_rows must reach max_num_seqs={B}")
    return table


@dataclass
class WideOut:
    """One K-draft round's output, lane order.  ``y`` [B, width] = the target's argmax at each of the ``width`` rows (row j = the choice after consuming rows 0..j); ``ctx_after`` [B, width + 1, C] = the PLE n-gram contexts after
    n consumed tokens (None without PLE); ``taps`` = opaque (K-G: the tap rows the drafter consumes); ``drafts_by_adv`` [B, width, K] = drafts computed inside the round for every commit length (an in-round drafter, K = 1 MTP);
    ``device_adv`` [B] = the commit length the device's own verdict gives (honouring the round's num_valid): checked against the plugin's count, which stays the source in stage 1.
    """

    y: Any
    width: int
    ctx_after: Any = None
    taps: Any = None
    drafts_by_adv: Any = None
    device_adv: Any = None


@dataclass
class DraftResult:
    """``ids`` [B lanes, K]; ``num_valid`` [B lanes] in [0, K] or None (= K on every live lane): a drafter with low confidence on a lane offers fewer."""

    ids: Any
    num_valid: Any = None


class InRoundDrafter:
    """The drafts were computed inside the round for each commit length: pick the one of the committed length (today's ``where(acc, d1, d0)``, K-generic)."""

    def propose(self, ro, adv, live, K):
        d = np.asarray(ro.drafts_by_adv)
        return DraftResult(ids=d[np.arange(d.shape[0]), np.asarray(adv) - 1])


class WideState:
    """What the adapter holds when the flag is on: K, the draft-cap table, the model's compiled widths, the drafter, the runtime ceiling."""

    def __init__(self, B, K, model, drafter=None, kbr=None):
        B, K = int(B), int(K)
        if K > k_max(B):
            raise ValueError(
                f"{ENV}={K}: B={B} users x {1 + K} rows = {B * (1 + K)} > the {rows_limit()}-row tile limit (K <= {k_max(B)})"
            )
        missing = [n for n in ("wide_widths", "round_wide", "commit_wide") if not hasattr(model, n)]
        if missing:
            raise ValueError(
                f"{ENV}={K}: the model has no {missing}: the K-draft round / commit are K-H / K-A / K-B (DFLASH2_PLAN 3.3 - 3.7); this build serves the width-2 round only (unset {ENV})"
            )
        widths = tuple(sorted(int(w) for w in model.wide_widths))
        if not widths or widths[0] < 1 or widths[-1] != 1 + K or len(set(widths)) != len(widths):
            raise ValueError(
                f"{ENV}={K}: model.wide_widths {widths} must be distinct widths >= 1 whose largest is 1 + K = {1 + K}"
            )
        drafter = drafter if drafter is not None else getattr(model, "drafter", None)
        if drafter is None or not callable(getattr(drafter, "propose", None)):
            raise ValueError(
                f"{ENV}={K}: no drafter (pass drafter= or give the model a .drafter with propose(ro, adv, live, K))"
            )
        self.B, self.K, self.widths, self.drafter = B, K, widths, drafter
        # optional model capabilities (attributes; absent = False): fold the previous commit into the next round (``round_wide(commit=(pos, adv))``), split a round into launch / read with a host window between,
        # take the packed feed block (``feed=FeedStage``), prefetch the candidate tables of the next round inside that window
        self.folds, self.split, self.feeds = (
            bool(getattr(model, n, False)) for n in ("commit_folds", "split_round", "takes_feed")
        )
        self.prefetch = self.feeds and callable(getattr(model, "prefetch_candidates", None))
        # ``commit_live`` (K-A G-A1, the real chunked round): the commit carries the round's live-lane mask, ``commit_wide(pos, adv, live)`` / ``commit=(pos, adv, live)``: an idle / padding lane replays no record
        self.commit_live = bool(getattr(model, "commit_live", False))
        if self.split and not all(callable(getattr(model, n, None)) for n in ("launch_wide", "read_wide")):
            raise ValueError(f"{ENV}={K}: model.split_round without launch_wide / read_wide")
        self.timer = None  # ``RoundTimer`` under QWEN4_STEP_TIMING=1 (the adapter sets it)
        self.kbr = parse_kbr(os.environ.get(ENV_KBR) if kbr is None else kbr, K, B)
        self.ceiling = K  # the runtime "use fewer drafts" bound (``Qwen4MTPForCausalLM.set_draft_ceiling``), applied to every proposal
        self.adv_hist = np.zeros(
            K + 2, dtype=np.int64
        )  # rounds per committed length (index = adv; live lanes only): the tokens/round/user of a window
        self.width_hist = {w: 0 for w in widths}

    def cap(self, live_rows) -> int:
        """``SpecPlan.draft_cap`` (the plugin applies it to the NEXT step's live rows) and the runtime ceiling."""
        k = self.K
        if self.kbr:
            k = next((k for rows, k in self.kbr if live_rows <= rows), None)
            if k is None:
                raise ValueError(f"{ENV_KBR} {self.kbr} does not cover {live_rows} live rows")
        return min(k, self.ceiling)


def pick_width(widths, need) -> int:
    """The smallest compiled round width that holds ``need`` rows (1 + the largest num_valid among the live rows)."""
    return next(w for w in widths if w >= need)


def offered(live, nv, K):
    """[B, K] bool: the real draft columns of the verify block (live row, column j < num_valid_drafts); every other column is the plugin's PLACEHOLDER / -1 padding."""
    return np.asarray(live)[:, None] & (np.arange(K)[None, :] < np.asarray(nv)[:, None])


def select_ctx(ctx_after, adv):
    """The PLE n-gram contexts of each lane after ``adv`` consumed tokens: ctx_after [B, width + 1, C] -> [B, C]."""
    return np.asarray(ctx_after)[np.arange(len(adv)), adv]


def commit_lengths(accepted_counts, live, nv):
    """ADV per row (row order): the committed token count of the round, in [1, nv + 1] on a live row; 1 on a padding row (its dummy round advances one row).  The plugin walks acceptance, so a count above
    ``nv + 1`` is a desync, not a case to clamp."""
    ac = np.asarray(accepted_counts, dtype=np.int64)
    adv = np.where(live, ac, 1)
    over = live & (adv > np.asarray(nv, dtype=np.int64) + 1)
    if over.any():
        raise ValueError(
            f"accepted_counts {ac[over].tolist()} exceed 1 + num_valid_drafts {(np.asarray(nv)[over] + 1).tolist()} on rows {np.flatnonzero(over).tolist()}"
        )
    return adv


def scatter(rows_vals, lane_of_row, fill=0):
    """Row-order values [B, ...] -> physical-lane order (row r lands on lane ``lane_of_row[r]``): the lanes of the round that ran (the table cannot move between decode_forward and propose)."""
    rows_vals = np.asarray(rows_vals)
    out = np.full_like(rows_vals, fill)
    out[np.asarray(lane_of_row)] = rows_vals
    return out


def gather(lane_vals, lane_of_row):
    """Physical-lane order -> row order of the round that ran."""
    return np.asarray(lane_vals)[np.asarray(lane_of_row)]


def check_committed_is_the_models_prefix(committed, adv_row, y_rows, live):
    """The plugin's committed block must be the verify's own argmax prefix (its walk only truncates it): a mismatch means the rows / lanes / counts of the two sides disagree.  One vectorised compare (no per-row loop)."""
    ct, y = np.asarray(committed, dtype=np.int64), np.asarray(y_rows, dtype=np.int64)
    n = min(ct.shape[1], y.shape[1])
    bad = live[:, None] & (np.arange(n)[None, :] < np.asarray(adv_row)[:, None]) & (ct[:, :n] != y[:, :n])
    if bad.any():
        r = int(np.flatnonzero(bad.any(axis=1))[0])
        k = int(adv_row[r])
        raise ValueError(
            f"row {r}: the plugin committed {ct[r, :k].tolist()}, the verify argmax prefix is {y[r, :k].tolist()}"
        )


def check_device_adv(device_adv, adv_lane, live_lane):
    """Stage 1 keeps the plugin's ``accepted_counts`` as the commit source; a model that also computes the verdict on the device (``WideOut.device_adv`` [B lanes], honouring the round's num_valid) must agree on every live lane."""
    bad = np.asarray(live_lane) & (np.asarray(device_adv, dtype=np.int64) != np.asarray(adv_lane))
    if bad.any():
        raise ValueError(
            f"device ADV {np.asarray(device_adv)[bad].tolist()} != the plugin's accepted_counts {np.asarray(adv_lane)[bad].tolist()} on lanes {np.flatnonzero(bad).tolist()}"
        )


# ---------------------------------------------------------------------------------------------------------------------------- feeds (host staging of one round's inputs)
PACK_FIELDS = ("x", "pos", "adv_prev", "live", "nv")  # int32 columns of ``FeedStage.packed``, then d_0 .. d_{width-2}


def pack_feed(x, pos, adv_prev, live, nv, d):
    """ONE int32 [B, 5 + width - 1] block holding every small host feed of a round (the token ids, the position, the commit length the round starts by applying, the live flag, num_valid, the drafts): one upload per round.
    Everything per-row-of-the-window (row positions, masks, tables) is DERIVED from (pos, adv_prev, nv) on the device: the host cost per extra row is zero, the block grows by one int32 per user and extra row.
    """
    d = np.asarray(d)
    out = np.empty((len(x), len(PACK_FIELDS) + d.shape[1]), dtype=np.int32)
    out[:, : len(PACK_FIELDS)] = np.stack([x, pos, adv_prev, np.asarray(live, dtype=np.int64), nv], axis=1)
    out[:, len(PACK_FIELDS) :] = d
    return out


def candidates(x, d, pos, ctx0, width):
    """Everything about the NEXT round's inputs that is known before this round's result (host-only: runs while the device round runs): ``cand_pos`` [width, B] = the position of the next x if the round commits a = 1 .. width
    rows; ``cand_ctx`` [B, width + 1, C] = the PLE n-gram context after n consumed tokens (x, then the drafts; the accepted prefix IS the drafts, only the last committed token is unknown) from the lanes' committed context
    ``ctx0`` [B, C].  The model need not return its own ``ctx_after`` then; if it does the two must agree."""
    toks = np.concatenate([np.asarray(x)[:, None], np.asarray(d)], axis=1)[:, :width]
    hist = np.concatenate([np.asarray(ctx0), toks], axis=1)
    idx = np.arange(width + 1)[:, None] + np.arange(hist.shape[1] - toks.shape[1])[None, :]
    return np.asarray(pos)[None, :] + np.arange(1, width + 1)[:, None], hist[:, idx]


@dataclass
class FeedStage:
    """What the adapter hands a model that ``takes_feed``: the packed block of this round, the candidate arrays of the next (filled inside the overlap window), and the model's own prefetch object for the next round's tables
    (``model.prefetch_candidates(stage)``; ``prefetched_adv`` / ``prefetched_ok`` [B lanes] say which candidate each lane continues with and whether the lane's actual position equals it: a joined lane or a row the plugin
    moved is not ok and the model builds its tables from ``packed``)."""

    packed: Any
    width: int
    cand_pos: Any = None
    cand_ctx: Any = None
    prefetched: Any = None
    prefetched_adv: Any = None
    prefetched_ok: Any = None
    prefetched_next: Any = None  # filled by the adapter inside the overlap window: ``model.prefetch_candidates(stage)``, handed to the NEXT round as ``prefetched``


class RoundTimer:
    """``QWEN4_STEP_TIMING=1`` (profiling only): where one K-draft step's wall time goes, by (live users n, round width W), in the fields of the width-2 step timer (A = decode_forward, B = the plugin's verify walk, C = propose, D = scheduler + input
    prep, P = the period) plus the host split and the PER-ROW host cost: rows = n x W verify rows of the round, ``us/row`` = the component / rows.  Host components: build (validation + feeds before the launch), model (the round call: model feeds
    + device + read, or the model's own ``timing`` dict), overlap (the host work inside the launch / read window), commit, draft, pack (after the drafter: drafts -> the plugin's tensors).  ``table()`` returns the medians per (n, W) and
    the least-squares slope of each host component over rows (us per extra row), the number G-W0 / W-B0 read."""

    COMPS = ("build", "model", "overlap", "walk", "commit", "draft", "pack", "sched")
    HOST = (
        "build",
        "overlap",
        "commit",
        "pack",
    )  # the adapter-controlled host work; the model's feeds and the drafter are read from ``model``

    def __init__(self, clock, log=None, every=400):
        self.clock, self.log, self.every = clock, log, every
        self.t, self.rows, self.done = {}, {}, 0
        self.by_split = (
            {}
        )  # (n, W, (live lanes of pair 0, of pair 1)) -> [step dict with the model's host phases]: the k7 cliff probe (D-804) needs the pair split, n alone hides it

    def mark(self, k, n=None, width=None, split=None, phases=None):
        now = self.clock()
        t = self.t
        if k == "df_in":
            if "pr_out" in t and "n" in t:  # a complete step
                c = {
                    "build": t["launch"] - t["df_in"], "model": t["read"] - t["launch"] - t.get("overlap", 0.0), "overlap": t.get("overlap", 0.0), "walk": t["pr_in"] - t["df_out"],
                    "commit": t["pr_commit"] - t["pr_in"], "draft": t["pr_draft"] - t["pr_commit"], "pack": t["pr_out"] - t["pr_draft"], "sched": now - t["pr_out"],
                }  # fmt: skip
                c["out"] = t["df_out"] - t["read"]
                c["P"] = now - t["df_in"]
                self.rows.setdefault((t["n"], t["width"]), []).append(c)
                if t.get("split") is not None:
                    self.by_split.setdefault((t["n"], t["width"], t["split"]), []).append(c | t.get("phases", {}))
                self.done += 1
                if (
                    self.log is not None
                    and os.environ.get("QWEN4_STEP_TIMING_RAW") == "1"
                    and t.get("split") is not None
                ):  # one line per step (cliff probe: exact per-cell medians)
                    self.log(
                        "[qwen4] wide step raw n=%d pairs=%d/%d model=%.3f%s",
                        t["n"],
                        *t["split"],
                        1e3 * c["model"],
                        "".join(f" {k}={1e3 * m:.3f}" for k, m in t.get("phases", {}).items()),
                    )
                if self.log is not None and self.done % self.every == 0:
                    self.report()
            self.t = {"df_in": now}
        else:
            t[k] = now
            if n is not None:
                t["n"], t["width"] = n, width
                t["split"], t["phases"] = split, {"ph_" + k_: v for k_, v in (phases or {}).items()}

    def span(self, name, a, b):
        self.t[name] = self.t.get(name, 0.0) + (b - a)

    def table(self, min_steps=10):
        """{(n, W): {component: median seconds, 'steps': count, 'rows': n * W}} and the slopes {component: seconds per extra row} over the groups (None below two distinct row counts)."""
        med = {}
        for key, v in self.rows.items():
            if len(v) >= min_steps:
                med[key] = {k: sorted(c[k] for c in v)[len(v) // 2] for k in v[0]} | {
                    "steps": len(v),
                    "rows": key[0] * key[1],
                }
        slopes = {}
        for comp in (*self.COMPS, "out", "P"):
            pts = [(m["rows"], m[comp]) for m in med.values()]
            if len({r for r, _ in pts}) >= 2:
                xs, ys = np.array([r for r, _ in pts], float), np.array([y for _, y in pts], float)
                slopes[comp] = float(np.polyfit(xs, ys, 1)[0])
        return med, slopes

    def report(self):
        med, slopes = self.table()
        for (n, w), m in sorted(med.items()):
            host = sum(m[c] for c in self.HOST) + m["out"]
            self.log(
                "[qwen4] wide step timing n=%d W=%d steps=%d A=%.2f B=%.2f C=%.2f D=%.2f P=%.2f ms | host us/row: build=%.1f overlap=%.1f commit=%.1f pack=%.1f out=%.1f adapter=%.1f | model(round)=%.2f ms draft=%.2f ms (medians)",
                n, w, m["steps"], 1e3 * (m["build"] + m["model"] + m["overlap"] + m["out"]), 1e3 * m["walk"], 1e3 * (m["commit"] + m["draft"] + m["pack"]), 1e3 * m["sched"], 1e3 * m["P"],
                *(1e6 * m[c] / m["rows"] for c in ("build", "overlap", "commit", "pack", "out")), 1e6 * host / m["rows"], 1e3 * m["model"], 1e3 * m["draft"],
            )  # fmt: skip
        if slopes:
            self.log(
                "[qwen4] wide step timing slope us/extra row: "
                + " ".join(f"{k}={1e6 * v:.1f}" for k, v in slopes.items())
            )
        for (n, w, sp), v in sorted(self.by_split.items()):
            if len(v) < 3:
                continue
            med = {k: sorted(c[k] for c in v)[len(v) // 2] for k in v[0]}
            self.log(
                "[qwen4] wide step timing split n=%d W=%d pairs=%d/%d steps=%d model(round)=%.2f ms%s (medians)",
                n, w, sp[0], sp[1], len(v), 1e3 * med["model"], "".join(f" {k}={1e3 * m:.2f}" for k, m in med.items() if k.startswith("ph_")),
            )  # fmt: skip
        self.rows, self.by_split = {}, {}


def step_timing(environ=None) -> bool:
    return str((os.environ if environ is None else environ).get("QWEN4_STEP_TIMING", "")) == "1"
