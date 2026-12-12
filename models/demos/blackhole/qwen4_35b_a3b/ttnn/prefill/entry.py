# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""ONE prefill entry for every host path (demo, server, B7 evals): ``prefill_batch(model, prompts, driver=, io=)`` -> ``Prefilled``, consumed by
``model.generate(.., prefilled=pf)`` (plain ``Qwen4Model``) or ``model.generate_mtp(.., prefilled=pf)`` (``MtpV2Model``).

``QWEN4_PREFILL`` (default ``DEFAULT_MODE`` = ``decode`` = OFF until the gates pass: the old prompt feed, bit-for-bit) | ``sp4`` | ``auto``:
* ``auto``: SP4 iff ``min(len) >= AUTO_FACTOR x B`` (B = prompts in the batch), else the decode feed.  SP4 prefills the users SERIAL (~0.22-0.33 s per user) while the traced decode
  feed advances all B at once (~24 ms per position), so SP4 loses TTFT below n ~ 9-14 x B (measured D-84 / gsm5_*; ``ttft_sweep`` measures the flip on chips).  V2 batches of unequal
  lengths always take SP4 (the old V2 feed needs one length).
* plain: U serial SP4 prefills (``driver.prefill_forward(prompt[:p], .., user=lane)``) with the common prefix ``p = min(len)`` (``lockstep.choose_p``), then the lanes decode in
  lockstep from position ``p`` and teacher-force their remaining prompt tokens (``lockstep.decode`` semantics, inside ``Qwen4Model.generate``).  Under the flag EVERY ``n >= 1`` goes
  through SP4 (the driver pads the last chunk to 128 rows with ``n_real`` masking); ``QWEN4_PREFILL_MIN_N`` still wins when it is set (a floor, below it prefill-by-decode).
* MTP V2 (per-user advance): each user is handed off at ITS OWN ``n`` (mixed lengths are fine), the first round gets ``x`` = the SP4 first token, ``d`` = 0 (the draft layer has no prompt KV
  and no draft yet: a forced-reject round, D-152; acceptance is verified by the main model, so a wrong draft is lossless), ``pos`` = ``n``.
* an SP4 failure falls back to the old feed for the whole batch (event ``fallback``) unless ``QWEN4_PREFILL_STRICT=1`` (chip windows / gates: fail loud).
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import lockstep

PREFILL_ENV, STRICT_ENV = "QWEN4_PREFILL", "QWEN4_PREFILL_STRICT"
RESERVE_EXTRA_ENV = "QWEN4_DEMO_RESERVE_EXTRA"  # paged pool, demo / perf callers: rows reserved per lane = the plan's padded end + this (decode rows); unset = the whole slot
MODES = ("decode", "sp4", "auto")
DEFAULT_MODE = (
    "decode"  # the product flip (after the chip gates) is this constant: "sp4" (the user's directive) or "auto"
)
AUTO_FACTOR = 12  # auto: SP4 from n >= 12 x B (the measured break-even is ~9-14 x B)


def mode(override: str | None = None) -> str:
    m = (override or os.environ.get(PREFILL_ENV, DEFAULT_MODE)).lower()
    if m not in MODES:
        raise ValueError(f"{PREFILL_ENV} must be one of {MODES}, got {m!r}")
    return m


def floor(m: str = "sp4", users: int = 1) -> int | None:
    """The ``choose_p`` floor: ``sp4`` 0 (any n), ``auto`` ``AUTO_FACTOR x users``; ``QWEN4_PREFILL_MIN_N`` wins when set (returned as ``None``)."""
    return None if lockstep.MIN_N_ENV in os.environ else (AUTO_FACTOR * users if m == "auto" else 0)


@dataclass
class Prefilled:
    """What ``generate`` / ``generate_mtp`` need to continue after the prefill.  ``mode == "decode"`` and ``p == 0``: the old prompt feed (plain: ``generate`` does it itself)."""

    mode: str
    p: int = 0  # plain: the hand-off position (0 = prefill by decode)
    first: list | None = None  # plain: the SP4 head's token after the first p tokens of each user
    x: Any = None  # V2: the first round's current tokens [B], drafts [B], positions [B]
    d: Any = None
    pos: Any = None
    prefill_s: float = 0.0
    policy: dict = field(default_factory=dict)
    fell_back: bool = False
    rope_shift: Any = (
        None  # V2 + media: per-user mRoPE shift S = -rope_delta (int64 [B], >= 0); None = every lane is plain text
    )


def _sync(io) -> None:
    if io is not None:
        io.sync()


def _old_feed(model, prompts, v2: bool, t0: float, policy: dict, fell_back: bool = False) -> Prefilled:
    if not v2:  # Qwen4Model.generate feeds the prompt itself
        return Prefilled("decode", policy=policy, fell_back=fell_back)
    x, d, pos, s = model.feed_prompts(prompts)  # needs B prompts of ONE length
    return Prefilled("decode", x=x, d=d, pos=pos, prefill_s=s, policy=policy, fell_back=fell_back)


def prefill_batch(
    model,
    prompts,
    *,
    driver=None,
    io=None,
    mode_: str | None = None,
    requested: int | None = None,
    floor_: int | None = None,
    strict: bool | None = None,
    rec=None,
    rid: str = "b",
    vision=None,
) -> Prefilled:
    """Prefill ``prompts`` (one per lane, lane u = prompts[u]) into ``model``'s decode state; see the module doc.  ``requested``: plain only, a hand-off position <= min(len); ``floor_``: the n floor (default ``floor()``).
    ``vision``: per-lane ``vision.VisionPrompt | None`` (a request that carries media).  Image lanes need V2 (the plain lockstep decode shares ONE RoPE row) and the SP4 driver, never fall back to the old feed
    (it has no feature injection), and hand their shift S to the model (``set_rope_shifts``) + ``Prefilled.rope_shift``; ``vision`` None / all None = the text path, unchanged.
    """
    rec = rec or (lambda **kw: None)
    v2 = hasattr(model, "feed_prompts")
    lens = [len(x) for x in prompts]
    if not lens or min(lens) == 0:
        raise ValueError("empty prompt")
    if vision is not None and all(v is None for v in vision):
        vision = None
    if vision is not None:
        if len(vision) != len(prompts):
            raise ValueError(f"vision: {len(vision)} entries for {len(prompts)} prompts")
        if not v2:
            raise ValueError(
                "vision: image requests need the V2 (per-user position) model; plain lockstep decode shares one RoPE row"
            )
        if driver is None or mode(mode_) == "decode":
            raise ValueError(
                f"vision: image requests need the SP4 prefill ({PREFILL_ENV}=sp4|auto and the driver); the old prompt feed cannot inject features"
            )
        bad = [u for u, v in enumerate(vision) if v is not None and v.n != lens[u]]
        if bad:
            raise ValueError(f"vision: lanes {bad} carry vision tensors of another length than their prompt")
    t0 = time.perf_counter()
    m = mode(mode_)
    if m == "decode":
        return _old_feed(
            model, prompts, v2, t0, dict(ev="prefill_policy", mode="decode", reason=f"{PREFILL_ENV}=decode")
        )
    if driver is None:
        raise ValueError(f"{PREFILL_ENV}=sp4 needs the SP4 driver (entry.attach)")
    p, policy = lockstep.choose_p(lens, None if v2 else requested, floor(m, len(prompts)) if floor_ is None else floor_)
    if vision is not None and not p:  # image lanes: SP4 whatever the length (auto's floor is a TTFT heuristic)
        p, policy = lockstep.choose_p(lens, None, 0)
        policy["reason"] += " (image lanes: no decode-feed route)"
    if not p and v2 and len(set(lens)) > 1:  # the old V2 feed needs ONE length: SP4 (per-user n) is the only route
        p, policy = lockstep.choose_p(lens, None, 0)
        policy["reason"] += " (V2 mixed lengths: no decode-feed route)"
    policy["requested_mode"] = m
    rec(**policy)
    if not p:
        return _old_feed(model, prompts, v2, t0, policy)
    for r in list(driver.slots.bound.values()):  # the lanes of the previous batch (its decode is over)
        driver.release(r)
    t_reset = time.perf_counter()
    model.reset_state()
    _sync(io)
    rec(
        ev="reset_state", s=round(time.perf_counter() - t_reset, 3)
    )  # the fp8 pool is zeroed in host-driven 4096-row blocks: priced here, not in a lane
    tags = [f"{rid}{u}" for u in range(len(prompts))]

    def reserve(
        n,
    ):  # paged pool: the pages the lane needs (padded end of its plan + decode rows), not its whole slot; None = the driver's default (whole slot)
        if driver.pages is None or not os.environ.get(RESERVE_EXTRA_ENV):
            return None
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.driver import plan_chunks as driver_plan

        end = max(c.padded_end for c in driver_plan(n, driver.chunk, driver.slots.slot_rows)) + int(
            os.environ[RESERVE_EXTRA_ENV]
        )
        return min(-(-end // 128) * 128, driver.slots.slot_rows)

    try:
        first = []
        for u, x in enumerate(prompts):
            t_lane = time.perf_counter()
            marks = [
                (0, t_lane)
            ]  # (chunk end position, time): prefill tok/s by position (the rate falls with depth: the indexer scores the whole history)
            first.append(
                driver.prefill_forward(
                    list(x) if v2 else list(x[:p]),
                    tags[u],
                    user=u,
                    reserve_rows=reserve(lens[u]),
                    on_chunk=lambda b, end, marks=marks: marks.append((end, time.perf_counter())),
                    **({"vision": vision[u]} if vision and vision[u] is not None else {}),
                ).first_token
            )
            _sync(io)
            rec(ev="lane_prefill", user=u, n=lens[u], s=round(time.perf_counter() - t_lane, 3), first=first[-1])
            if len(marks) > 8:  # rate per ~8 position windows
                cuts = [marks[round(i * (len(marks) - 1) / 8)] for i in range(9)]
                rec(
                    ev="lane_rate",
                    user=u,
                    n=lens[u],
                    windows=[[a[0], b[0], round((b[0] - a[0]) / (b[1] - a[1]))] for a, b in zip(cuts, cuts[1:])],
                )
        _sync(io)
    except Exception as e:  # noqa: BLE001  host-side failure; a device hang / numerics failure is for the gates
        rec(
            ev="fallback",
            p=p,
            err=repr(e)[:400],
            note="*** SP4 prefill FAILED: this batch uses the old prompt feed ***",
        )
        for r in list(driver.slots.bound.values()):
            driver.release(r)
        if vision is not None or (strict if strict is not None else os.environ.get(STRICT_ENV) == "1"):
            raise  # image lanes never fall back: the old feed would silently drop the image
        model.reset_state()
        _sync(io)
        return _old_feed(model, prompts, v2, t0, policy, fell_back=True)
    s = time.perf_counter() - t0
    rec(ev="prefill", mode="sp4", p=p, n=lens, first=first, prefill_s=round(s, 3))
    if not v2:
        return Prefilled("sp4", p=p, first=first, prefill_s=s, policy=policy)
    import torch

    shifts = None
    if vision is not None:
        shifts = np.asarray([0 if v is None else v.shift for v in vision], dtype=np.int64)
        model.set_rope_shifts(shifts)  # after the prefills (reset_state above cleared the previous batch's)
        rec(ev="rope_shift", shifts=shifts.tolist())
    return Prefilled(
        "sp4",
        p=p,
        first=first,
        x=torch.tensor(first, dtype=torch.int64),
        d=torch.zeros(len(first), dtype=torch.int64),
        pos=np.asarray(lens, dtype=np.int64),
        prefill_s=s,
        policy=policy,
        rope_shift=shifts,
    )


def sp4_build_kw(ms, chips, *, draft: bool = False):
    """``Qwen4Model`` (``draft=True``: ``MtpV2Model``) keyword arguments of an SP4-capable ring build (``ms`` installed by the caller) + the holder ``attach`` fills."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as msl
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mbd
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4_dev

    holder: dict = {}
    kw = dict(
        layer_factory=msl.layer_factory(ms, sp4_dev.sp4_layer_factory(mbd.default_layer_factory, list(chips), holder)),
        parts_factory=msl.parts_factory(ms, sp4_dev.sp4_parts_factory(mbd.default_parts_factory)),
    )
    if draft:
        kw["draft_factory"] = msl.draft_factory(ms)
    return kw, holder


def attach_lanes(model) -> int:
    """Lanes of the SlotTable (lane -> QSA pair = lane // (lanes / 2), pool slot = lane % (lanes / 2)).  V2 (balanced packing, B / 2 users per pair) = the live users B.  The plain model keeps
    pool slots 0..15 on pair 0 and 16..31 on pair 1 whatever B is (B <= 16: pair 0 serves rows 0..B-1, pair 1 holds dead rows; ``sp4_users`` plain uses 32) = every row of the carrier tile.
    """
    return model.opts.live if hasattr(model, "feed_prompts") else model.opts.users


def attach(model, mesh, ms, chips, holder, topo, *, chunk: int = 4096, g_offset=None, max_ctx: int = 8192):
    """After the model is built: the SP4 ``PrefillDriver`` (lanes = ``attach_lanes``) + its ``MeshIO``.  ``topo`` = the ring topology the decode hooks use.  ``max_ctx`` = the SlotTable context = the model's
    ``context`` (S4: the server passes its max_model_len; 8192 keeps every existing caller unchanged).  -> (driver, io).
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4_dev

    pg = getattr(model, "paged", None)
    if (
        pg is not None and attach_lanes(model) // 2 != pg.h
    ):  # ``Binding.qslot = user % (lanes / 2)`` is the pair-local lane the page tables are keyed by
        raise ValueError(f"paged KV: PagedKV.h = {pg.h} users per pair, the SlotTable has {attach_lanes(model) // 2}")
    io = sp4_dev.MeshIO(mesh, list(chips), ms.topology, topo)
    holder["io"] = io
    g = sp4_dev.PRODUCT_G_OFFSET if g_offset is None else g_offset
    driver, _, _ = sp4_dev.build_driver(model, io, chunk, lanes=attach_lanes(model), g_offset=g, max_ctx=max_ctx)
    return driver, io


# ------------------------------------------------------------------------------------------------ TTFT measurement (chip windows)
def flip_n(cells: list[tuple[int, float, float]]) -> str:
    """Prompt length at which SP4 starts to beat the decode feed: ``cells`` = [(n, sp4_s, feed_s)] ascending in n.  Linear interpolation of ``feed - sp4`` between the bracketing cells."""
    d = [(n, f - a) for n, a, f in cells]
    if all(x > 0 for _, x in d):
        return f"< {d[0][0]} (SP4 wins everywhere measured)"
    if all(x <= 0 for _, x in d):
        return f"> {d[-1][0]} (the decode feed wins everywhere measured)"
    for (n0, d0), (n1, d1) in zip(d, d[1:]):
        if d0 <= 0 < d1:
            return f"~{n0 + (n1 - n0) * (-d0) / (d1 - d0):.0f} (between {n0} and {n1})"
    return "non-monotonic: see the cells"


def _feed_plain(model, prompts, io) -> float:
    """The decode feed of ``Qwen4Model.generate`` for equal-length prompts: ``reset_state`` + n teacher-forced steps (traced when the model is), seconds to the state after the prompt.  The reset is INSIDE
    the timing: ``generate`` pays it before the feed and ``prefill_batch`` (SP4) pays it inside its own timing (an earlier version excluded it here: ``feed_s`` of the 09:17-09:34Z sweeps is short by ``reset_s``).
    """
    import torch

    cur = torch.zeros(model.opts.users, dtype=torch.int64)
    t0 = time.perf_counter()
    model.reset_state()
    for pos in range(len(prompts[0])):
        for u, x in enumerate(prompts):
            cur[u] = int(x[pos])
        model.step(cur, pos)
    _sync(io)
    return time.perf_counter() - t0


def _decode_window(model, io, n: int, steps: int) -> float | None:
    """Median ms per step of ``steps`` pipelined decode steps (the product loop, ``decode_pipelined``: device-fed tokens) from position ``n`` on whatever state is loaded, fixed input tokens;
    the first two steps (launch / ramp) are dropped.  None when not every trace variant of the window is captured yet.
    """
    import torch

    if not model.can_pipeline(n, steps):
        return None
    cur = torch.zeros(model.opts.users, dtype=torch.int64)
    cur[: model.opts.live] = torch.arange(model.opts.live) + 1000
    r = model.decode_pipelined(cur, n, steps)
    _sync(io)
    w = sorted(x.wall_s for x in r[2:])
    return round(w[len(w) // 2] * 1e3, 3)


STEP_WIN = 16  # non-pipelined ``step`` calls of the diagnostic window


def _step_window(model, io, pos0: int, steps: int = STEP_WIN) -> dict | None:
    """``steps`` non-pipelined traced ``step()`` calls from ``pos0`` (the model's own tokens fed back): median wall ms and median HOST ms (``StepResult.host_s``: PLE lookup + uploads + D2H as seen by the
    host) per step, the first two dropped.  None when a variant of the window is not captured (that step would capture instead of replay).
    """
    import torch

    if not all(model._captured(p) for p in range(pos0, pos0 + steps)):
        return None
    cur, res = torch.as_tensor(model.last_tokens).reshape(-1), []
    for pos in range(pos0, pos0 + steps):
        r = model.step(cur, pos)
        cur = torch.as_tensor(r.tokens).reshape(-1)
        res.append(r)
    _sync(io)
    med = lambda v: round(sorted(v)[len(v) // 2] * 1e3, 3)  # noqa: E731
    return dict(step_wall_ms=med([r.wall_s for r in res[2:]]), step_host_ms=med([r.host_s for r in res[2:]]))


def _trace_sig(model, pos0: int, steps: int) -> str:
    """Identity of the trace variants of positions pos0 .. pos0 + steps - 1: a hash of (stage key, trace handle) per position and stage (same keys AND the same captured handles = same replayed traces)."""
    import hashlib

    from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import phases

    ids = []
    for p in range(pos0, pos0 + steps):
        ctx = phases(model.cfg, p) if model.stages else None
        ids += [(st.key(ctx), repr(model._traces.get(st.key(ctx), (None,))[0])) for st in model.stages]
    return hashlib.md5(repr(ids).encode()).hexdigest()[:10]


def stage_replay_us(model, pos: int, reps: int = 20, windows: int = 5) -> dict | None:
    """Device-only us per replay of EACH stage trace (A = the layers before the PLE layer, P = PLE, B = the rest + the head) at ``pos``: ``reps`` back-to-back replays of one stage handle, median of
    ``windows``.  Localizes a whole-step replay gap to a layer range.  None when a stage variant of ``pos`` is not captured (or the model has no stages).
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import phases

    ctx = phases(model.cfg, pos)
    out = {}
    for st in model.stages:
        handle = model._traces.get(st.key(ctx))
        if handle is None:
            return None
        wins = []
        for _ in range(windows):
            model.driver.sync()
            t0 = time.perf_counter()
            for _ in range(reps):
                model.driver.replay(handle[0], blocking=False)
            model.driver.sync()
            wins.append((time.perf_counter() - t0) / reps * 1e6)
        out[st.name] = round(sorted(wins)[len(wins) // 2], 2)
    return out or None


def _arm(model, io, n: int, window: int, diag: bool, stages: bool = False) -> dict:
    """The measurements after ONE loaded state: the pipelined window (``win_ms``); with ``diag`` also a short non-pipelined step window (wall + host ms), then the trace signature of every position run
    and the device-only replay figure (``rep_us``) at the last position (the replay rewrites that position's state, so it runs last).
    """
    out = dict(win_ms=_decode_window(model, io, n, window))
    if out["win_ms"] is None:
        return out
    last = n + window - 1
    if diag:
        sw = _step_window(model, io, n + window)
        out.update(sw or {})
        last = n + window + STEP_WIN - 1 if sw else last
        out["sig"] = _trace_sig(model, n, last - n + 1)
    out["rep_us"] = _replay_us(model, last)
    if stages:
        out["stg_us"] = stage_replay_us(model, last)  # after rep_us: the same position, the same state
    return out


def _replay_us(model, pos: int) -> float | None:
    """Device-only us per full step (``replay_only_us``: back-to-back trace replays, no host feeds) at ``pos``: separates a device-side cost of the loaded state from the host / pipeline side."""
    try:
        return model.replay_only_us(pos)["median_us"]
    except (KeyError, AttributeError):
        return None


def ttft_sweep(
    model, driver, io, ns, *, seed: int = 0, v2: bool | None = None, v2_eager_max: int = 128, window: int = 0, diag: bool = False, dup: int = 0, stages: bool = False, rec=print
) -> list[dict]:  # fmt: skip
    """Per prompt length n (B = the model's live users, equal-length random token ids): seconds of SP4 (``prefill_batch``, serial users) vs the decode feed (plain: n traced steps;
    V2: ``feed_prompts`` traced forced rounds = H5b, and the eager feed for n <= ``v2_eager_max``).  The FIRST feed is cold (trace capture, one per process) and is reported
    separately (``feed_cold_s``).  One record per n through ``rec``; returns them.
    ``dup`` = K > 0: every n runs twice in the same process, first with random prompts (``dup`` = 0, the control) then with only K distinct prompts (lane u = prompt u % K, ``dup`` = K).
    ``window`` > 0 (plain only): per n the order is feed, SP4, SP4, feed (ABBA: ``feed_s`` / ``feed_s2``, ``sp4_s`` / ``sp4_s2``) and after EACH state an equal decode window of ``window`` pipelined
    steps from position n with the same fixed tokens (``win_feed_ms`` / ``win_sp4_ms``: [first, second], None where the variants are not all captured yet): the steady decode cost after the SP4
    hand-off vs after the decode feed at identical positions, in one process (``win_delta_pct`` = SP4 vs feed, mean of the two); ``rep_feed_us`` / ``rep_sp4_us``: the device-only replay figure at the
    window's last position right after each window (None where unavailable).  ``diag`` (with ``window``): per state also ``STEP_WIN`` non-pipelined ``step`` calls (``diag_feed`` / ``diag_sp4``: per window
    step_wall_ms, step_host_ms = the host side of a step, sig = trace identity of every position run) and ``sig_same`` = every window of the cell used the same traces.
    ``stages`` (with ``window``): per state also ``stage_replay_us`` at the window's last position (``stg_feed`` / ``stg_sp4``: per arm {A, P, B: us per stage replay}).
    """
    v2 = hasattr(model, "feed_prompts") if v2 is None else v2
    B, rng = model.B if v2 else model.opts.live, random.Random(seed)
    out, cold = [], None
    for n, k in [(n, k) for n in ns for k in ((0, dup) if dup else (0,))]:
        prompts = [[rng.randrange(1000, 150000) for _ in range(n)] for _ in range(B)]
        if (
            k
        ):  # only ``dup`` distinct prompts, lane u = prompts[u % dup]: every lane live, little lane diversity (H1 vs H2 of the post-SP4 decode gap); k = 0 is the random control of the same n
            prompts = [prompts[u % k] for u in range(B)]
        r = dict(ev="ttft_cell", kind="v2" if v2 else "plain", B=B, n=n)
        if dup:
            r["dup"] = k
        t_r = time.perf_counter()
        model.reset_state()
        _sync(io)
        r["reset_s"] = round(
            time.perf_counter() - t_r, 3
        )  # the fixed per-batch cost both routes pay (SP4 inside prefill_batch, the feed inside generate)
        if v2:
            if cold is None:
                cold = model.feed_prompts(prompts, prefill="forced_traced")[3]
                r["feed_cold_s"] = round(cold, 3)
            r["feed_s"] = round(model.feed_prompts(prompts, prefill="forced_traced")[3], 3)
            if n <= v2_eager_max:
                r["feed_eager_s"] = round(model.feed_prompts(prompts)[3], 3)
        else:
            if cold is None:
                cold = _feed_plain(model, prompts, io)
                r["feed_cold_s"] = round(cold, 3)
            if window:
                arms, fs, ss = {"feed": [], "sp4": []}, [], []
                for kind in ("feed", "sp4", "sp4", "feed"):  # ABBA
                    if kind == "feed":
                        fs.append(round(_feed_plain(model, prompts, io), 3))
                    else:
                        ss.append(round(prefill_batch(model, prompts, driver=driver, io=io, mode_="sp4", strict=True).prefill_s, 3))  # fmt: skip
                    arms[kind].append(_arm(model, io, n, window, diag, stages))
                fw, sw = [a["win_ms"] for a in arms["feed"]], [a["win_ms"] for a in arms["sp4"]]
                r.update(
                    feed_s=fs[0], feed_s2=fs[1], sp4_s=ss[0], sp4_s2=ss[1], window=window, win_feed_ms=fw, win_sp4_ms=sw,
                    rep_feed_us=[a.get("rep_us") for a in arms["feed"]], rep_sp4_us=[a.get("rep_us") for a in arms["sp4"]],
                )  # fmt: skip
                if stages:
                    r.update(
                        stg_feed=[a.get("stg_us") for a in arms["feed"]], stg_sp4=[a.get("stg_us") for a in arms["sp4"]]
                    )
                if diag:
                    keep = ("step_wall_ms", "step_host_ms", "sig")
                    r.update({f"diag_{k}": [{x: a.get(x) for x in keep} for a in v] for k, v in arms.items()})
                    sigs = {a.get("sig") for v in arms.values() for a in v}
                    r["sig_same"] = (len(sigs) == 1) if None not in sigs else None
                if None not in fw + sw:
                    r["win_delta_pct"] = round(100 * (sum(sw) / len(sw) / (sum(fw) / len(fw)) - 1), 2)
                rec(**r)
                out.append(r)
                continue
            r["feed_s"] = round(_feed_plain(model, prompts, io), 3)
        r["sp4_s"] = round(prefill_batch(model, prompts, driver=driver, io=io, mode_="sp4", strict=True).prefill_s, 3)
        rec(**r)
        out.append(r)
    return out
