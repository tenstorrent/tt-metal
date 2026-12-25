# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone: the P-only prefill driver of the vLLM adapter (relpf/pone/PLAN.md Ph5 and Phase 0 I2-I4). Default OFF: ``DSV41_PONE=1``.

Every prefill piece the plugin schedules runs on P (models/demos/deepseek_v41_flash_d_p) through ONE object, ``PPrefill``. It is shared by three tracks:

    run(items, totals, finals, rids, vis, want_logits) -> {user: (token, logits)}      the pieces of one prefill step (sched)
    capacity() -> PCapacity                                                             what one step may hold (sched, plugin capabilities)
    abort(user) -> previous state                                                       finish / abort / preempt of the user's request (sched, apc)

``run`` mirrors ``Model.prefill_interleaved(items, chunk, ..., final=, totals=, rids=, vis=)``: ``items`` are ``(user, tokens, start, end)`` (``PItem``; tokens from position 0, at least to
``end``), the maps are keyed by user. A step whose items are all non-final returns as soon as P's chunks are ENQUEUED (no device read, every row gets ``(0, None)``: the plugin discards the
token of a piece that does not end its prompt); a step with a final item syncs and reads the first token (device greedy) or the logits row (``want_logits``) of each final item. At most
``inflight`` chunks are left in flight: the driver waits for the oldest one before enqueuing more (a prompt alone on the server, with no decode step to sync, cannot run the host ahead).

Nothing here touches the device. The device work sits behind ``PBackend`` (the store / apc / tail tracks build it; ``PLAN.md`` Ph1-Ph3):

    begin(user, rid, start, total, nocommit) -> h or None    bind the request to the user's pages; start > 0 = an APC hit or a preempted request's own blocks: restore (KeyStore -> k_cache,
                                               halos). Returns the start P really computes from (A-10; None = ``start``): h < start when the hit was lost between ``place()``
                                               and the bind (reservation TTL / cancel): a text request is re-planned from h, an image request restarts from position 0
                                               through the plugin (``request_restart_from_zero``; vLLM stripped the pixels of the images below the hit)
    chunk(user, tokens, lo, hi, size, final, vis, want_logits) -> event   enqueue P on [lo, hi) as one chunk of ``size`` (a legal P chunk >= hi - lo, pad rows masked), write back
                                               through the page table, publish the 512-blocks that end in it (APC commit; never for a nocommit binding); no device read.
                                               ``vis``: None for a text request, else the chunk's ``vision_p.VisChunk`` (``p_vision.chunk_vis(seq, lo, size)``) for the
                                               runtime's ``prefill_chunk(..., vis=)``
    wait(event)                                block until that chunk is done (in-flight bound)
    first(users, want_logits) -> {user: (token, logits)}                 sync; the first token / logits row of each final user
    drop(user)                                 forget the user's host plan (no device work: pages and the APC binding go back through ``release_user``)

The factory is ``Model.pone_backend(vision_install=None)``: ``vision_install(runtime)`` (``vision_install_hook``, P_VIS=1 with DSV41_VISION=1) is called after P's
``build_runtime`` and before its compile and rel7's first capture; ``VisionP.warm()`` before that capture too.

``release_user(user)`` (constructor argument) returns the user's pages and APC binding (``Model.release_user`` -> pool release -> ``PagedApc.drop_user``). In the served adapter it is None:
``generator_vllm.release_request`` already calls ``Model.release_user`` right after ``abort`` (one release, not two). Committed APC blocks stay published after an abort (only the request's
references go); a preempted request resumes from its own published blocks (the scheduler's next ``plan_hit``) and starts a NEW life here (``bind`` at the hit).

Request lifecycle per model user (``PLifecycle``; every transition is checked, an illegal one raises ``PLifecycleError``):

    FREE --bind(rid, start)--> BOUND --enqueue(non-final)--> PREFILL --enqueue(non-final)--> PREFILL
                                 |                              |
                                 +--enqueue(final)--> FINAL <---+--enqueue(final)
                                                        |
                                                        +--first token read--> DECODE
    any state --abort--> FREE      (release_request: finish, abort, preempt)

A piece must start where the user's P state ends (``start == position``): P keeps no request state on the device between chunks (PLAN.md target architecture), so "carried state lost" does
not exist here; a mismatch is a scheduler / adapter bug and raises.

Pure Python (numpy-free, torch only inside ``prefill_forward``; ``p_tail`` (torch) is imported only with PONE_TAIL_STAIR=split): importable and testable on a CPU host.

Split tail zone (PONE_TAIL_STAIR=split): the plugin ends a partial piece at the cut floor512(n - R) (capability ``prefill_zone_cut``), ``plan_chunks`` cuts a
multi-chunk final piece there too, so the server's chunks are ``p_tail.zone_plan(split=True)``'s from the request's start (``zone_cut_missed`` counts a piece that
crossed the cut). The backend flags each chunk with ``p_tail.zone_flag``.
"""

import json
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import NamedTuple

from models.demos.blackhole.deepseek_v41_flash.tt import admit_shadow as AS
from models.demos.blackhole.deepseek_v41_flash.tt import ph_flags as PF

# ---- switches -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


def enabled():
    """``DSV41_PONE=1``: every prefill runs on P (default off: the rel7 prefill, unchanged)."""
    return os.environ.get("DSV41_PONE", "0") == "1"


def images_enabled():
    """``DSV41_PONE_IMAGES=1``: image requests run on P too (the vision track's p_vision hooks). Default OFF (images refused in P mode) until the store / apc / tail
    tracks land (coordinator 12-03); then the default is lifted."""
    return os.environ.get("DSV41_PONE_IMAGES", "0") == "1"


QUANTUM = 1024  # P's chunk geometry: a P chunk is a multiple of 1024 tokens (PLAN.md: 1024 ... 5120 legal, 2560 is not)


def _ei(name, default):
    return int(os.environ.get(name, str(default)))


def final_sizes(environ=None):
    """``DSV41_RFP2_FINAL_SIZES`` (comma list, default empty = off; rel11 rf-pstep2 option A): traced final sizes P serves between the 1024
    lane and the main size, e.g. "3072". Each is added to DSV41_PONE_SIZES / PONE_P_SIZES (pone_wire.apply_final_sizes) and a request runs the
    smallest size its computed span fits (``request_size``). -> sorted tuple"""
    env = os.environ if environ is None else environ
    v = env.get("DSV41_RFP2_FINAL_SIZES", "")
    out = tuple(sorted({int(x) for x in v.split(",") if x.strip()}))
    bad = [s for s in out if s <= 0 or s % QUANTUM]
    if bad:
        raise ValueError(f"DSV41_RFP2_FINAL_SIZES={v!r}: {bad} are not positive multiples of {QUANTUM}")
    return out


def legal_sizes(step_tokens):
    """chunk sizes P runs, ascending: the multiples of ``QUANTUM`` up to ``step_tokens``. ``DSV41_PONE_SIZES`` (comma list) restricts them to the geometries that are compiled / warmed
    (TODO(perf H3): the measured chunk-time table decides the default set). ``final_sizes`` are added to an explicit list (the catalog's
    "1024,5120" may be read before compose_env rewrites it)."""
    env = os.environ.get("DSV41_PONE_SIZES", "")
    sizes = (
        sorted({int(x) for x in env.split(",") if x.strip()} | set(final_sizes()))
        if env.strip()
        else list(range(QUANTUM, int(step_tokens) + 1, QUANTUM))
    )
    bad = [s for s in sizes if s <= 0 or s % QUANTUM or s > int(step_tokens)]
    if bad or not sizes or sizes[-1] != int(step_tokens):
        raise ValueError(
            f"DSV41_PONE sizes {sizes}: each must be a positive multiple of {QUANTUM}, at most the step {step_tokens}, and the step itself must be one of them"
        )
    return tuple(sizes)


def lane_on():
    """``DSV41_PONE_LANE=1`` (the 1024 lane, tail 12-04; composed by tt/pone_wire under its gate): P serves a second, smaller chunk size and a
    request runs ONE size end to end (``request_size``)"""
    v = composed_value("DSV41_PONE_LANE")
    return v is not None and v.strip() == "1"


def lane_max():
    """``DSV41_PONE_LANE_MAX`` (default 1024, sched 12-04: AgentX's suffixes <= 1024 are 27 % (B=16) / 40 % (B=8); two 1024 chunks would lose
    to one 5120 until traced 1024 times say otherwise): the most tokens a request computes on the lane"""
    v = composed_value("DSV41_PONE_LANE_MAX")
    return int(v) if v is not None and str(v).strip() else 1024


def request_size(start, total, sizes, image=False):
    """the ONE chunk size a request runs, end to end (P's slot state and KV slots are per size: d_p DS41PrefillRuntime.add_size): the smallest
    of ``sizes`` when the part P computes, total - start, is at most ``lane_max()``, else the largest. With one size: that size. With
    DSV41_RFP2_FINAL_SIZES and more than two sizes: the smallest size above the lane that holds the span, else the largest.
    ``image`` (an image request, tail 12-04): always the largest. P's VisionP is the main model's (its selector, override buffers, warmed
    programs and the chunk it checks, vision_p.VisionP.begin: n = the main model's chunk), so an image chunk on the lane kills the engine
    (c9z g4k2 / g4l2 / g4kd [M]: "P_VIS: VisChunk [0, +1024) for the chunk [0, +5120)")."""
    sizes = sorted(int(s) for s in sizes)
    span = int(total) - int(start)
    if len(sizes) > 2 and not image and final_sizes():
        # (DSV41_RFP2_FINAL_SIZES: the lane up to lane_max(), else the smallest size the span fits, else the largest)
        if span <= lane_max():
            return sizes[0]
        return next((s for s in sizes[1:] if span <= s), sizes[-1])
    if len(sizes) > 1 and not image and span <= lane_max():
        return sizes[0]
    return sizes[-1]


@dataclass(frozen=True)
class PCapacity:
    """What one prefill step may hold (``capacity()``). ``step_tokens``: the P chunk = the plugin's per-step prefill budget (``max_num_batched_tokens``); ``sizes``: the legal chunk sizes;
    ``step_users``: requests per prefill step (1 = one P chunk per step; > 1 runs the users serially, TODO(D1): packing only if D1 says so); ``inflight``: chunks left in flight by a non-final
    step; ``rows_free``: prompts the mesh rows can still take into prefill (None = no limit: P keeps no per-row prefill slot in spread mode; TODO(D1) row-local).
    """

    step_tokens: int = 5120
    sizes: tuple = (1024, 2048, 3072, 4096, 5120)
    step_users: int = 1
    inflight: int = 2
    rows_free: object = None

    @classmethod
    def from_env(cls):
        c = _ei("DSV41_PONE_CHUNK", 5120)
        return cls(
            step_tokens=c,
            sizes=legal_sizes(c),
            step_users=max(1, _ei("DSV41_PONE_STEP_USERS", 1)),
            inflight=max(1, _ei("DSV41_PONE_INFLIGHT", 2)),
        )


def plugin_capabilities(alignment, cap=None):
    """the plugin capabilities of the P-only prefill (``model_capabilities``, read at import time like the rest of the dict):

    * ``prefill_step_tokens`` = the P chunk: one prefill step holds at most one P chunk of work (the plugin caps the step's token budget and admits ``prefill_step_requests`` requests);
    * ``max_partial_prefills`` 0: partial prompts survive any interleaving (their state is in the store), no cap;
    * ``prefill_first_step_tokens`` 0: the step cap already bounds the first step of an idle engine;
    * ``prefill_request_ids``: the runner passes the request ids on every prefill call (the lifecycle is keyed by them, also without the model-owned prefix policy);
    * ``prefill_lookahead``: the runner passes ``prefill_final`` / ``prefill_total`` (a non-final step returns with its chunks in flight; the lifecycle checks every piece against the total);
    * ``fabric_config``: the mesh opens with P's fabric packet payload (``fabric_capability``); the plugin merges it into ``ttnn.set_fabric_config`` (worker.set_fabric).
    """
    cap = cap or PCapacity.from_env()
    if alignment and cap.step_tokens % int(alignment):
        raise ValueError(
            f"DSV41_PONE_CHUNK={cap.step_tokens} is not a multiple of the prefill alignment {alignment}: a non-final piece would not end on the resume grid"
        )
    return {
        "prefill_step_tokens": int(cap.step_tokens),
        "prefill_step_requests": int(cap.step_users),
        "prefill_request_ids": True,
        "prefill_lookahead": True,
        # (0: no cap. pone wire Phase A (P reads its own slab: one P slot = one request in prefill) needs DSV41_PONE_MAX_PARTIAL=1)
        "max_partial_prefills": int(os.environ.get("DSV41_PONE_MAX_PARTIAL", "0")),
        "prefill_first_step_tokens": 0,
        **zone_cut_capability(cap.step_tokens, alignment),
        **fabric_capability(),
    }


PIECE_GRID = (
    512  # the grid a piece may start / a non-final piece must end on (p_store's column-sharded key slab; p_apc.GRID)
)
ZONE_GRID = 512  # the tail's cut grid (p_tail.piece_end: floor512, the APC records' grid)


def composed_value(name):
    """the value ``name`` has at run time in P mode: the environment's, else the DSV41_PONE=1 composition's (tt/pone_wire.compose_env sets it with
    setdefault in the adapter's __init__, AFTER this module's capabilities were read at import time); None when neither sets it
    """
    if name in os.environ:
        return os.environ[name]
    if not enabled():
        return None
    from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as PW

    return next((v for n, v, _ in PW.composed_flags(os.environ) if n == name), None)


def split_on():
    """PONE_TAIL_STAIR=split (tail T-stair step 0; composed under DSV41_PONE, DECISIONS.md 12-03): a tail zone that would span two P chunks is one,
    cut at floor512(n - R). Read per call (p_tail reads it per call too)."""
    v = composed_value("PONE_TAIL_STAIR")
    return v is not None and v.strip().lower() == "split"


def zone_cut_capability(step_tokens, alignment):
    """``{'prefill_zone_cut': {rows, unit, grid}}`` with split on, else {}: the plugin ends a partial piece at the cut floor512(total - R) when the rest
    of the request does not fit one P chunk and [cut, total) does (plugin ``scheduler.zone_cut_piece_end`` == ``p_tail.piece_end``), so the zone is
    the request's last P chunk; the number of pieces is unchanged. R = ``p_tail.zone_rows()`` (PONE_TAIL_R, default 3072).
    """
    if not split_on():
        return {}
    from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT

    unit = int(step_tokens)
    if alignment and ZONE_GRID % int(alignment):
        raise ValueError(
            f"PONE_TAIL_STAIR=split cuts on the {ZONE_GRID} grid, which is not a multiple of the prefill alignment {alignment}"
        )
    if unit % ZONE_GRID:
        raise ValueError(f"PONE_TAIL_STAIR=split: the P chunk {unit} is not a multiple of the cut grid {ZONE_GRID}")
    cut = {"rows": int(PT.zone_rows()), "unit": unit, "grid": ZONE_GRID}
    # (perf-trace §14: the plugin also ends an off-grid piece at the next unit boundary: zone_cut_piece_end align)
    if resume_align_on() and _plugin_aligns():
        cut["align"] = 1
    return {"prefill_zone_cut": cut}


def _plugin_aligns():
    """the installed vllm_tt_plugin takes the zone cut's "align" (776324b + 06cc9d9: get_tt_prefill_zone_align); an older plugin refuses
    the key at boot (store_tt_prefill_zone_cut), so it is left out there (its pieces stay unaligned; plan_chunks still aligns multi-chunk
    pieces). No plugin importable (CPU tests, the demo): True."""
    try:
        from vllm_tt_plugin import config as plugin_config
    except Exception:  # noqa: BLE001 (no plugin / no vLLM)
        return True
    return hasattr(plugin_config, "get_tt_prefill_zone_align")


def resume_align_on():
    """PONE_RESUME_ALIGN=1 (perf-trace §14; default off, composed under DSV41_PONE after its device check): a prefill piece that starts off the
    P chunk grid (an APC resume at h, h mod chunk != 0) ends at the next chunk boundary, so every later chunk is chunk-aligned and replays.
    Read per call."""
    v = composed_value("PONE_RESUME_ALIGN")
    return v is not None and v.strip() == "1"


FABRIC_PAYLOAD = 5184  # [M p7demo probes a-e]: below 5152 B P's weighted combine hangs, above 5184 B it clashes with D's decode MoE CBs


def fabric_capability():
    """``{'fabric_config': {'router_config': FabricRouterConfig(payload)}}``: D and P share one mesh, so it opens with P's router packet payload (``BRINGUP_FABRIC_PAYLOAD``, default
    5184 B, the validated D + P config; p1d-s1 ``generator_vllm._p7_fabric_capability``). ``DSV41_PONE_FABRIC=0`` leaves the fabric to the plugin's defaults (A/B only). ttnn is imported here
    only (the rest of this module is pure Python)."""
    if os.environ.get("DSV41_PONE_FABRIC", "1") == "0":
        return {}
    pay = int(os.environ.get("BRINGUP_FABRIC_PAYLOAD", str(FABRIC_PAYLOAD)))
    if not 5152 <= pay <= 5184:
        raise ValueError(
            f"BRINGUP_FABRIC_PAYLOAD={pay}: the D + P mesh needs 5152..5184 B (P's combine hangs below, D's decode MoE CBs clash above)"
        )
    import ttnn

    rc = ttnn._ttnn.fabric.FabricRouterConfig()
    rc.max_packet_payload_size_bytes = pay
    return {"fabric_config": {"router_config": rc}}


# ---- data -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


class PItem(NamedTuple):
    """one piece of one request in a prefill step: ``tokens`` from position 0 (at least to ``end``), compute [start, end) on ``user``. A tuple: the items of ``Model.prefill_interleaved``."""

    user: int
    tokens: object
    start: int
    end: int
    # the end vLLM believes the piece reaches when the adapter cut it before an image span (None = end)
    reported: object = None


class PChunk(NamedTuple):
    """one P chunk: positions [lo, hi) computed as a chunk of ``size`` (>= hi - lo, a legal size; rows past hi are padding the backend masks)"""

    lo: int
    hi: int
    size: int


def plan_chunks(start, end, sizes, total=None):
    """[start, end) -> P chunks: full chunks of the largest size, then the smallest legal size that holds the rest (a short suffix uses the smallest size that fits).

    ``total`` (the request's sequence; PPrefill passes it): with PONE_TAIL_STAIR=split a piece that ENDS the sequence and holds more than one chunk
    follows the tail's split grid: the chunk that holds the cut floor512(total - R) ends there when [cut, total) fits one chunk (``p_tail.piece_end``,
    = ``p_tail.zone_plan(split=True)`` from ``start``), so the zone is one chunk. A piece that does not end the sequence is planned as before: the
    plugin already ended it at the cut (capability ``prefill_zone_cut``), and a cut inside it could not make the zone one chunk anyway.
    """
    start, end = int(start), int(end)
    if not 0 <= start < end:
        raise ValueError(f"piece [{start}, {end}) is empty or reversed")
    big = sizes[-1]
    zone = total is not None and int(total) == end and end - start > big and split_on()
    align = end - start > big and resume_align_on()
    if zone or align:
        from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT
    out, lo = [], start
    while end - lo > big:
        if zone:
            hi = PT.piece_end(lo, lo + big, end, big, split=True, align=align)
        elif align:  # (perf-trace §14: an off-grid start ends at the next chunk boundary when that gains replays)
            hi = PT.align_end(lo, lo + big, end if total is None else int(total), big, split=split_on())
        else:
            hi = lo + big
        out.append(PChunk(lo, hi, next(s for s in sizes if s >= hi - lo)))
        lo = hi
    rest = end - lo
    out.append(PChunk(lo, end, next(s for s in sizes if s >= rest)))
    return out


# ---- resume fit -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


def p_max_seq():
    """P's slot length in tokens (``P7_P_MAXSEQ``, the max_seq_len tt/pone_wire.build_backend builds P with): a chunk [lo, lo + size) must end
    inside it (the d_p adapter's prefill_chunk refuses lo + size > max_seq_len)"""
    return int(os.environ.get("P7_P_MAXSEQ", "1044480"))


def _plugin_piece_end(pos, total, step):
    """where the plugin ends the piece that starts at ``pos``: one step of ``step`` tokens, a piece that reaches ``total`` left alone, else its
    zone cut and the cut's align as ``zone_cut_capability`` declares them (plugin scheduler._cut_at_zone)"""
    end = min(int(pos) + int(step), int(total))
    if end >= int(total) or not split_on():
        return end
    from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT

    return PT.piece_end(pos, end, total, step, split=True, align=resume_align_on() and _plugin_aligns())


def resume_chunks(h, total, image=False, cap=None):
    """the P chunks PPrefill runs for a request that P begins at ``h``: the plugin's pieces from ``h``, each through plan_chunks at the sizes
    _sizes_for gives (the lane: request_size from h)"""
    cap = cap or PCapacity.from_env()
    h, total = int(h), int(total)
    sizes = (request_size(h, total, cap.sizes, image=image),) if lane_on() else tuple(cap.sizes)
    lo, hi = h, _plugin_piece_end(h, total, cap.step_tokens)
    out = []
    while True:
        out += plan_chunks(lo, hi, sizes, total=total)
        if hi >= total:
            return out
        lo, hi = hi, _plugin_piece_end(hi, total, cap.step_tokens)


def resume_fits(h, total, image=False, cap=None, max_seq=None):
    """True when every chunk of ``resume_chunks`` ends inside P's slot (lo + size <= ``p_max_seq()``). A chunk is padded to its size, so a
    resume at an APC hit near the slot end (any start off the main chunk grid) can need rows past max_seq_len that a cold plan from 0 never
    does; the APC index plans only hits that fit (PoneApc sets ``BlockIndex.hit_fits``), so the plugin and the wire start where P can run.
    A resume below vLLM's start (place's own blocks: P's first piece [h, end), the plugin's pieces from end) fits whenever this holds for h
    and for vLLM's start, because P's slot is a multiple of its main chunk (runners/kv_contract)."""
    cap = cap or PCapacity.from_env()
    m = p_max_seq() if max_seq is None else int(max_seq)
    if int(total) - 1 + int(cap.step_tokens) <= m:  # (no chunk starts at or past total, none is longer than the step)
        return True
    return all(c.lo + c.size <= m for c in resume_chunks(h, total, image=image, cap=cap))


# ---- lifecycle ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

FREE, BOUND, PREFILL, FINAL, DECODE = "FREE", "BOUND", "PREFILL", "FINAL", "DECODE"
STATES = (FREE, BOUND, PREFILL, FINAL, DECODE)


class PLifecycleError(RuntimeError):
    pass


class PBusy(RuntimeError):
    """pone wire hunk (rr, coordinator 12-03 ~22:30Z): the backend has no P slot for this request now (the slot's holder cannot be parked:
    an image request, a tail holding taps); nothing was computed for it. PPrefill hands the request back to the plugin to retry later
    (``retry``: the plugin's request_retry_later) instead of failing the step."""


@dataclass
class _Life:
    rid: object
    start: int  # where this life began (0, an APC hit, or a preempted request's own blocks)
    total: int  # the request's whole sequence length
    pos: int  # end of the last ENQUEUED chunk: the next piece starts here
    nocommit: bool = False  # image requests: never published / resumed (PLAN.md J)
    state: str = BOUND
    chunks: int = 0
    t_bind: float = 0.0
    # the end vLLM believes the request reached (> pos when a piece was cut before an image span or skipped: its next piece resumes at pos)
    reported: int = -1


@dataclass
class PLifecycle:
    """host state of every model user's request on P (see the module docstring). ``events`` keeps the last transitions (tests, logs)."""

    lives: dict = field(default_factory=dict)  # user -> _Life (absent = FREE)
    by_rid: dict = field(default_factory=dict)  # rid -> user
    counts: dict = field(
        default_factory=lambda: {
            "bind": 0,
            "enqueue": 0,
            "final": 0,
            "decode": 0,
            "abort": 0,
            "abort_from": {s: 0 for s in STATES},
        }
    )

    def state(self, user):
        life = self.lives.get(int(user))
        return FREE if life is None else life.state

    def life(self, user):
        return self.lives.get(int(user))

    def user_of(self, rid):
        return None if rid is None else self.by_rid.get(rid)

    def position(self, user):
        """the position the user's next piece must start at; None when the user holds no request in prefill (FREE / DECODE)"""
        life = self.lives.get(int(user))
        return None if life is None or life.state in (DECODE,) else life.pos

    def reported(self, user):
        """the end vLLM believes the user's request reached (its next piece starts there); = position unless a piece was cut / skipped (image spans)"""
        life = self.lives.get(int(user))
        return None if life is None or life.state in (DECODE,) else (life.reported if life.reported >= 0 else life.pos)

    def bump(self, user, reported):
        """a piece of a bound request computed nothing (it would end inside an image span): vLLM's next piece starts at ``reported``, P resumes at its position"""
        life = self.lives.get(int(user))
        if life is None or life.state not in (BOUND, PREFILL) or int(reported) < life.pos:
            raise PLifecycleError(f"bump of user {user} to {reported} in state {self.state(user)}")
        life.reported = int(reported)

    def bind(self, user, rid, start, total, nocommit=False, now=None):
        user, start, total = int(user), int(start), int(total)
        if self.state(user) != FREE:
            raise PLifecycleError(
                f"bind of user {user} (request {rid}) while it is {self.state(user)} with request {self.lives[user].rid}"
            )
        if rid is not None and rid in self.by_rid:
            raise PLifecycleError(f"request {rid} is already bound to user {self.by_rid[rid]}")
        if not 0 <= start < total:
            raise PLifecycleError(f"bind of user {user}: start {start} outside [0, {total})")
        self.lives[user] = _Life(
            rid, start, total, start, bool(nocommit), BOUND, 0, time.monotonic() if now is None else now
        )
        if rid is not None:
            self.by_rid[rid] = user
        self.counts["bind"] += 1

    def enqueue(self, user, start, end, final, reported=None):
        """``reported``: the end vLLM believes this piece reached when the adapter cut it (default ``end``)"""
        user, start, end = int(user), int(start), int(end)
        life = self.lives.get(user)
        if life is None or life.state not in (BOUND, PREFILL):
            raise PLifecycleError(f"piece [{start}, {end}) for user {user} in state {self.state(user)}")
        if start != life.pos:
            raise PLifecycleError(
                f"piece [{start}, {end}) for user {user} (request {life.rid}): its P state ends at {life.pos}"
            )
        if not start < end <= life.total:
            raise PLifecycleError(f"piece [{start}, {end}) for user {user} outside its sequence of {life.total}")
        if bool(final) != (end == life.total):
            raise PLifecycleError(
                f"piece [{start}, {end}) of user {user}: final={bool(final)} but the sequence ends at {life.total}"
            )
        life.pos = end
        life.reported = end if reported is None else int(reported)
        life.chunks += 1
        life.state = FINAL if final else PREFILL
        self.counts["enqueue"] += 1
        if final:
            self.counts["final"] += 1

    def decoding(self, user):
        life = self.lives.get(int(user))
        if life is None or life.state != FINAL:
            raise PLifecycleError(f"first token of user {user} in state {self.state(user)}")
        life.state = DECODE
        self.counts["decode"] += 1

    def rebase(self, user, start):
        """A-10: the backend bound a BOUND life (no chunk yet) at ``start`` below its planned start (a lost prefix hit): the life starts there."""
        life = self.lives.get(int(user))
        if life is None or life.state != BOUND or life.chunks:
            raise PLifecycleError(f"rebase of user {user} in state {self.state(user)}")
        if not 0 <= int(start) <= life.start:
            raise PLifecycleError(f"rebase of user {user} to {start}: outside [0, {life.start}]")
        life.start = life.pos = int(start)
        life.reported = -1
        self.counts["rebase"] = self.counts.get("rebase", 0) + 1

    def abort(self, user):
        """-> the state the user was in (FREE: nothing to do). Any state -> FREE."""
        user = int(user)
        life = self.lives.pop(user, None)
        if life is None:
            return FREE
        if life.rid is not None and self.by_rid.get(life.rid) == user:
            del self.by_rid[life.rid]
        self.counts["abort"] += 1
        self.counts["abort_from"][life.state] += 1
        return life.state

    def check(self):
        """invariants (tests): rid <-> user is a bijection over the bound lives, positions inside the sequence."""
        for user, life in self.lives.items():
            assert life.state in STATES[1:], f"user {user}: state {life.state}"
            assert (
                life.start <= life.pos <= life.total
            ), f"user {user}: start {life.start} pos {life.pos} total {life.total}"
            assert (life.state == BOUND) == (life.chunks == 0), f"user {user}: {life.state} after {life.chunks} chunks"
            assert (life.state in (FINAL, DECODE)) == (
                life.pos == life.total
            ), f"user {user}: {life.state} at {life.pos} of {life.total}"
            if life.rid is not None:
                assert (
                    self.by_rid.get(life.rid) == user
                ), f"request {life.rid}: by_rid {self.by_rid.get(life.rid)} != {user}"
        for rid, user in self.by_rid.items():
            assert (
                user in self.lives and self.lives[user].rid == rid
            ), f"request {rid} maps to user {user} without that life"
        return True


# ---- the driver ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


class NoBackend:
    """``DSV41_PONE=1`` on a build without P's device side: fails at the first prefill (never a silent fallback to the rel7 prefill). TODO(store ST-1..ST-5, apc Ph2, tail Ph3)."""

    def _no(self, *a, **k):
        raise NotImplementedError("DSV41_PONE=1: this build has no P device backend (pone store / apc / tail tracks)")

    begin = chunk = wait = first = _no

    def drop(self, user):
        pass


class PPrefill:
    """The P-only prefill driver (module docstring). ``backend``: a ``PBackend``; ``cap``: ``PCapacity``; ``release_user``: optional callable(user) that returns pages + APC binding on abort."""

    def __init__(self, backend, cap=None, release_user=None, log=print, chunk_vis=None, restart=None, retry=None):
        self.backend = backend
        # (pone wire hunk, rr: callable(request id) that hands a request back to the scheduler to retry later (PBusy: no P slot now; nothing
        # computed, its published blocks stay): the plugin's request_retry_later; ``retried``: the users of the last ``run`` handed back)
        self.retry = retry
        self.retried = set()
        # (A-10: callable(request id) that restarts a request from position 0 with all its images: the plugin's request_restart_from_zero; ``restarted``: the users
        # of the last ``run`` whose request was handed back that way (they computed nothing))
        self.restart = restart
        self.restarted = set()
        self.cap = cap or PCapacity.from_env()
        self.release_user = release_user
        self.log = log
        # (the per-chunk vision slice: p_vision.chunk_vis(seq, start, n) -> vision_p.VisChunk, imported at the first image chunk; tests pass a stand-in)
        self.chunk_vis = chunk_vis
        self.lc = PLifecycle()
        # (pone wire hunk, store lever 4 pre-bind: user -> rid of a request bound at a decode step before its first P step (prebind); its
        # first piece then skips the bind)
        self._prebound = {}
        self._rsize = {}  # (DSV41_PONE_LANE: user -> (request id, its ONE chunk size), set at its begin: request_size)
        self._image_ok = None  # (whether backend.begin takes image=: _image_kw)
        self._begin_kw = None  # (pone wire hunk, VIEW_PREFIX: whether backend.begin takes keys=)
        self.released_at = {}  # (user -> monotonic time its request finished in DECODE: placement's hold rows)
        self._inflight = deque()
        self.last = {}
        self.stats = {
            "steps": 0,
            "chunks": 0,
            "chunk_tokens": 0,
            "pad_tokens": 0,
            "final_syncs": 0,
            "inflight_waits": 0,
            "early_returns": 0,
            "max_step_tokens": 0,
            "max_step_chunks": 0,
            "grid_cuts": 0,
            "unaligned_starts": 0,
        }
        # (P-slot watchdog, log only: consecutive prefill steps that enqueued no chunk because P's slot was busy; the
        # line names the holder from the last PBusy. DSV41_PONE_SLOT_WATCH steps, 0 = off)
        self._watch_n = int(os.environ.get("DSV41_PONE_SLOT_WATCH", "256") or 0)
        self._watch_idle = 0
        self._watch_next = 0
        self._watch_busy = None

    # ---- interface ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    def capacity(self):
        return self.cap

    def position(self, user):
        return self.lc.position(user)

    def user_of(self, rid):
        return self.lc.user_of(rid)

    def reported(self, user):
        return self.lc.reported(user)

    def abort(self, user):
        """finish / abort / preempt of the request on ``user``: its host plan goes (any state -> FREE); pages + APC binding through ``release_user`` when wired (module docstring).
        In-flight chunks of the user are NOT waited for: the device queue runs them before anything enqueued later can reuse the pages. -> the state the user was in.
        """
        old = self.lc.abort(user)
        self._prebound.pop(int(user), None)
        if (
            old == DECODE
        ):  # (placement (c): a finished request's conversation may come back to this user's row within seconds)
            self.released_at[int(user)] = time.monotonic()
        if old != FREE:
            self.backend.drop(int(user))
        if self.release_user is not None:
            self.release_user(int(user))
        return old

    def run(self, items, totals=None, finals=None, rids=None, vis=None, want_logits=False, nocommit=None):
        """the pieces of ONE prefill step (module docstring). -> {user: (token, logits)}; (0, None) for a non-final piece. ``nocommit``: users whose new binding
        never publishes (default: every image request in ``vis``; the adapter passes the vision track's ``bind_policy``: keyed image requests commit like text).
        """
        items = [PItem(*it) for it in items]
        self.restarted = set()
        users = [it.user for it in items]
        self.retried = set()
        if len(set(users)) != len(users):
            raise ValueError(f"a user appears twice in one prefill step: {users}")
        out, fin = {}, []
        step_tok = step_chunks = 0
        t0 = time.perf_counter()
        waits0 = self.stats["inflight_waits"]
        for it in items:
            u, st, e = int(it.user), int(it.start), int(it.end)
            total = int(totals[u]) if totals is not None and u in totals else e
            final = bool(finals[u]) if finals is not None and u in finals else e >= total
            rid = rids.get(u) if rids is not None else None
            life = self.lc.life(u)
            if life is not None and (life.state == DECODE or (rid is not None and life.rid != rid)):
                # the plugin releases a request (release_request -> abort) before its user takes another one; a user that still holds one here is a lost release: drop it, loudly
                self.log(
                    f"pone: user {u} still held request {life.rid} ({life.state}) when request {rid} arrived at {st}: dropped"
                )
                self.abort(u)
                life = None
            img = vis is not None and u in vis
            if life is not None and self._prebound.get(u) == rid and rid is not None and life.chunks == 0:
                # (pone wire hunk, pre-bind: the bind ran at a decode step; a piece at the bound start (or above it: the prebind's lost hit,
                # P computes from there) continues; one below it aborts and binds again)
                got_ = self._rsize.get(u)
                if img and lane_on() and got_ is not None and got_[0] == rid and got_[1] != max(self.cap.sizes):
                    # (tail 12-04: the prebind (a decode step) did not know it is an image request and bound it on the lane; image
                    #  requests run at the main size: bound again)
                    self.log(
                        f"pone: prebound image request {rid} (user {u}) on the {got_[1]} lane: bound again at the main size"
                    )
                    self.stats["prebind_lost_image"] = self.stats.get("prebind_lost_image", 0) + 1
                    self.abort(u)
                    life = None
                elif st < life.pos:
                    self.log(
                        f"pone: prebound request {rid} (user {u}) at {life.pos}, its first piece starts at {st}: bound again"
                    )
                    self.stats["prebind_lost"] = self.stats.get("prebind_lost", 0) + 1
                    self.abort(u)
                    life = None
                else:
                    if st > life.pos:
                        self.stats["lost_starts"] = self.stats.get("lost_starts", 0) + 1
                    st = life.pos
                    self.stats["prebind_used"] = self.stats.get("prebind_used", 0) + 1
            early = None
            if life is None and not img and PF.on("DSV41_PH_EARLY"):
                early = self._early_engram(u, it.tokens, st, e, total)
            if life is None:
                # ``vis`` holds every image request of the step (value: its VisionSeq so far, or None): bound nocommit (never published / resumed, PLAN.md J)
                noc = (u in nocommit) if nocommit is not None else (vis is not None and u in vis)
                self.lc.bind(u, rid, st, total, nocommit=noc)
                try:
                    got = self.backend.begin(
                        u, rid, st, total, noc, **self._keys_kw(it.tokens, total), **self._image_kw(img)
                    )
                except PBusy as e:
                    self._retry_later(u, rid, st, e)
                    out[u] = (0, None)
                    continue
                h = st if got is None else int(got)
                self._size_at(u, rid, h, total, image=img)
                if h != st:  # A-10: the backend could not honour the start (a lost prefix hit)
                    if not 0 <= h < st:
                        self.abort(u)
                        raise PLifecycleError(
                            f"backend began user {u} (request {rid}) at {h}, the piece starts at {st}"
                        )
                    if vis is not None and u in vis:
                        self._restart_from_zero(u, rid, st)
                        out[u] = (0, None)
                        continue
                    self.log(
                        f"pone: request {rid} on user {u}: its prefix hit at {st} was lost; P computes it from {h}"
                    )
                    self.lc.rebase(u, h)
                    self.stats["lost_starts"] = self.stats.get("lost_starts", 0) + 1
                    st = h
            if st % PIECE_GRID:
                # a piece start off the grid cannot be stored (p_store's key slab takes chunk starts at multiples of 512): it would assert inside the engine loop and stop the
                # server. ``_prefill_forward`` cuts every non-final piece end to the grid, so this is a bug upstream; the request is handed back for a restart from 0 (always
                # exact) instead of killing the engine, loudly
                self.stats["unaligned_starts"] += 1
                self.log(
                    f"pone: piece [{st}, {e}) of request {rid} (user {u}) starts off the {PIECE_GRID} grid (its P position {None if life is None else life.pos}): restarted from position 0"
                )
                self._restart_from_zero(u, rid, st)
                out[u] = (0, None)
                continue
            if not final:
                self._check_zone_cut(u, rid, st, e, total)
            busy = False
            plan = list(plan_chunks(st, e, self._sizes_for(u, rid, st, total, image=img), total=total))
            if early is not None and plan and tuple(early) == (plan[0].lo, plan[0].hi, plan[0].size):
                self.stats["ph_early_used"] = self.stats.get("ph_early_used", 0) + 1
            elif life is None and not img and plan and os.environ.get("DSV41_PFINT_EEARLY", "0") == "1":
                if early is not None:
                    self.stats["ph_early_missed"] = self.stats.get("ph_early_missed", 0) + 1
                # (a new request's first chunk: its Engram host bytes start on the engram workers now, behind the bind, under the restore and
                # the chunk's own host half; the chunk then only uploads them. Same bytes: used only for these exact ids and tail)
                f = getattr(self.backend, "epre_first", None)
                try:
                    n = f(u, it.tokens, plan[0].lo, plan[0].hi, plan[0].size) if f is not None else 0
                except Exception as e_:  # noqa: BLE001 - a prepack is a hint: the chunk computes its rows itself
                    n = 0
                    self.stats["epre_first_failed"] = self.stats.get("epre_first_failed", 0) + 1
                    if self.stats["epre_first_failed"] == 1:
                        self.log(
                            f"pone: DSV41_PFINT_EEARLY prepack failed ({type(e_).__name__}: {e_}); chunks compute their own rows"
                        )
                self.stats["epre_first"] = self.stats.get("epre_first", 0) + int(bool(n))
            for k_ch, ch in enumerate(plan):
                self._throttle()
                last = final and ch.hi == e
                # (text: None; an image request: the chunk's VisChunk)
                cv = self._chunk_vis(vis[u], ch.lo, ch.size) if img else None
                try:
                    ev = self.backend.chunk(u, it.tokens, ch.lo, ch.hi, ch.size, last, cv, bool(want_logits))
                except (
                    PBusy
                ) as e_:  # (a parked request's piece found no slot: raised before anything of the piece was enqueued)
                    if k_ch:
                        raise
                    self._retry_later(u, rid, st, e_)
                    busy = True
                    break
                self._inflight.append(ev)
                self.stats["chunks"] += 1
                self.stats["chunk_tokens"] += ch.hi - ch.lo
                self.stats["pad_tokens"] += ch.size - (ch.hi - ch.lo)
                step_tok += ch.size
                step_chunks += 1
            if busy:
                out[u] = (0, None)
                continue
            self.lc.enqueue(u, st, e, final, reported=it.reported)
            self._prebound.pop(u, None)
            if final:
                fin.append(u)
            else:
                out[u] = (0, None)
        self.stats["steps"] += 1
        self.stats["max_step_tokens"] = max(self.stats["max_step_tokens"], step_tok)
        self.stats["max_step_chunks"] = max(self.stats["max_step_chunks"], step_chunks)
        if step_chunks > 1:
            self.stats["multi_chunk_steps"] = self.stats.get("multi_chunk_steps", 0) + 1
            if self.stats["multi_chunk_steps"] in (1, 10, 100, 1000):
                # (a plugin without ``prefill_step_tokens`` packs several requests / a whole budget into one step; or a lost start recomputed from 0): the 2:1 bound does not hold for it
                self.log(
                    f"pone: a prefill step carried {step_chunks} P chunks ({step_tok} rows): one per step is the rule (#{self.stats['multi_chunk_steps']})"
                )
        if self._watch_n > 0:
            self._slot_watch(step_chunks)
        t1 = time.perf_counter()
        # (the step's timeline for the adapter's log line and the bottleneck report: host enqueue time incl. in-flight waits, the final sync)
        self.last = dict(
            chunks=step_chunks, rows=step_tok, final=len(fin), enqueue_ms=round(1e3 * (t1 - t0), 2), sync_ms=0.0,
            waits=self.stats["inflight_waits"] - waits0, inflight=len(self._inflight),
        )  # fmt: skip
        if not fin:
            self.stats["early_returns"] += 1
            return out
        # the sync: every enqueued chunk is done once the final ones are ("pending": this step's chunks + the earlier steps' still in flight)
        self.last["pending"] = len(self._inflight)
        if (
            os.environ.get("DSV41_PH_L4", "0") == "1"
        ):  # (lane rf-phost L4 option 2: the next request's HOST-only prep in this wait)
            from models.demos.blackhole.deepseek_v41_flash.tt import ph_l4 as PL4

            self.last["ph_l4"] = PL4.run_pending(self)
        got = self.backend.first(fin, bool(want_logits))
        self._inflight.clear()
        self.stats["final_syncs"] += 1
        self.last["sync_ms"] = round(1e3 * (time.perf_counter() - t1), 2)
        self.last["inflight"] = 0
        for u in fin:
            out[u] = got[u]
            self.lc.decoding(u)
        return out

    def _early_engram(self, u, tokens, st, e, total):
        """DSV41_PH_EARLY (lane rf-phost, default off, read per call): a new request's first chunk as the plan will cut it from its
        planned start (the lane's size rule at st) handed to the backend's Engram prepack BEFORE the bind, so the host bytes are computed
        while the bind / restore run (EEARLY submits them after). A lost hit (the bind returns h < st) or another plan: the chunk
        recomputes (a miss: the same bytes). -> (lo, hi, size) submitted, or None"""
        f = getattr(self.backend, "epre_at", None)
        if f is None:
            return None
        sizes = (request_size(st, total, self.cap.sizes),) if lane_on() else self.cap.sizes
        try:
            ch = plan_chunks(st, e, sizes, total=total)[0]
            n = f(u, tokens, ch.lo, ch.hi, ch.size)
        except Exception as e_:  # noqa: BLE001 - a prepack is a hint
            self.stats["ph_early_failed"] = self.stats.get("ph_early_failed", 0) + 1
            if self.stats["ph_early_failed"] == 1:
                self.log(
                    f"pone: DSV41_PH_EARLY prepack failed ({type(e_).__name__}: {e_}); chunks compute their own rows"
                )
            return None
        self.stats["ph_early"] = self.stats.get("ph_early", 0) + int(bool(n))
        return (int(ch.lo), int(ch.hi), int(ch.size)) if n else None

    def _retry_later(self, u, rid, st, why):
        """pone wire hunk (rr): PBusy for user u's request at ``st``: nothing of this piece was computed; the request's life ends here (a parked
        request's parked state and switch halos go: backend.drop) and the plugin retries it later (its blocks stay published: an APC hit
        resumes it). Loud without the hook / request id (the old behaviour: the step fails)."""
        self.abort(u)
        if self.retry is None or rid is None:
            raise PBusy(f"{why} (and no retry hook / request id to hand request {rid} back)") from why
        self.retry(rid)
        self.retried.add(u)
        self.stats["retries"] = self.stats.get("retries", 0) + 1
        self._watch_busy = str(why)
        self.log(
            f"pone: request {rid} (user {u}) at {st}: no P slot now ({why}): handed back to the scheduler to retry later"
        )

    def _slot_watch(self, step_chunks):
        """P-slot watchdog (log only): a holder that keeps P's slot while no chunk runs for DSV41_PONE_SLOT_WATCH prefill steps is a
        livelock (every other request is handed back on every step); logged at N, 4N, 16N, ... steps and when chunks run again
        """
        if step_chunks or not self.retried:
            if self._watch_idle >= self._watch_n:
                self.log(f"pone: P slot watchdog: chunks run again after {self._watch_idle} prefill steps without one")
            self._watch_idle = 0
            return
        self._watch_idle += 1
        k = self._watch_idle
        if k == self._watch_n or (k > self._watch_n and k == self._watch_next):
            self._watch_next = 4 * k
            self.stats["slot_watch"] = self.stats.get("slot_watch", 0) + 1
            self.log(
                f"pone: P slot watchdog: {k} prefill steps without a P chunk, every piece handed back; the slot's holder never "
                f"gets a chunk ({self._watch_busy})"
            )

    def _restart_from_zero(self, u, rid, st):
        """A-10, an image request whose hit was lost at bind time: vLLM stripped the pixels of the images below ``st``, so P cannot compute [0, st) here; the
        request computes nothing, its life ends, and the plugin restarts it from 0 with every image (the vis-rejected row's path). Loud without the hook / request id.
        """
        self.abort(u)
        if self.restart is None or rid is None:
            raise ValueError(
                f"pone: request {rid} on user {u} at {st} needs a restart from 0 and there is no restart hook / request id"
            )
        self.restart(rid)
        self.restarted.add(u)
        self.stats["restarts"] = self.stats.get("restarts", 0) + 1
        self.log(
            f"pone: request {rid} (user {u}) at {st}: restarted from position 0 (a lost prefix hit of an image request, or a piece start off the grid)"
        )

    def _chunk_vis(self, seq, lo, n):
        if self.chunk_vis is None:
            # (the vision track's module: ssinghal/pone-vis)
            from models.demos.blackhole.deepseek_v41_flash.tt import p_vision as PV

            self.chunk_vis = PV.chunk_vis
        return self.chunk_vis(seq, lo, n)

    def inflight(self):
        """chunks enqueued and not waited for (a step that returned early)"""
        return len(self._inflight)

    def drain(self):
        """wait for every chunk in flight (the vision tower's collectives must not interleave with P's: p_vision.tower_update's sync)"""
        while self._inflight:
            self.backend.wait(self._inflight.popleft())

    def bump(self, user, reported):
        """a piece that computed nothing (it would end inside an image span): vLLM's next piece starts at ``reported``, P resumes where it is"""
        self.lc.bump(user, reported)

    def _keys_kw(self, tokens, total):
        """pone wire hunk (VIEW_PREFIX, store 60ac9510753): {"keys": the request's token ids [total]} for backend.begin when it takes them
        and PONE_STORE_VIEW_PREFIX=1; else {}. Token ids are safe keys: the store keeps at most the APC hit's h, which already respects
        image identity, and an unpark compares with its own request's content only."""
        if os.environ.get("PONE_STORE_VIEW_PREFIX", "0") != "1" or tokens is None:
            return {}
        if self._begin_kw is None:
            import inspect

            ps = inspect.signature(self.backend.begin).parameters
            self._begin_kw = "keys" in ps or any(p.kind == p.VAR_KEYWORD for p in ps.values())
        if not self._begin_kw:
            return {}
        import numpy as np
        import torch

        t = tokens.reshape(-1) if hasattr(tokens, "reshape") else np.asarray(tokens).reshape(-1)
        t = t[: int(total)]
        t = t.to(torch.int64) if isinstance(t, torch.Tensor) else torch.as_tensor(np.asarray(t), dtype=torch.int64)
        return {"keys": t} if int(t.numel()) >= int(total) else {}

    def prebind(self, user, rid, start, total, nocommit=False, tokens=None):
        """pone wire hunk (store lever 4 pre-bind, plan pone_sched_to_wire.md 04:0xZ): bind request ``rid`` on ``user`` at its APC hit
        ``start`` at a DECODE step before its first P step (the plugin's prebind emit), so the deferred view rebuild runs as pieces between D's
        replays (rebuild_tick). -> the bound h, or None when declined (DEFER off, no hit, image / nocommit request, user or rid already
        bound, P busy). A failing bind aborts and raises. The request's first piece then skips the bind (run)."""
        u, st, total = int(user), int(start), int(total)
        why = None
        b = getattr(self.backend, "inner", self.backend)
        if os.environ.get("PONE_WIRE_DEFER_REBUILD", "0") != "1":
            why = "defer off"
        elif rid is None or st <= 0 or nocommit:
            why = "no hit / image"
        elif self.lc.life(u) is not None or self.lc.user_of(rid) is not None:
            why = "bound"
        elif not getattr(b, "free_slots", [None]) or getattr(getattr(b, "store", None), "binding", None) is not None:
            # (chunks of earlier requests may still be in flight: as run's own begin, the device queue orders them before the bind's work)
            why = "P busy"
        if why is not None:
            k = f"prebind_declined_{why.replace(' ', '_').replace('/', '')}"
            self.stats[k] = self.stats.get(k, 0) + 1
            return None
        self.lc.bind(u, rid, st, total, nocommit=False)
        try:
            got = self.backend.begin(u, rid, st, total, False, **self._keys_kw(tokens, total))
        except PBusy:
            self.abort(u)
            self.stats["prebind_declined_busy"] = self.stats.get("prebind_declined_busy", 0) + 1
            return None
        except BaseException:
            self.abort(u)
            raise
        h = st if got is None else int(got)
        self._size_at(u, rid, h, total)
        if h != st:
            if not 0 <= h < st:
                self.abort(u)
                raise PLifecycleError(f"prebind: backend began user {u} (request {rid}) at {h}, asked {st}")
            self.lc.rebase(u, h)  # (a lost hit: P computes from h, as run's lost start)
        self._prebound[u] = rid
        self.stats["prebinds"] = self.stats.get("prebinds", 0) + 1
        return h

    def _size_at(self, u, rid, h, total, image=False):
        """DSV41_PONE_LANE: the request's ONE chunk size from where the backend began it (h: its hit, or 0 when Phase A recomputes), the same
        rule the backend applies at its begin (request_size; ``image``: the main size, begin(image=True) tells the backend), so every chunk
        the plan hands it has that size"""
        if lane_on():
            self._rsize[int(u)] = (rid, request_size(h, total, self.cap.sizes, image=image))

    def _sizes_for(self, u, rid, st, total, image=False):
        """the sizes plan_chunks may use for user u's piece: the lane's per-request size (one size end to end), else every legal size (as before:
        full chunks of the largest, the smallest that holds the rest)"""
        if not lane_on():
            return self.cap.sizes
        got = self._rsize.get(int(u))
        if (
            got is None or got[0] != rid
        ):  # (no begin seen for this request here: the rule at the piece's start, as the backend's)
            got = (rid, request_size(st, total, self.cap.sizes, image=image))
            self._rsize[int(u)] = got
        return (got[1],)

    def _image_kw(self, image):
        """{"image": True} for backend.begin of an image request when the backend (and the backend it wraps, ApcBackend.inner) takes it:
        the backend then sizes the request at the main size as _size_at does (request_size(image=True)); else {} (text, or a backend
        without the argument: one size, or a test stand-in)"""
        if not image:
            return {}
        if self._image_ok is None:
            import inspect

            def takes(fn):
                ps = inspect.signature(fn).parameters
                return "image" in ps or any(q.kind == q.VAR_KEYWORD for q in ps.values())

            inner = getattr(self.backend, "inner", None)
            self._image_ok = takes(self.backend.begin) and (inner is None or takes(inner.begin))
        return {"image": True} if self._image_ok else {}

    def preunpark(self, rid):
        """pone wire hunk (rr switch pre-bind, coordinator 12-04 ~06:40Z): a PARKED request's next P step bound one decode step early: the
        backend's preunpark (P's slot, parking the holder if it must, and the store bound at c with its rebuild deferred: the pieces run
        between D's replays). -> c or None (declined: rid not a parked request of this driver, DEFER off, no slot)."""
        u = self.lc.user_of(rid)
        _flush_postq(self.backend)
        b = getattr(self.backend, "inner", self.backend)
        if u is None or u not in (getattr(b, "parked", None) or {}) or not hasattr(b, "preunpark"):
            self.stats["preunpark_declined"] = self.stats.get("preunpark_declined", 0) + 1
            return None
        c = b.preunpark(u)
        k = "preunparks" if c is not None else "preunpark_declined"
        self.stats[k] = self.stats.get(k, 0) + 1
        return c

    def prebound_user(self, rid):
        """pone wire hunk (pre-bind): the user a request is pre-bound on (no piece yet), else None"""
        return next((u for u, r in self._prebound.items() if r == rid), None) if rid is not None else None

    def rebuild_tick(self):
        """pone wire hunk (store lever 4): called after each of D's decode replays (generator decode_forward): the next pieces of the bound
        request's deferred rebuild (PONE_WIRE_DEFER_REBUILD=1, PoneBackend.rebuild_step); no-op without one.
        -> True while pieces remain"""
        b = getattr(self.backend, "inner", self.backend)
        f = getattr(b, "rebuild_step", None)
        if f is None:
            return False
        _flush_postq(self.backend)
        return bool(f())

    def _check_zone_cut(self, u, rid, st, e, total):
        """a non-final piece that crosses the split cut (a plugin without ``prefill_zone_cut``, or a lost start re-planned from below the cut): the zone
        takes two P chunks (still exact: p_tail.zone_flag); counted and logged (``zone_cut_missed``), never fatal"""
        if not split_on():
            return
        from models.demos.blackhole.deepseek_v41_flash.tt import p_tail as PT

        c = PT.piece_end(st, e, total, self.cap.step_tokens, split=True, align=False)
        if c < e:
            n = self.stats["zone_cut_missed"] = self.stats.get("zone_cut_missed", 0) + 1
            if n in (1, 10, 100, 1000):
                self.log(
                    f"pone: piece [{st}, {e}) of request {rid} (user {u}, {total} tokens) crosses the zone cut {c}: the tail zone takes two P chunks "
                    f"(plugin without prefill_zone_cut?) (#{n})"
                )

    def _throttle(self):
        while len(self._inflight) >= self.cap.inflight:
            self.stats["inflight_waits"] += 1
            self.backend.wait(self._inflight.popleft())


def _flush_postq(backend):
    """DSV41_PH_POSTQ: a commit the APC backend deferred runs before P work that goes to the inner backend directly"""
    f = getattr(backend, "flush_postq", None)
    if f is not None:
        f()


def vision_install_hook(cap, log=None):
    """-> callable(runtime) -> VisionP, or None. With ``P_VIS=1`` and ``DSV41_VISION=1`` the P backend calls it on P's runtime after ``build_runtime`` and BEFORE
    ``runtime.compile`` / rel7's first trace capture (the vision track's ``VisionP.install``: persistent buffers, the MoE heads' extended biases); the backend calls
    ``V.warm()`` before rel7's capture too. ``chunk_sizes``: every P chunk size (``PCapacity.sizes``)."""
    if os.environ.get("P_VIS", "0") != "1" or os.environ.get("DSV41_VISION", "0") != "1":
        return None

    def install(runtime):
        # (ssinghal/pone-vis)
        from models.demos.deepseek_v41_flash_d_p.tt.vision_p import VisionP

        return VisionP.install(runtime, chunk_sizes=list(cap.sizes), log=log or gen_log)

    return install


# rel7-prefill switches that P-only prefill never reads (only rel7's ``_prefill_interleaved`` / its row-aware capacity do): logged when set, the pone catalogs set them 0
REL7_PREFILL_INERT = (
    "DSV41_PIECE_LAG",
    "DSV41_SLIVER_EXTEND",
    "DSV41_PREFILL_ROW_AWARE",
    "DSV41_CONT_FIRST",
    "DSV41_RESUME_FROM_RECORD",
)


def build(gen):
    """the adapter's driver (``generator_vllm`` ``__init__``): None unless ``DSV41_PONE=1``. The device backend comes from the model (``Model.pone_backend()``, TODO store / apc / tail tracks);
    without one the first prefill fails loudly (``NoBackend``)."""
    if not enabled():
        return None
    mk = getattr(gen.m, "pone_backend", None)
    cap = PCapacity.from_env()
    vis_hook = vision_install_hook(cap)
    if not callable(mk):
        backend = NoBackend()
    else:
        try:
            backend = mk(vision_install=vis_hook)
        except TypeError:  # (a backend factory without the vision hook)
            if vis_hook is not None:
                gen_log("pone: the P backend takes no vision_install hook: image prefill on P is unavailable")
            backend = mk()
    for name in REL7_PREFILL_INERT:
        if os.environ.get(name, "0") == "1":
            gen_log(f"pone: {name}=1 is a rel7-prefill switch; P-only prefill ignores it")
    # DSV41_PROTECT_PARTIAL is NOT inert: the scheduler thread's free users of a row (``_free_users_of_row`` -> ``_protect_free``) keep at most Up users per row for new prompts / APC hit
    # reservations (rel7's prefill slots). P has no per-row prefill slot: off, also its live switch file.
    if os.environ.get("DSV41_PROTECT_PARTIAL", "0") == "1" or os.environ.get("DSV41_PROTECT_PARTIAL_FILE"):
        gen_log(
            "pone: DSV41_PROTECT_PARTIAL (rel7 prefill slots per row) forced off: it would cap APC hit reservations at Up users per row"
        )
    os.environ["DSV41_PROTECT_PARTIAL"] = "0"
    os.environ.pop("DSV41_PROTECT_PARTIAL_FILE", None)
    gen_log(
        f"pone ON: every prefill runs on P ({type(backend).__name__}); step {cap.step_tokens} tokens, sizes {cap.sizes}, {cap.step_users} request(s) per step, {cap.inflight} chunk(s) in flight"
    )
    if os.environ.get("DSV41_PH_TL", "0") == "1":
        from models.demos.blackhole.deepseek_v41_flash.tt import ph_tl

        ph_tl.install(gen_log)
    return PPrefill(backend, cap, release_user=None, log=gen_log, restart=_restart_hook, retry=_retry_hook())


def idle_check_after_release(gen):
    """``DSV41_PONE_IDLE_CHECK=1`` (default off; the Phase B server smoke's abort / release check A1, state/pone_apc_to_sched.md): once a release leaves no
    request on P and no live model user, run the backend's ``idle_check()`` (ApcBackend: index invariants, no request / reservation, every block's refs 0,
    pages free per row) and log ``DSV4.1 pone idle check: ok=<bool> <why>``. Host only. -> ok, or None when not checked.
    """
    if os.environ.get("DSV41_PONE_IDLE_CHECK", "0") != "1" or gen.pp is None:
        return None
    if gen.pp.lc.lives or getattr(gen.slots, "live", None):
        return None
    chk = getattr(gen.pp.backend, "idle_check", None)
    if chk is None:
        return None
    ok, why = chk()
    gen_log(f"DSV4.1 pone idle check: ok={bool(ok)} {why}")
    return bool(ok)


def gen_log(msg):
    try:
        from loguru import logger

        logger.opt(depth=1).info(msg)  # (the caller's function in the line, as the rel7 adapter's lines)
    except ImportError:  # (CPU test hosts)
        print(msg)


# ---- the adapter's P-only prefill (generator_vllm.prefill_forward with DSV41_PONE=1) --------------------------------------------------------------------------------------------------------------


def _resume_from_own_blocks(gen, i, rid, toks, total, st):
    """a piece at ``st`` > 0 of a request this driver does not hold and that has no reservation: a preempted request whose re-plan lost its reservation, or vLLM's own hit the model's
    index cannot honour. Ask the index for the deepest record of the request's own prefix at or below ``st`` (``_resume_from_record`` of the rel7 path, without the rel7 tracker). -> (user, hit)
    or None (start from 0)."""
    paged = getattr(gen, "paged", None)
    if paged is None or rid is None or total is None:
        return None
    # (the lookup does not know whether the request has images, and an image request runs at the main size: the main size's fit, which
    # implies the lane's)
    fits = lambda h, n, _img: resume_fits(h, n, image=True)  # noqa: E731
    try:
        plan = paged.idx.plan_hit(rid, toks, int(total), max_hit=int(st), fits=fits)
    except Exception:  # noqa: BLE001 - never worse than a recompute
        return None
    if plan is None or plan.hit_tokens <= 0 or plan.user < 0 or plan.user in gen.slots.live:
        if plan is not None and plan.hit_tokens > 0:
            paged.idx.cancel(rid)
        return None
    return plan.user, int(plan.hit_tokens)


def prebind_hook(gen, rid, user, hit, total):
    """pone wire hunk (pre-bind, sched's plugin 2957b0c: the runner's hand_prebinds, model thread, before the step's forward): pre-bind
    request ``rid`` at its APC hit. ``user`` -1: the user of rid's reservation (the plan_hit the scheduler just made; HitPlan.user, the
    global physical user). -> h or None (declined: no P driver, no reservation, a hit other than the reservation's, PPrefill.prebind's
    own declines)."""
    pp = getattr(gen, "pp", None)
    if pp is None:
        return None
    if pp.lc.user_of(rid) is not None:  # (a live request of P: rr's next pick, parked -> the switch pre-bind)
        return pp.preunpark(rid)
    u = int(user)
    if u < 0:
        a = getattr(getattr(pp, "backend", None), "apc", None)
        idx = getattr(a, "idx", None)
        plan = idx.reservation(rid) if idx is not None else None
        if plan is None or int(plan.user) < 0 or int(plan.hit_tokens) != int(hit):
            k = "prebind_declined_no_reservation"
            pp.stats[k] = pp.stats.get(k, 0) + 1
            return None
        u = int(plan.user)
    return pp.prebind(u, rid, int(hit), int(total), nocommit=False, tokens=None)


def prebind_cancel(gen, rid, why="cancel"):
    """pone wire hunk (pre-bind cancel, model thread): a pre-bound request that will not take its first piece as planned (aborted while
    waiting, its TTL expired, its hit changed at admission): P's binding goes (PPrefill.abort: the store's deferred plan dropped), the APC
    index binding goes (idx.release: pins, pages, user), the user's pages go (Model.release_user, as release_request). -> True when rid
    was pre-bound. The scheduler must not re-plan rid before this ran (one step later)."""
    pp = getattr(gen, "pp", None)
    u = pp.prebound_user(rid) if pp is not None else None
    if u is None:
        return False
    pp.abort(u)
    a = getattr(getattr(pp, "backend", None), "apc", None)
    if getattr(a, "idx", None) is not None:
        a.idx.release(rid)
    if hasattr(gen.m, "release_user"):
        gen.m.release_user(u)
    else:
        gen.m.pool.release(u)
    pp.stats["prebind_cancelled"] = pp.stats.get("prebind_cancelled", 0) + 1
    pp.log(f"pone: pre-bound request {rid} (user {u}) cancelled ({why}): P binding, APC binding and pages released")
    return True


def _retry_hook():
    """pone wire hunk (rr): the plugin's prefix_hooks.request_retry_later when it has one (sched's plugin), else None (PBusy stays loud)"""
    try:
        from vllm_tt_plugin.prefix_hooks import request_retry_later
    except ImportError:
        return None
    return request_retry_later


def _restart_hook(rid):
    """A-10: PPrefill's restart (an image request whose hit was lost at bind time) -> the plugin's ``request_restart_from_zero``; loud without it"""
    try:
        from vllm_tt_plugin.prefix_hooks import request_restart_from_zero
    except ImportError as e:
        raise ValueError(f"pone: image request {rid} needs a restart from 0 and the plugin has no restart hook") from e
    request_restart_from_zero(rid)


def _request_restarts(rejected, request_ids, phys):
    """the rows ``p_vision.prepare_step`` rejected -> the plugin restarts their requests from position 0 (``prefix_hooks.request_restart_from_zero``). A loud
    failure when the plugin has no such hook or the call carries no request ids (the row cannot be served correctly). -> the row indices.
    """
    rejected = set(rejected or ())
    if not rejected:
        return set()
    try:
        from vllm_tt_plugin.prefix_hooks import request_restart_from_zero
    except ImportError as e:
        raise ValueError(
            f"pone: image rows {sorted(rejected)} need a restart from 0 and the plugin has no restart hook"
        ) from e
    for i in sorted(rejected):
        rid = request_ids[i] if request_ids is not None and i < len(request_ids) else None
        if rid is None:
            raise ValueError(
                f"pone: image row {i} needs a restart from 0 and the call carries no request id (prefill_request_ids)"
            )
        request_restart_from_zero(rid)
        gen_log(
            f"pone: request {rid} (user {phys[i]}): vLLM's prefix hit hides images P would compute: restarted from position 0 with every image"
        )
    return rejected


def place(gen, toks, starts, ends, empty_slots, request_ids=None, totals=None):
    """users of the rows of one P-only prefill call: a continuation keeps the user its request is bound to (by request id, else by the token prefix the tracker recorded); a new request
    on a reserved APC hit takes the reserved user; any other new request claims a free user that no hit reserved. -> (phys, starts, hit rows) with the effective starts (a continuation
    resumes at P's own position, which is behind vLLM's start when an earlier piece was cut before an image span; a lost start -> own blocks or 0) and the row indices that start on a
    prefix hit (the vision state of the user's previous request must not survive them).
    """
    N = len(ends)
    pp = gen.pp
    avoid = gen.paged.idx.reserved_all() if getattr(gen, "paged", None) is not None else set()
    phys, eff, hits = [None] * N, list(starts), set()
    ctx = None  # (DSV41_PONE_PLACEMENT=ctx: the live context per user, read once a call, updated by each new claim)
    for i in range(N):
        st, slot = int(starts[i]), int(empty_slots[i])
        rid = request_ids[i] if request_ids is not None and i < len(request_ids) else None
        p = pp.user_of(rid) if rid is not None else None
        if p is None and st > 0 and rid is None:
            p = gen.inprog.find(st, toks[i, :st], exclude=[q for q in phys if q is not None])
        if p is not None and pp.reported(p) == st:  # a continuation (vLLM's start is where it believes the request is)
            gen.slots.bind(slot, p)
            gen.slots.live.add(p)
            phys[i], eff[i] = p, pp.position(p)
            continue
        if p is not None:  # its P state is not at st: the request starts a new life (abort + own blocks)
            gen_log(f"pone: request {rid} on user {p} at {st}, its P state ends at {pp.position(p)}: restarted")
            pp.abort(p)
            if hasattr(gen.m, "release_user"):
                gen.m.release_user(p)
            gen.slots.live.discard(p)
        if st > 0 and getattr(gen, "paged", None) is not None and rid is not None:
            plan = gen.paged.idx.reservation(rid)
            if plan is not None and plan.hit_tokens == st and plan.user not in gen.slots.live and plan.user not in phys:
                gen.slots.bind(slot, plan.user)
                gen.slots.live.add(plan.user)
                phys[i] = plan.user
                hits.add(i)
                continue
        if st > 0:
            rr = _resume_from_own_blocks(gen, i, rid, toks[i], None if totals is None else totals[i], st)
            if rr is not None:
                gen.slots.bind(slot, rr[0])
                gen.slots.live.add(rr[0])
                phys[i], eff[i] = rr
                hits.add(i)
                continue
            gen_log(
                f"pone: piece at {st} of request {rid} has no P state and no cached prefix: computed from position 0"
            )
            eff[i] = 0
        new_len = int(totals[i]) if totals is not None else int(ends[i])
        if ctx is None and placement() != "count":
            ctx = live_context(gen)
        phys[i] = _claim_new(gen, slot, set(avoid) | {x for x in phys if x is not None}, new_len, ctx)
    if len(set(phys)) != N:
        raise ValueError(f"pone: duplicate users {phys} for slots {empty_slots}")
    return phys, eff, hits


PLACEMENTS = ("count", "ctx", "fit")


def placement():
    """DSV41_PONE_PLACEMENT (read per call): ``count`` (default) = the rel7 adapter's choice below (claim_balanced counts the PREFILLS in progress per row;
    decoding users do not count, so a new prompt can land next to a long decoder while another row is empty); ``ctx`` = audit-base's PLACEMENT rule
    (state/pone_audit-base_to_sched.md 12-03 20:28Z): the row with the smallest total live context among rows with a free user (SlotTable.claim_least_context);
    ``fit``: the row that gives the smallest busiest row after the admission, ties to the heaviest such row (best fit). APC hits keep their reserved user in
    every mode (no cross-row copy at B=8)."""
    v = os.environ.get("DSV41_PONE_PLACEMENT", "count").strip().lower()
    if v not in PLACEMENTS:
        raise ValueError(f"DSV41_PONE_PLACEMENT={v!r}: one of {PLACEMENTS}")
    return v


def live_context(gen):
    """{physical user: tokens it holds or will hold} over the live users: the token book (prompt + every token fed in decode) or, for a prompt still in
    prefill on P, its whole length (the life's total)"""
    out = {}
    book = getattr(gen, "book", None)
    lives = gen.pp.lc.lives if getattr(gen, "pp", None) is not None else {}
    for q in gen.slots.live:
        n = int(book.n[q]) if book is not None else 0
        life = lives.get(int(q))
        out[int(q)] = max(n, int(life.total)) if life is not None else n
    return out


def apc_free_pages(gen):
    """{mesh row: free APC pages} of the paged prefix cache's block index (the ctx / fit tie-break), or None (no paged cache, or
    DSV41_PONE_PLACEMENT_TIE=row: the lowest row, the first version)"""
    if os.environ.get("DSV41_PONE_PLACEMENT_TIE", "pages").strip().lower() == "row":
        return None
    idx = getattr(getattr(gen, "paged", None), "idx", None)
    if idx is None or not hasattr(idx, "stats"):
        return None
    try:
        return {r: int(row["pages_free"]) for r, row in enumerate(idx.stats()["rows"])}
    except Exception:  # noqa: BLE001 (a tie-break input never fails a placement)
        return None


def hold_users(gen, now=None):
    """placement (c) "ctxhome" (coordinator 12-04): the free users whose request finished in the last DSV41_PONE_PLACEMENT_HOLD_S seconds (default 3;
    0 = off): that conversation's next turn hits only on their row (no cross-row copy), so a new request without a hit takes one of them only
    when no other free user is left"""
    hold = float(os.environ.get("DSV41_PONE_PLACEMENT_HOLD_S", "3") or 0)
    pp = getattr(gen, "pp", None)
    if hold <= 0 or pp is None or not getattr(pp, "released_at", None):
        return set()
    now = time.monotonic() if now is None else now
    for u in [u for u, t in pp.released_at.items() if now - t >= hold or u in gen.slots.live]:
        del pp.released_at[u]  # (expired, or the user is taken again: by its own next turn or by another request)
    return set(pp.released_at)


def _bucket_key(gen, U):
    """DSV41_QW292_PLACE=1 (default off) with load-based decode traces: the placement key 'decode bucket after the admission' (SlotTable.bucket_after),
    ranked right after the held users, so that a new request does not raise the in-row index of the live set while a lower free user exists
    (a round runs the smallest trace that covers the highest in-row index of any live user). None otherwise."""
    sets = getattr(gen, "spec_bucket_sets", None)
    if not U or not sets or os.environ.get("DSV41_QW292_PLACE", "0") != "1":
        return None
    sw = os.environ.get("DSV41_QW292_PLACE_FILE")
    if sw:  # live switch (A/B inside one boot): a file holding 0 = the shipped placement
        try:
            with open(sw) as f_:
                if f_.read().strip() == "0":
                    return None
        except OSError:
            pass
    return gen.slots.bucket_after(U, sorted(sets) + [U])


def _claim_new(gen, slot, avoid, new_len=0, ctx=None):
    """a free user for a new request: the rel7 adapter's choice (lowest in-row index when decode / slot buckets are on, else balanced over the rows when the rows have few prefill slots, else
    the slot's own user), minus the users reserved for APC hits; DSV41_PONE_PLACEMENT=ctx: the least-context row (``placement``)
    """
    U = getattr(gen, "U", None)
    ukey = _bucket_key(gen, U)
    if U and ctx is not None:
        rows = {}
        for q, n in ctx.items():
            if q in gen.slots.live:
                rows[q // U] = rows.get(q // U, 0) + int(n)
        mode = placement()
        free = apc_free_pages(gen)
        held = hold_users(gen)
        p = gen.slots.claim_least_context(
            slot, ctx, U, avoid, new_len=new_len, fit=mode == "fit", row_free=free, hold_users=held, ukey=ukey
        )
        gen_log(
            f"pone placement {mode}: a new request of {int(new_len)} tokens -> user {p} (row {p // U}); live context per row before {dict(sorted(rows.items()))}; free APC pages {free}; held users {sorted(held)}"
        )
        return p
    load = {}
    for p_ in gen.inprog.users:
        load[p_ // U if U else 0] = load.get(p_ // U if U else 0, 0) + 1
    m = gen.m
    if (getattr(gen, "bucketing", False) or (hasattr(m, "slot_buckets_active") and m.slot_buckets_active())) and U:
        return gen.slots.claim_packed(slot, load, U, avoid)
    Up = getattr(m, "Up", None)
    if U and Up and Up < U:
        return gen.slots.claim_balanced(slot, load, U, avoid, ukey=ukey)
    return gen.slots.claim([slot], avoid)[0]


class _CallProf:
    """DSV41_PFSHORT_PROF=<dir> (default off; diagnostics): a file ``<dir>/start`` holding "<N> <tag>" profiles (cProfile) the next N
    prefill_forward calls, one profile per population ("short": one piece whose part P computes is < 128 tokens; "other"), dumped as
    ``<dir>/pfprof_<tag>_<population>.pstats``, then ``<dir>/done_<tag>`` is written. A new tag in ``start`` starts another round. Checked
    once per call (one stat while idle)."""

    def __init__(self, d):
        self.dir, self.left, self.tag, self.profs, self.mtime = d, 0, None, {}, None

    def _arm(self):
        f = os.path.join(self.dir, "start")
        try:
            mt = os.stat(f).st_mtime_ns
        except OSError:
            return False
        if mt == self.mtime:
            return False
        self.mtime = mt
        try:
            with open(f) as fh:
                n, tag = (fh.read().split() + ["0", "x"])[:2]
            n = int(n)
        except (OSError, ValueError):
            return False
        if n <= 0 or os.path.exists(os.path.join(self.dir, f"done_{tag}")):
            return False
        self.left, self.tag, self.profs = n, tag, {}
        return True

    def run(self, pop, fn):
        if self.left <= 0 and not self._arm():
            return fn()
        import cProfile

        pr = self.profs.get(pop)
        if pr is None:
            pr = self.profs[pop] = cProfile.Profile()
        pr.enable()
        try:
            return fn()
        finally:
            pr.disable()
            self.left -= 1
            if self.left <= 0:
                for k, v in self.profs.items():
                    v.dump_stats(os.path.join(self.dir, f"pfprof_{self.tag}_{k}.pstats"))
                with open(os.path.join(self.dir, f"done_{self.tag}"), "w") as fh:
                    fh.write(f"{sorted(self.profs)}\n")
                gen_log(f"DSV4.1 pfshort prof {self.tag}: dumped to {self.dir} ({sorted(self.profs)})")
                self.profs = {}


_PROF = [None, False]


def _call_prof():
    if not _PROF[1]:
        _PROF[1] = True
        d = os.environ.get("DSV41_PFSHORT_PROF", "")
        _PROF[0] = _CallProf(d) if d else None
    return _PROF[0]


def prefill_forward(gen, tokens, ends, empty_slots, start_pos, *args, **kw):
    """``_prefill_forward`` (below), under DSV41_PFSHORT_PROF's profiler when it is set"""
    PF.refresh()
    if os.environ.get("DSV41_PH_TL", "0") == "1":
        return _ph_tl_call(gen, tokens, ends, empty_slots, start_pos, *args, **kw)
    prof = _call_prof()
    if prof is None:
        return _prefill_forward(gen, tokens, ends, empty_slots, start_pos, *args, **kw)
    st = (
        start_pos.tolist()
        if hasattr(start_pos, "tolist")
        else (start_pos if start_pos is not None else [0] * len(ends))
    )
    pop = "short" if len(ends) == 1 and int(ends[0]) - int(st[0]) < 128 else "other"
    return prof.run(pop, lambda: _prefill_forward(gen, tokens, ends, empty_slots, start_pos, *args, **kw))


def _ph_loghash(res, rid_map):
    """DSV41_PH_LOGHASH (lane rf-phost exactness probe, default off, read per call): one log line per final row whose first-token logits
    the call returned (host sampling: a sampled request): the sha1 of the fp32 row and its argmax, by request id"""
    import hashlib

    for p, (tok, lg) in res.items():
        if lg is None:
            continue
        a = lg.float().contiguous().cpu().numpy()
        rid = rid_map.get(p) if rid_map is not None else None
        gen_log(
            f"DSV4.1 ph_loghash rid={rid} sha1={hashlib.sha1(a.tobytes()).hexdigest()} argmax={int(a.argmax())} n={a.size}"
        )


def _ph_tl_call(gen, tokens, ends, empty_slots, start_pos, *args, **kw):
    """DSV41_PH_TL=1 (diagnostics): the call under tt/ph_tl.py's timeline (and DSV41_PFSHORT_PROF's profiler when set)"""
    from models.demos.blackhole.deepseek_v41_flash.tt import ph_tl

    ph_tl.call_begin(gen)
    try:
        prof = _call_prof()
        if prof is None:
            return _prefill_forward(gen, tokens, ends, empty_slots, start_pos, *args, **kw)
        st = (
            start_pos.tolist()
            if hasattr(start_pos, "tolist")
            else (start_pos if start_pos is not None else [0] * len(ends))
        )
        pop = "short" if len(ends) == 1 and int(ends[0]) - int(st[0]) < 128 else "other"
        return prof.run(pop, lambda: _prefill_forward(gen, tokens, ends, empty_slots, start_pos, *args, **kw))
    finally:
        last = getattr(getattr(gen, "pp", None), "last", None) or {}
        ph_tl.call_end(gen, dict(step=last, ends=[int(e) for e in ends], pieces=getattr(gen, "_ph_pieces", None)))


def _prefill_forward(
    gen,
    tokens,
    ends,
    empty_slots,
    start_pos,
    device_sampling,
    sampling_params=None,
    mm=None,
    prefill_final=None,
    prefill_total=None,
    request_ids=None,
):
    """``generator_vllm.prefill_forward`` with ``DSV41_PONE=1``: the pieces of one plugin prefill step -> ``PPrefill.run``. Host bookkeeping only (users, token book, tracker for the decode's
    parked positions, spec flags, first tokens); the device work is the backend's.

    Images (``images_enabled()``, default off until the store / apc / tail tracks land; the vision track's ``p_vision``): before P's chunks, ONE call
    ``p_vision.prepare_step`` does rel7's per-step vision work (no tower -> refuse; piece ends cut so no piece ends inside an image span, a piece with nothing
    before the image skipped; a new request's hit drops the user's old vision state; the tower's ``update_many`` after draining P's chunks in flight). Every
    image request of the step goes to ``PPrefill.run`` in ``vis`` ({user: VisionSeq or None}): bound nocommit, and each of its P chunks gets
    ``p_vision.chunk_vis(seq, chunk start, chunk size)``. A cut piece's next piece resumes at P's position (``PItem.reported``); a skipped piece of a request
    in progress is bumped (``PPrefill.bump``).
    """
    import torch

    from models.demos.blackhole.deepseek_v41_flash.tt import vllm_state as VS

    N = len(ends)
    ends = [int(e) for e in ends]
    starts = (
        [int(x) for x in (start_pos.tolist() if hasattr(start_pos, "tolist") else start_pos)]
        if start_pos is not None
        else [0] * N
    )
    toks = tokens.reshape(N, -1)
    rows_mm = [gen._mm_row(mm, i) for i in range(N)]
    spans = [gen._mm_spans(mm, i) for i in range(N)]
    img_rows = [i for i in range(N) if rows_mm[i][0] is not None or spans[i]]
    if img_rows and not images_enabled():
        raise NotImplementedError(
            "DSV41_PONE=1: image prefill on P is off (DSV41_PONE_IMAGES=0 until the store / apc / tail tracks land; PLAN.md J)"
        )
    if empty_slots is None:
        used = {gen.slots.phys[s] for s in range(gen.max_num_seqs) if gen.slots.phys[s] in gen.slots.live}
        empty_slots = [s for s in range(gen.max_num_seqs) if gen.slots.phys[s] not in used][:N]
    finals = [bool(f) for f in prefill_final] if prefill_final is not None and len(prefill_final) == N else None
    totals = [int(x) for x in prefill_total] if prefill_total is not None and len(prefill_total) == N else None
    t0 = time.perf_counter()
    phys, eff, hits = place(gen, toks, starts, ends, [int(s) for s in empty_slots], request_ids, totals)
    if AS.TL:
        AS.tl_mark("pf_t0", t0)
        AS.tl_mark("pf_placed")
    items = [PItem(phys[i], toks[i], eff[i], ends[i]) for i in range(N)]
    total_map = {phys[i]: (totals[i] if totals is not None else ends[i]) for i in range(N)}
    vis_map, skipped, noc_users, restart = None, set(), None, set()
    if images_enabled() and (img_rows or getattr(gen, "vbook", None) is not None):
        # (the vision track's module, ssinghal/pone-vis)
        from models.demos.blackhole.deepseek_v41_flash.tt import p_vision as PV

        live = {p for p in phys if gen.pp.lc.state(p) in (BOUND, PREFILL)}
        got = PV.prepare_step(
            getattr(gen, "vbook", None),
            [tuple(it[:4]) for it in items],
            rows_mm,
            {phys[i]: spans[i] for i in range(N)},
            [gen._mm_salt(mm, i) for i in range(N)],
            hits,
            live,
            p_inflight=gen.pp.inflight() > 0,
            sync=gen.pp.drain,
            log=gen_log,
        )
        # (items, skipped, seqs), or (items, skipped, rejected, seqs) since vis 7d7eab69ec8: ``rejected`` = a new image request on a vLLM prefix hit
        # P cannot honour (vLLM stripped the pixels of images P would compute: the 10-31 bug). Such a row computes nothing; the plugin restarts the
        # request from position 0 with every image (``prefix_hooks.request_restart_from_zero``; coordinator 12-03, state/pone_sched_to_vis.md)
        cut, skipped, seqs = got[0], got[1], got[-1]
        restart = _request_restarts(got[2] if len(got) == 4 else set(), request_ids, phys)
        items = [PItem(p, t, st, e, None if e >= ends[i] else ends[i]) for i, (p, t, st, e) in enumerate(cut)]
        vis_map = {phys[i]: seqs.get(phys[i]) for i in img_rows}
        vis_map.update({p: q for p, q in seqs.items() if p in phys})
        # the binding of an image request: nocommit unless image keys (rel7's DSV41_APC_IMG_KEYS, the vision track's bind_policy)
        noc_users = {phys[i] for i in img_rows if PV.bind_policy(spans[i], rows_mm[i][0])["nocommit"]}
    # a piece that does not end its prompt must end on the resume grid, whatever cut it: vLLM rolls a piece back to the FIRST token of an image whose encoder output is not cached
    # (an arbitrary offset that is not "inside" the span, so the span cut above leaves it), P would stop there and the request's next piece would start off the grid (the customer's
    # 362,775-token image request: the next chunk's first key-slab entry 58653 was not a multiple of 256, an assertion that stopped the engine). The piece is cut to the grid below
    # its end; vLLM's next piece (at its own end) resumes at P's position (``reported``); a piece with nothing to compute below its end is skipped like an image cut.
    for i, it in enumerate(items):
        if i in skipped or i in restart:
            continue
        if it.end >= total_map[it.user] or it.end % PIECE_GRID == 0:
            continue
        c = it.end // PIECE_GRID * PIECE_GRID
        gen.pp.stats["grid_cuts"] += 1
        gen_log(
            f"pone: piece [{it.start}, {it.end}) of user {it.user} does not end on the {PIECE_GRID} grid: "
            f"{'nothing to compute below it' if c <= it.start else f'shortened to [{it.start}, {c})'}"
        )
        if c <= it.start:
            skipped.add(i)
        else:
            items[i] = PItem(it.user, it.tokens, it.start, c, it.reported if it.reported is not None else ends[i])
    final_map = {
        it.user: (finals[i] if finals is not None else it.end >= total_map[it.user]) and it.end >= total_map[it.user]
        for i, it in enumerate(items)
    }
    rid_map = {phys[i]: request_ids[i] for i in range(N)} if request_ids is not None and len(request_ids) == N else None
    samp = VS.row_sampling(sampling_params, N) if device_sampling else None
    sampled = [] if samp is None else [i for i in range(N) if not VS.row_is_greedy(samp[0][i], samp[1][i])]
    new_life = [
        i
        for i in range(N)
        if gen.pp.lc.state(phys[i]) in ("FREE", "DECODE")
        or (rid_map is not None and gen.pp.lc.life(phys[i]).rid != rid_map[phys[i]])
    ]
    if samp is not None:
        for i in new_life:
            if samp[3][i] is not None:
                gen.gens[phys[i]] = torch.Generator().manual_seed(int(samp[3][i]))
            else:
                gen.gens.pop(phys[i], None)
    want_logits = (not device_sampling) or bool(sampled)
    pa = getattr(gen.m, "apc_paged", None) if getattr(gen, "paged", None) is not None else None
    if (
        pa is not None and os.environ.get("DSV41_APC_LITERAL", "0") == "1"
    ):  # (the request id + salt the APC binding of ``backend.begin`` keys its chain with, as the rel7 path)
        for i, p in enumerate(phys):
            pa.set_info(
                p,
                spans[i],
                gen._mm_salt(mm, i),
                request_ids[i] if request_ids is not None and i < len(request_ids) else None,
            )
    if (
        pa is not None and getattr(pa, "tier", None) is not None
    ):  # DSV41_TIER=1: the request's pin hint (seconds, plugin ``mm_pin``) reaches the index before the bind
        for i in range(N):
            pin = gen._mm_pin(mm, i)
            if pin and request_ids is not None and i < len(request_ids):
                pa.set_pin(request_ids[i], pin)
    run = [it for i, it in enumerate(items) if i not in skipped and i not in restart]
    if os.environ.get("DSV41_PH_TL", "0") == "1":
        gen._ph_pieces = [(int(it.user), int(it.start), int(it.end), int(total_map[it.user])) for it in run]
    if run:
        if AS.TL:
            AS.tl_mark("pf_run0")
        res = gen.pp.run(run, total_map, final_map, rid_map, vis_map, want_logits, nocommit=noc_users)
        if PF.on("DSV41_PH_LOGHASH"):
            _ph_loghash(res, rid_map)
        if AS.TL:
            AS.tl_mark("pf_run1")
        # (A-10: rows whose request P handed back to the plugin for a restart from 0 computed nothing: like the vis-rejected rows)
        restart = set(restart) | {i for i in range(N) if phys[i] in getattr(gen.pp, "restarted", ())}
        # (pone wire hunk, rr: rows handed back to retry later (PBusy) computed nothing either: their token dropped, the request re-queued)
        restart |= {i for i in range(N) if phys[i] in getattr(gen.pp, "retried", ())}
    else:
        res, gen.pp.last = {}, {"skipped": len(skipped), "restart": len(restart)}
    for i in restart:  # (nothing computed; the plugin drops this row's token and preempts the request)
        res[phys[i]] = (0, None)
    # skipped pieces: nothing computed (the plugin discards the token of a non-final piece; vLLM's next piece starts at its end)
    for i in skipped:
        p = phys[i]
        res[p] = (0, None)
        if gen.pp.lc.state(p) in (BOUND, PREFILL):
            gen.pp.bump(p, ends[i])
    for i, p in enumerate(phys):
        if i in skipped or i in restart:
            continue
        gen.book.set_prompt(p, toks[i, : items[i].end].reshape(-1))
        gen.inprog.update(
            p, items[i].end, toks[i]
        )  # (the decode step parks a user in prefill at its P end; decode_forward drops it once it decodes)
        if gen.spec is not None:
            gen.spec_has[p] = False
            if i in new_life:
                gen.spec_ok[p] = True
            if ends[i] > gen.spec_isl_max:
                gen.spec_ok[p] = False
    gen.timing["prefill"] = time.perf_counter() - t0
    gen._calls["prefill"] += 1
    if AS.TL:
        AS.tl_mark("pf_exit")
    # one line per prefill step (the bottleneck report parses it; ``prefill done in`` as the rel7 adapter's line)
    gen_log(
        f"DSV4.1 pone prefill done in {gen.timing['prefill']:.4f} s: users {phys} pieces {[(int(it.start), int(it.end)) for it in items]} "
        f"step {json.dumps(gen.pp.last, separators=(',', ':'))}"
    )
    every = int(os.environ.get("DSV41_PONE_STATS_EVERY", "256"))
    if every > 0 and gen.pp.stats["steps"] % every == 0:
        gen_log(
            f"DSV4.1 pone stats {json.dumps(gen.pp.stats, separators=(',', ':'))} lifecycle {json.dumps(gen.pp.lc.counts, separators=(',', ':'))}"
        )
    if device_sampling:
        first = [int(res[p][0]) for p in phys]
        for i in sampled:
            lg = res[phys[i]][1]
            if lg is not None:
                first[i] = VS.sample_from_logits(lg.float(), samp[0][i], samp[1][i], samp[2][i], gen._gen_for(phys[i]))
        return torch.tensor(first, dtype=torch.int32).reshape(N)
    vocab = next((int(res[p][1].numel()) for p in phys if res[p][1] is not None), 0)
    return (
        torch.stack([res[p][1] if res[p][1] is not None else torch.zeros(vocab) for p in phys])
        .float()
        .reshape(N, 1, -1)
    )
