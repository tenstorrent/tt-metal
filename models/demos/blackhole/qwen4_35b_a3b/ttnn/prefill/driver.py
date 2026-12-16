# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""C3: SP4 prefill driver skeleton (host side, NO device import): chunk plan, per-user slot binding, request lifecycle, the decode hand-off
checklist, the 4-chip collective hooks and the host PLE-rows pipeline.  The device work is a ``Backend`` (one-chip components C1 GDN, C2 QSA,
C3 MoE / HC / PLE / head glue, or their 4-chip SP4 composition at integration); this file owns the ORDER and the CONTRACT.

Contract (b6/PREFILL_DECISION.md s4, D-47): prefill writes the decode state layouts directly (storage-first); the request runs whole-machine
chunks of 4096-8192 tokens serially; the first token and the MTP tap (R after layer 39) come from the decode head on the LAST prompt token.

* ``plan_chunks``: all chunks but the last carry ``chunk`` real tokens; the last is padded to a multiple of ``ALIGN`` = 128 (4 chips x one 32-row tile,
  and the moe_compute call size).  Pad tokens are EOS ids with zero PLE rows; every component masks them (GDN ``t_valid``, QSA masked SDPA and no pool write
  past ``n_real``, PLE ``n_valid`` tail, pad rows of MoE / HC / matmuls are row independent and dropped).  ``padded_end <= slot rows`` is checked.
* ``SlotTable``: user -> (decode lane, QSA dp pair, QSA slot); fit = ``prompt + max_new <= context`` (the decode pool holds context + a 128-row window).
* ``PrefillDriver.prefill_forward``: bind -> begin (zero the lane's state) -> chunks (PLE rows of chunk c+1 prefetched while chunk c runs) -> finish (head on
  the last row, hand-off) -> verify the checklist -> first token.  Any failure aborts the lane (state zeroed, slot freed) and re-raises.
* ``Hooks``: the five ring collectives of the SP4 layer schedule (``SP4_LAYER_SCHEDULE``), identity on one chip.
"""

from __future__ import annotations

import enum
import os
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.config import FULL, LINEAR

ALIGN = (
    128  # tokens: 4 chips x 32-row tile; also the moe_compute call size and the QSA index / GDN scan block multiples
)
MAX_CHUNK = 8192
MIN_CHUNK = ALIGN
DECODE_WINDOW = 128  # pool rows past the context (ttnn/state.py)
PLE_SLOTS = 9
GDN_RING = 4
PLE_TAIL = 2  # host n-gram history = the last (ngram_size - 1) raw tokens


class PromptTooLong(ValueError):
    """The prompt (plus its decode budget) does not fit the per-user pool slot: refuse the request (4xx upstream), never run it."""


class SlotBusy(RuntimeError):
    pass


class HandoffIncomplete(RuntimeError):
    pass


class Cancelled(RuntimeError):
    """``PrefillDriver.cancel`` was honoured between two chunks."""


# ---------------------------------------------------------------------------------------------------------------- chunk plan
@dataclass(frozen=True)
class Chunk:
    index: int
    start: int  # first token position
    n_real: int  # real tokens
    n_pad: int  # rows the device runs (multiple of ALIGN)
    last: bool

    @property
    def end(self) -> int:
        return self.start + self.n_real

    @property
    def padded_end(self) -> int:
        return self.start + self.n_pad


def width_buckets() -> tuple:
    """D-343 (S2 window 5: each NEW padded chunk width W pins 256 B/bank of L1_SMALL for ever, SP4_L1SMALL.md; the 4096 B region holds ~8 of the 32 widths a prompt of <= 8192 tokens can have): env
    ``QWEN4_PF_WIDTH_BUCKETS`` = comma list of widths (multiples of ``ALIGN`` up to ``MAX_CHUNK``).  Every chunk is padded up to the smallest listed width that holds it, so only the listed widths are ever built.
    Unset / empty = off (the plan is the plain 128-aligned one, unchanged)."""
    raw = os.environ.get("QWEN4_PF_WIDTH_BUCKETS", "").strip()
    if not raw:
        return ()
    b = tuple(sorted({int(x) for x in raw.split(",") if x.strip()}))
    if not b or any(w % ALIGN or not MIN_CHUNK <= w <= MAX_CHUNK for w in b):
        raise ValueError(
            f"QWEN4_PF_WIDTH_BUCKETS={raw!r}: widths must be multiples of {ALIGN} in [{MIN_CHUNK}, {MAX_CHUNK}]"
        )
    return b


NGRAM_TAIL = 2  # PLE n-gram history: the previous two raw tokens (ple_rows.initial_tail: len(multipliers) - 1)


def grid_chunk(chunk: int = 4096) -> int:
    """Width of every FULL chunk of the cold plan = the record grid of the prefix cache (the widest bucket <= ``chunk`` when ``QWEN4_PF_WIDTH_BUCKETS`` is set, else ``chunk``)."""
    buckets = width_buckets()
    if not buckets:
        return chunk
    fit = [w for w in buckets if w <= chunk]
    if not fit:
        raise ValueError(f"QWEN4_PF_WIDTH_BUCKETS={buckets}: no width <= the chunk size {chunk}")
    return fit[-1]


def plan_chunks(
    n_tokens: int,
    chunk: int = 4096,
    slot_rows: int | None = None,
    start: int = 0,
    splits: Sequence[int] = (),
    allow_pad_mid: bool = False,
) -> list[Chunk]:
    """Chunks of ``chunk`` tokens, the last one shorter and padded up to ``ALIGN`` (or, with ``QWEN4_PF_WIDTH_BUCKETS``, up to the smallest bucket width that holds it; full chunks are the widest bucket <= ``chunk``).
    ``slot_rows`` (pool rows of the user's slot): the padded end of every chunk must stay inside it (a padded chunk past the slot killed an engine in the DSV4 rel8 work: pitfall 1).

    P3 (prefix cache): ``start`` = the resume position (a multiple of ``ALIGN``, < ``n_tokens``): tokens [0, start) come from cached pages + a record, so the plan covers [start, n_tokens) only.  Chunk ends always fall on the
    COLD grid (multiples of ``grid_chunk``), so for a ``start`` on the grid the list is the cold plan's tail, chunk for chunk (hit == cold is bit-equal only then); an off-grid ``start`` runs one short first chunk up to
    the next grid point.  ``splits`` = extra chunk ends (multiples of ``ALIGN``, the tip record at the last full page: T1b); entries >= ``n_tokens`` are ignored.  A non-last chunk that would need padding (a short first chunk
    or a split piece off the bucket widths) is refused unless ``allow_pad_mid``: the PLE halo carry of a padded non-last chunk is only right with the window seam of ``sp4.chunk_body`` (T1b), and no cold plan has one.
    Chunk ``index`` counts inside the returned list.
    """
    if n_tokens < 1:
        raise ValueError("an empty prompt has no first token")
    if chunk % ALIGN or not MIN_CHUNK <= chunk <= MAX_CHUNK:
        raise ValueError(f"chunk must be a multiple of {ALIGN} in [{MIN_CHUNK}, {MAX_CHUNK}], got {chunk}")
    buckets = width_buckets()
    chunk = grid_chunk(chunk)  # a full chunk must itself be a built width (only the last chunk is padded)
    if start % ALIGN or not 0 <= start < n_tokens:
        raise ValueError(f"resume position {start}: need a multiple of {ALIGN} in [0, {n_tokens})")
    cuts = sorted({int(s) for s in splits if int(s) < n_tokens})
    if any(s % ALIGN or s <= start for s in cuts):
        raise ValueError(f"splits {cuts}: multiples of {ALIGN} above the resume position {start} required")
    out, pos = [], start
    while pos < n_tokens:
        end = min((pos // chunk + 1) * chunk, n_tokens, *[s for s in cuts if s > pos][:1])
        n = end - pos
        if buckets:
            if end != n_tokens and n not in buckets and not allow_pad_mid:
                # D-633: a piece that ends mid-prompt (an off-grid resume's first chunk, a split at the tip record) runs as the largest built width that fits, the rest in the next iterations: every
                # piece is an exact width, so no chunk is padded in the middle of the prompt (the widths are powers of two over ALIGN: any multiple of ALIGN decomposes exactly)
                end = pos + max(w for w in buckets if w <= n)
                n = end - pos
        pad = -(-n // ALIGN) * ALIGN
        if buckets:
            pad = next(w for w in buckets if w >= pad)  # exists: pad <= chunk <= buckets[-1]
        if end != n_tokens and pad != n and not allow_pad_mid:
            raise ValueError(
                f"chunk [{pos}, {end}) would be padded to {pad} rows in the middle of the prompt (resume {start}, splits {cuts}): needs allow_pad_mid (T1b)"
            )
        out.append(Chunk(len(out), pos, n, pad, end == n_tokens))
        pos = end
    if slot_rows is not None and max(c.padded_end for c in out) > slot_rows:
        raise PromptTooLong(
            f"padded end {max(c.padded_end for c in out)} of a chunk exceeds the slot ({slot_rows} rows)"
        )
    return out


# ---------------------------------------------------------------------------------------------------------------- slots
@dataclass(frozen=True)
class Binding:
    request_id: str
    user: int  # decode lane 0..users-1 (row of every decode state tile)
    dp_pair: int  # QSA data-parallel pair holding this user's KV
    qslot: int  # slot inside the pair's pool [1, qusers, ctx, ...]


class SlotTable:
    """``users`` decode lanes; one prefill at a time (serial users first), any number of decoding lanes."""

    def __init__(self, users: int = 32, context: int = 8192, dp: int = 2):
        if users % dp:
            raise ValueError(f"users {users} do not split over dp {dp}")
        if context % ALIGN:
            raise ValueError(
                f"context {context} must be a multiple of {ALIGN} (a padded last chunk stays inside the slot)"
            )
        self.users, self.context, self.dp, self.qusers = users, context, dp, users // dp
        self.slot_rows = context + DECODE_WINDOW  # rows allocated per QSA user (ttnn/state.py: ctx)
        self._owner: dict[int, str] = {}

    def fit(self, n_prompt: int, max_new: int) -> None:
        if n_prompt < 1:
            raise ValueError("empty prompt")
        if max_new < 0 or n_prompt + max_new > self.context:
            raise PromptTooLong(f"prompt {n_prompt} + {max_new} new tokens > context {self.context}")

    def bind(self, request_id: str, user: int | None = None) -> Binding:
        free = [u for u in range(self.users) if u not in self._owner]
        if user is None:
            if not free:
                raise SlotBusy("all decode lanes are bound")
            user = free[0]
        elif user in self._owner:
            raise SlotBusy(f"lane {user} is bound to {self._owner[user]}")
        elif not 0 <= user < self.users:
            raise ValueError(f"lane {user} outside 0..{self.users - 1}")
        self._owner[user] = request_id
        return Binding(request_id, user, user // self.qusers, user % self.qusers)

    def release(self, binding: Binding) -> None:
        if self._owner.get(binding.user) != binding.request_id:
            raise ValueError(f"lane {binding.user} is not bound to {binding.request_id}")
        del self._owner[binding.user]

    @property
    def bound(self) -> dict[int, str]:
        return dict(self._owner)


# ---------------------------------------------------------------------------------------------------------------- hooks
def _identity(x, *_, **__):
    return x


@dataclass
class Hooks:
    """The ring collectives of the SP4 schedule; identity on ONE chip (the component view: the chip already holds all T tokens)."""

    all_gather_tokens: Callable = _identity  # [T/4 per chip, 2048] -> [T, 2048] on every chip (token dim), before the head-parallel mixer / the MoE
    reduce_scatter_out: Callable = _identity  # [T, 2048] per-chip partial -> [T/4, 2048] summed token shard, after the mixer out-proj / the EP4 experts
    halo_exchange: Callable = _identity  # PLE layer: previous token shard's last 9 conv rows -> this chip (147 KB)
    broadcast_row: Callable = _identity  # last prompt token's R row [4,2048] from its owner chip to every chip (decode head is vocab parallel)
    sync: Callable = lambda: None  # optional fence between chunks (host pipeline)


# step = (name, kind, tokens_in_per_chip, tokens_out_per_chip); "T" = whole chunk, "T/4" = the chip's token shard
SP4_LAYER_SCHEDULE = (
    ("hc_read_attn", "hc", "T/4", "T/4"),
    ("all_gather_x", "ag", "T/4", "T"),
    ("mixer_core", "mixer", "T", "T"),  # GDN C1 / QSA C2: this chip's head slice of all T tokens -> partial [T, 2048]
    ("reduce_scatter_mixer", "rs", "T", "T/4"),
    ("hc_write_attn", "hc", "T/4", "T/4"),
    ("hc_read_mlp", "hc", "T/4", "T/4"),
    ("shared_expert", "moe", "T/4", "T/4"),  # replicated weights, own token shard
    ("all_gather_x", "ag", "T/4", "T"),
    (
        "router_routed_local_experts",
        "moe",
        "T",
        "T",
    ),  # 64 local experts of the EP4 layout, all T tokens -> partial [T, 2048]
    ("reduce_scatter_moe", "rs", "T", "T/4"),
    ("hc_write_mlp", "hc", "T/4", "T/4"),
)
PLE_STEP = ("ple_halo_exchange", "halo", "T/4", "T/4")  # once, before decoder layer cfg.ple_layers[0]


def check_schedule(schedule=SP4_LAYER_SCHEDULE) -> None:
    """Token-shard consistency: every step consumes what the previous one produced; AG widens T/4 -> T, RS narrows T -> T/4."""
    cur = "T/4"
    for name, kind, tin, tout in schedule:
        if tin != cur:
            raise ValueError(f"{name}: expects {tin} tokens but the previous step produced {cur}")
        if (kind == "ag") != (tin == "T/4" and tout == "T") or (kind == "rs") != (tin == "T" and tout == "T/4"):
            raise ValueError(f"{name}: kind {kind} does not match {tin} -> {tout}")
        cur = tout
    if cur != "T/4":
        raise ValueError("a layer must end on the token shard")


# ---------------------------------------------------------------------------------------------------------------- hand-off checklist
@dataclass(frozen=True)
class Item:
    name: str
    owner: str  # component that writes it
    per_layer: str  # '' | 'gdn' | 'qsa'
    where: str  # the decode state it lands in
    phase: str  # the position-dependent part the decode step reads


HANDOFF_ITEMS = (
    Item(
        "gdn_state",
        "C1",
        "gdn",
        "GdnShard.state: fp32 [8, users, 128, 128] head-major, lane = user",
        "none (recurrent state after token n-1)",
    ),
    Item("gdn_conv_ring", "C1", "gdn", "GdnShard.ring[4]: last 3 RAW qkv rows in slots t % 4", "decode phase n % 4"),
    Item(
        "qsa_kv_rows",
        "C2",
        "qsa",
        "KV pool [1, qusers, ctx, 2*head_dim] rows [0, n) of the user's slot (rope'd K, V)",
        "pool row = position",
    ),
    Item(
        "qsa_index_keys",
        "C2",
        "qsa",
        "compressed index keys [qusers, 1, ctx/4 + 32, 128]: every complete block of 4 tokens",
        "n // 4 complete blocks",
    ),
    Item(
        "qsa_index_ring",
        "C2",
        "qsa",
        "raw-key ring [1, qusers, 32, 128] (K2: [1, 16 * qusers, 32, 128], group g of user u at g * qusers + u): the tokens of the incomplete block; under K2 ONLY group (n - 1) & 15 is seeded (the ring after position n - 1), so the decode anchor must be exactly position n",
        "n % 4 pending rows",
    ),
    Item(
        "ple_ring",
        "C3",
        "",
        "PleDevice(ring=True).slots[9] lane u: x_tau in slot tau % 9 for the last 9 normalized rows",
        "decode phase n % 9",
    ),
    Item(
        "ple_host_tail",
        "C3",
        "",
        "PleHostLookup.contexts[lane] = last 2 prompt tokens (reset(lane, prompt_tail))",
        "last 2 raw tokens",
    ),
    Item(
        "r_head_tap",
        "C3",
        "",
        "R_head tile [1,4,32,2048] lane u = residual after layer 39 of the LAST prompt token (MTP tap; final mixer input)",
        "token n-1",
    ),
    Item(
        "first_token",
        "C3",
        "",
        "greedy token of the decode head (candidate gather + resolve) on that R; fed as decode input at position n",
        "position n",
    ),
    Item("position", "driver", "", "decode position counter of the lane = n (all ring phases derive from it)", "n"),
    Item("lane_live", "driver", "", "decode lane marked live (keep mask 1, user table entry)", "-"),
)


def handoff_names(layer_types: Sequence[str]) -> list[str]:
    """Every checklist entry a finished prefill of ``layer_types`` (config.LINEAR = GDN, config.FULL = QSA) must report, per layer where it applies."""
    out = []
    for it in HANDOFF_ITEMS:
        if not it.per_layer:
            out.append(it.name)
            continue
        kind = LINEAR if it.per_layer == "gdn" else FULL
        out += [f"{it.name}[{i}]" for i, k in enumerate(layer_types) if k == kind]
    return out


# ---------------------------------------------------------------------------------------------------------------- backend + driver
@dataclass
class ChunkInputs:
    chunk: Chunk
    tokens: np.ndarray  # int64 [n_pad]: the chunk's token ids, EOS in the pad
    ple_rows: np.ndarray | None  # int16 [n_pad, 2048] bf16 bits (zero in the pad) or None when the PLE host path is off
    vision: Any = None  # ``vision.VisionPrompt`` of an image request (None = text: the code path before images existed): the backend adds its feature rows to the embedding and reads 3-D RoPE rows


class Backend(Protocol):
    def begin(self, binding: Binding) -> None:
        """Zero the lane's decode state (GDN S + ring, QSA slot bookkeeping, PLE ring) and allocate the chunk carries.  A RESUMED prefill (``start`` > 0) calls ``begin(binding, tail=prompt[start - 2 : start])``:
        the same, with the host n-gram history seeded from the prompt instead of EOS."""

    def run_chunk(self, binding: Binding, inputs: ChunkInputs) -> None:
        """40 layers over the chunk, storage-first (writes the lane's state as it goes); the carries stay inside the backend."""

    def finish(self, binding: Binding, n_tokens: int) -> tuple[int, dict]:
        """Head on the last row, hand-off into the decode state.  Returns (first token, {checklist name: detail})."""

    def abort(self, binding: Binding) -> None:
        """Zero the lane's state after a failed / cancelled request."""


class State(enum.Enum):
    NEW = "new"
    PREFILLING = "prefilling"
    DONE = "done"  # first token available, decode state written
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class PrefillResult:
    request_id: str
    first_token: int
    n_tokens: int
    lane: int
    chunks: list[Chunk]
    handoff: dict
    timings: dict = field(default_factory=dict)


class PleRows(Protocol):
    def initial_tail(self) -> np.ndarray:
        ...

    def submit(self, tokens: np.ndarray, tail: np.ndarray) -> Future:
        ...  # Future[(int16 [n, 2048], tail_after)]


class PrefillDriver:
    def __init__(
        self,
        backend: Backend,
        slots: SlotTable,
        *,
        layer_types: Sequence[str],
        chunk: int = 4096,
        hooks: Hooks | None = None,
        ple: PleRows | None = None,
        eos_token_id: int = 0,
        pages=None,
    ):
        """``pages`` (paged KV, ``paged_kv.PagedKV``: ``reserve(lane, n_tokens)`` / ``release(lane)``): a bound lane gets the pages of its whole slot before the first chunk, and gives them back when it is released or fails.
        Every caller (the server adapter, the demo's prefill batch, the perf scripts) goes through here; both calls are idempotent.
        """
        plan_chunks(1, chunk)  # validates the chunk size
        self.pages = pages
        self.backend, self.slots, self.layer_types, self.chunk = backend, slots, tuple(layer_types), chunk
        self.hooks, self.ple, self.eos = hooks or Hooks(), ple, eos_token_id
        self.state: dict[str, State] = {}
        self._cancel: set[str] = set()
        check_schedule()

    def cancel(self, request_id: str) -> None:
        """Honoured between chunks (a chunk is the unit of work); the lane is aborted and freed."""
        self._cancel.add(request_id)

    def _inputs(self, chunk: Chunk, prompt: np.ndarray, rows: np.ndarray | None, vision=None) -> ChunkInputs:
        toks = np.full(chunk.n_pad, self.eos, dtype=np.int64)
        toks[: chunk.n_real] = prompt[chunk.start : chunk.end]
        if rows is not None:
            full = np.zeros((chunk.n_pad, rows.shape[1]), dtype=np.int16)
            full[: chunk.n_real] = rows
            rows = full
        return ChunkInputs(chunk, toks, rows, vision) if vision is not None else ChunkInputs(chunk, toks, rows)

    def begin_job(
        self,
        prompt_ids: Sequence[int],
        request_id: str,
        *,
        max_new_tokens: int = 0,
        user: int | None = None,
        vision=None,
        start: int = 0,
        restore: Callable | None = None,
        on_chunk: Callable | None = None,
        reserve_rows: int | None = None,
        on_reserve: Callable | None = None,
        splits: Sequence[int] = (),
    ) -> "PrefillJob":
        """D-628: the first half of ``prefill_forward`` (slot bind, page reserve, ``backend.begin``, ``restore``, the PLE lookahead) -> a ``PrefillJob`` that runs the plan's chunks ``step`` by ``step`` and ``finish``es.  Every failure here has already released the lane.

        ``vision`` = ``vision.VisionPrompt`` of an image request (its ``n`` must be the prompt length); the PLE rows are looked up on the RAW ids, placeholders included.

        Prefix cache (P3): ``start`` = resume position (a multiple of ``ALIGN``, < n; tokens [0, start) are served by the lane's cached pages and a record): the plan is the cold plan's tail from ``start``, the PLE n-gram
        history (host rows and the backend's) is seeded from ``prompt[start - 2 : start]``, ``restore(binding)`` runs right after ``backend.begin`` (it copies the record into the fresh carries) and
        ``on_chunk(binding, chunk_end)`` after every chunk (the cache snapshots the carries at record positions).  An image request cannot resume.  ``start == 0`` is the call as it was before the cache.
        ``reserve_rows`` (ADM-2, B-1): the rows the lane's pages are grown to (the admission hold's ``tokens``; the caller already reserved them, so this is a no-op there); None = the whole slot.  The padded end of
        a chunk may lie past it: a prefill writes only the real rows (``qsa_prefill`` slices to ``t`` before ``_write_kv``) and a read past the mapped pages is the zero row (``kv_rows``).
        ``on_reserve(binding, fresh)`` (A12, ``QWEN4_A12_DRAFT_ZERO=1``; None = nothing runs): called once every page of the lane is mapped and before ``backend.begin`` / any chunk, with ``fresh`` = ``PagedKV.take_fresh``
        = the logical pages ``[lo, hi)`` taken from the free list for this request (None: no new page, or no paged pool); the adapter's hook zeroes the draft rows of exactly those pages and of the lane's draft page.  A raise
        gives the slot back and propagates (the adapter releases the pages).
        """
        t_begin = time.perf_counter()
        prompt = np.asarray(prompt_ids, dtype=np.int64)
        if vision is not None and vision.n != prompt.size:
            raise ValueError(f"vision prompt covers {vision.n} tokens, the prompt has {prompt.size}")
        if start and vision is not None:
            raise ValueError("an image request cannot resume from the prefix cache")
        self.slots.fit(prompt.size, max_new_tokens)
        plan = plan_chunks(
            prompt.size, self.chunk, self.slots.slot_rows, start=start, splits=splits
        )  # validates ``start``; ``splits`` = the off-grid record positions (the tip record, D-633)
        binding = self.slots.bind(request_id, user)
        if self.pages is not None:
            try:
                self.pages.reserve(
                    binding.user, self.slots.slot_rows if reserve_rows is None else reserve_rows
                )  # before any chunk writes a row (no ``reserve_rows``: the padded end of the last chunk is inside the slot)
            except BaseException:
                self.slots.release(binding)
                raise
        if on_reserve is not None:
            try:
                on_reserve(binding, self.pages.take_fresh(binding.user) if self.pages is not None else None)
            except BaseException:
                self.slots.release(binding)
                raise
        self.state[request_id] = State.PREFILLING
        job = PrefillJob(self, request_id, prompt, plan, binding, vision, on_chunk)
        job.timings["pre_s"] = time.perf_counter() - t_begin  # slot bind + page reserve + on_reserve
        try:
            t0 = time.perf_counter()
            if start:
                self.backend.begin(binding, tail=prompt[start - NGRAM_TAIL : start].copy())
            else:
                self.backend.begin(binding)
            job.timings["backend_begin_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            if restore is not None:
                restore(binding)
            job.timings["restore_s"] = time.perf_counter() - t0
            tail = self.ple.initial_tail() if self.ple else None
            if tail is not None and start:
                tail = prompt[start - tail.size : start].copy()
            job.tail = tail
            job.nxt = self.ple.submit(prompt[plan[0].start : plan[0].end], tail) if self.ple else None
        except BaseException:
            self._fail(binding, State.FAILED)
            raise
        job.timings["begin_s"] = time.perf_counter() - t_begin
        return job

    def prefill_forward(self, prompt_ids: Sequence[int], request_id: str, **kw) -> PrefillResult:
        """The whole prefill in one call: ``begin_job`` + every chunk + ``finish`` (the call as it was before D-628; ``begin_job`` documents the keywords)."""
        job = self.begin_job(prompt_ids, request_id, **kw)
        job.step()
        return job.finish()

    def release(self, request_id: str) -> None:
        """Called when the decode of a finished request ends: frees the lane."""
        for u, rid in self.slots.bound.items():
            if rid == request_id:
                self.slots.release(Binding(rid, u, u // self.slots.qusers, u % self.slots.qusers))
                if self.pages is not None:
                    self.pages.release(u)
                return
        raise ValueError(f"no lane bound to {request_id}")

    def _fail(self, binding: Binding, state: State) -> None:
        try:
            self.backend.abort(binding)
        finally:
            self.slots.release(binding)
            if self.pages is not None:
                self.pages.release(binding.user)
            self.state[binding.request_id] = state
            self._cancel.discard(binding.request_id)


class PrefillJob:
    """D-628: ONE request's prefill between ``backend.begin`` and ``backend.finish``, resumable: ``step(until)`` runs the plan's chunks whose end is <= ``until`` (``None`` = all of them),
    ``finish()`` = head + hand-off.  A server that interleaves decode steps between the chunks of a long prompt keeps the job between calls (the carries stay in the backend: pool them before the
    first decode capture, ``persist_guard.POOLED``).  A scheduler budget must cut on a plan boundary (the plugin's ``prefill_chunk_alignment`` = the chunk grid); a cut inside a chunk raises.
    A failure or a cancel in ``step`` / ``finish`` releases the lane exactly like the one-call ``prefill_forward``."""

    def __init__(
        self,
        driver: "PrefillDriver",
        request_id: str,
        prompt: np.ndarray,
        plan: list,
        binding: Binding,
        vision,
        on_chunk,
    ):
        self.d, self.request_id, self.prompt, self.plan, self.binding = driver, request_id, prompt, plan, binding
        self.vision, self.on_chunk = vision, on_chunk
        self.i = 0  # index of the next chunk in ``plan``
        self.tail = None
        self.nxt = None  # the PLE lookahead future of chunk ``i``
        self.timings: dict = {}
        self.t_start = time.perf_counter()
        self.closed = False

    @property
    def pos(self) -> int:
        """Prompt position the next chunk starts at (== the end of the plan when every chunk ran)."""
        return self.plan[self.i].start if self.i < len(self.plan) else self.plan[-1].end

    @property
    def done(self) -> bool:
        return self.i >= len(self.plan)

    def boundaries(self) -> list[int]:
        """The positions ``step(until)`` can stop at."""
        return [c.end for c in self.plan[self.i :]]

    def step(self, until: int | None = None) -> int:
        """Run the chunks ending at or before ``until``; -> the tokens advanced.  ``until`` must be a plan boundary (or the end)."""
        if self.closed:
            raise ValueError(f"prefill job {self.request_id} is closed")
        if until is not None and until < self.pos:
            return 0  # a prefix hit resumed this job past the scheduler's cut (the scheduler counted a smaller hit than the model's): that part is already served
        if until is not None and until != self.pos and until not in self.boundaries():
            raise ValueError(
                f"prefill job {self.request_id}: cut at {until} is not a chunk boundary (next boundaries {self.boundaries()[:4]}); align the scheduler's chunk ends to the chunk grid"
            )
        d, plan, pos0 = self.d, self.plan, self.pos
        try:
            while self.i < len(plan) and (until is None or plan[self.i].end <= until):
                c = plan[self.i]
                if self.request_id in d._cancel:
                    raise Cancelled(self.request_id)
                rows = None
                tp = time.perf_counter()
                if d.ple:
                    rows, self.tail = self.nxt.result()
                    if (
                        not c.last
                    ):  # overlap: the next chunk's host lookup runs while this chunk is on the device (and while the decode steps between two calls run)
                        n = plan[c.index + 1]
                        self.nxt = d.ple.submit(self.prompt[n.start : n.end], self.tail)
                t0 = time.perf_counter()
                d.backend.run_chunk(self.binding, d._inputs(c, self.prompt, rows, self.vision))
                t1 = time.perf_counter()
                d.hooks.sync()
                t2 = time.perf_counter()
                self.timings[f"chunk{c.index}_s"] = t2 - t0
                if self.on_chunk is not None:
                    self.on_chunk(self.binding, c.end)
                if (
                    os.environ.get("QWEN4_PREFILL_TRACE", "0") == "1"
                ):  # per-chunk phase line: run_chunk (dispatch + hook reads/flush) | final sync | on_chunk (record snapshot)
                    print(
                        f"  prefill trace chunk={c.index} [{c.start},{c.end}) run_chunk={t1 - t0:.3f} final_sync={t2 - t1:.3f} chunk_total={t2 - t0:.3f} on_chunk={time.perf_counter() - t2:.3f} ple_wait={t0 - tp:.3f}",
                        flush=True,
                    )
                self.i += 1
        except Cancelled:
            self._close(State.CANCELLED)
            raise
        except BaseException:
            self._close(State.FAILED)
            raise
        return self.pos - pos0

    def finish(self) -> "PrefillResult":
        d = self.d
        if self.closed or not self.done:
            raise ValueError(f"prefill job {self.request_id}: finish at chunk {self.i} of {len(self.plan)}")
        try:
            t0 = time.perf_counter()
            token, report = d.backend.finish(self.binding, self.prompt.size)
            self.timings["finish_s"] = time.perf_counter() - t0  # head + hand-off
            self.timings.update(getattr(d.backend, "finish_t", None) or {})
            missing = sorted(set(handoff_names(d.layer_types)) - set(report) - {"position", "lane_live"})
            if missing:
                raise HandoffIncomplete(
                    f"hand-off checklist not reported: {missing[:6]}{' ...' if len(missing) > 6 else ''}"
                )
            report["position"], report["lane_live"] = int(self.prompt.size), True  # driver-owned items
        except BaseException:
            self._close(State.FAILED)
            raise
        self.closed = True
        d.state[self.request_id] = State.DONE
        d._cancel.discard(self.request_id)
        self.timings["total_s"] = time.perf_counter() - self.t_start
        return PrefillResult(
            self.request_id, int(token), int(self.prompt.size), self.binding.user, self.plan, report, self.timings
        )

    def abort(self) -> None:
        """The caller gives the job up (engine reset, scheduler abort): lane released, state zeroed."""
        if not self.closed:
            self._close(State.CANCELLED)

    def _close(self, state: State) -> None:
        self.closed = True
        self.d._fail(self.binding, state)
