# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The lanes server's device side (``--lanes B``): the MTP lane chain beside the single-lane traced chain, and the
device protocol :class:`~models.demos.blackhole.qwen38_flash_next.tools.qwen38_lane_scheduler.Qwen38LaneScheduler`
drives from its one device thread.

The single-lane chain stays resident as the prefill engine and the startup pin's referee; each request runs in a lane
whose state is imported from the single-lane state after its prompt's prefill.  Every buffer a trace bakes an address
around is allocated in the traced chain's warm hook, before any capture, where the lane programs also compile; after
the captures the program-cache miss guard stays closed, so an admission runs only replays and warmed eager programs.
Between an admission's segments the scheduler may run the decoding lanes' passes: the lane and chunk traces share one
command queue in order, the lane states and the chain's state are disjoint, and every eager move follows a device
synchronize or a blocking readback.  Greedy only; the verify-rows fold serves the lanes through its lanes form, so the
referee chain and the lanes stay bitwise alike.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from loguru import logger
from ttnn.tools.trace_allocation_tracker import TraceAllocationTracker, acknowledge_corruptible

import ttnn
from models.demos.blackhole.qwen38_flash_next.tools import resident_decode
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import CHUNK_PREFILL_MIN_ROWS
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_lane_scheduler import (
    Qwen38LaneAdmitted,
    Qwen38LaneTicket,
    lane_geometry,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_lanes, mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import LONG_CHUNK_ROWS
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import transient_l1
from models.demos.blackhole.qwen38_flash_next.ttnn.layer import PLE_CHECKPOINT_LAYER

# The eager passes before the captures: the bootstrap (host-written rows) and one split step (commit, PLE rows,
# verify, draft); every program of the three bodies compiles here.
EAGER_PASSES = 2
WARM_TOKEN_ID = 1  # any exact vocabulary id for the warm passes' rows
# The admission prefill's event cadence in prompt rows: one event (and one ``between`` call, the scheduler's yield
# point) per 128-row chunk, or per four 32-row chunks, so the decoding lanes' passes can run between chunk groups.
ADMISSION_EVENT_ROWS = LONG_CHUNK_ROWS
# The admission's segments as ``between`` names them: an image prompt's images through the tower, the chunk groups
# of the prefill, the forced last step and the row read; the import into the lane ends the admission.
ADMISSION_SEGMENTS = ("tower", "chunks", "prefilled")


# The narrow widths in the order the free-DRAM fallback drops them, and the floor below which it does.
DROP_ORDER = (4, 2)
FREE_DRAM_FLOOR_BYTES_PER_BANK = mtp_lanes.FREE_DRAM_FLOOR_BYTES_PER_BANK
mtp_lane_buckets_from_env = mtp_lanes.mtp_lane_buckets_from_env
mtp_context_buckets_from_env = mtp_lanes.mtp_context_buckets_from_env


class Qwen38LanesSessionError(RuntimeError):
    pass


def _dram_view(mesh) -> dict[str, int]:
    view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    return {
        "num_banks": int(view.num_banks),
        "free_bytes_per_bank": int(view.total_bytes_free_per_bank),
        "largest_contiguous_bytes_free_per_bank": int(view.largest_contiguous_bytes_free_per_bank),
        "allocated_bytes_per_bank": int(view.total_bytes_allocated_per_bank),
    }


@dataclass(frozen=True)
class _Conversation:
    """The last prompt of a lane: the lane's caches hold its rows, the lane's carry the state between the two prefill passes
    that meet at ``position``, after the tokens of ``ple_context``."""

    prompt: tuple[int, ...]
    position: int
    ple_context: tuple[int, int] | None
    served: int  # the admission's number

    def goes_on_in(self, ids: Sequence[int]) -> bool:
        """Whether ``ids`` is a later turn: longer, and token for token the whole prompt before it.  The prompt's last token
        may differ: a template closes the thinking block there that the prompt left open, and nothing kept has read it."""

        said = self.prompt[:-1]
        return len(ids) > len(self.prompt) and tuple(ids[: len(said)]) == said


@dataclass
class Qwen38LanesSession:
    """The lane chain beside the traced chain; see the module docstring."""

    lanes: int
    drafts: int
    marker: Callable[[str], Any]
    admission: dict[str, Any] = field(default_factory=dict)  # lanes_capacity_admission's record (the server fills it)
    clock_ns: Callable[[], int] = time.perf_counter_ns
    # The resident tower's request path (the server's ``vision_prompt_for``: prompt ids, rotary positions, decoded
    # images -> the splice's prompt object and the request's record), set once the tower is resident; None on a
    # text-only process, where an image ticket never reaches the driver (the handler refuses it).
    tower: Callable[..., tuple[Any, dict[str, Any]]] | None = None
    rows: int = field(init=False)
    chain: Any = None
    session: Any = None
    model: Any = None
    mesh: Any = None
    verify: Any = None
    draft: Any = None
    traces: Any = None
    output: Any = None
    lane_chain: Any = None
    eager_next_tokens: Any = None
    # The lane widths (``QWEN38_MTP_LANE_BUCKETS``; ``(lanes,)`` = today's single set, no views) and the narrow widths'
    # trace sets / views by width; ``verify`` / ``draft`` / ``traces`` / ``output`` above stay the full width's.
    environ: Mapping[str, str] | None = None
    buckets: tuple[int, ...] = ()
    width_sets: dict[int, Any] = field(default_factory=dict)
    dropped_widths: list[int] = field(default_factory=list)
    # The context-width sets (``QWEN38_MTP_CONTEXT_BUCKETS``; paged only): the narrower contexts and the sets by
    # (width, context), each the width's states with the QSA constants rebuilt at that context.
    contexts: tuple[int, ...] = ()
    context_sets: dict[tuple[int, int], Any] = field(default_factory=dict)
    dropped_contexts: list[tuple[int, int]] = field(default_factory=list)
    dram: dict[str, dict[str, int]] = field(default_factory=dict)
    capture_ms: dict[str, float] = field(default_factory=dict)
    warmup_ms: dict[str, float] = field(default_factory=dict)
    program_cache_entries: dict[str, int] = field(default_factory=dict)
    closed: bool = False
    # What each lane holds of its last request's prompt (None: nothing a later request may go on from) and the buffers of it.
    conversations: list["_Conversation | None"] = field(default_factory=list)
    carries: list[Any] = field(default_factory=list)
    # The conversation whose prompt the chain prefilled last: its caches still hold those rows (a reset keeps them).
    prefilled: "_Conversation | None" = None
    admitted: int = 0
    # Paged mode (the chain runs shared pools): the host mirror of the lane page table (lane -> block ids, a lane
    # without an entry is parked: its rows are zeros) and what the device table holds (None: unknown, write next sync).
    paged: bool = False
    lane_pages: dict[int, list[int]] = field(default_factory=dict)
    synced_pages: tuple[tuple[int, tuple[int, ...]], ...] | None = None

    def __post_init__(self) -> None:
        self.lanes, self.rows = lane_geometry(self.lanes, self.drafts)

    # -- the warm hook: allocation and compile before any capture ------------------------------

    def prepare(self, chain) -> None:
        """The traced chain's warm hook (after its warm pass, before its captures, misses allowed): the conversation
        carries, the lane verify and draft states, a warm import into every lane, the eager lane passes.  Nothing of the
        chain's own state is changed."""

        if chain.mtp is None:
            raise Qwen38LanesSessionError("the lanes need an MTP chain (--mtp)")
        if chain.mtp.drafts != self.drafts:
            raise Qwen38LanesSessionError(f"the lanes draft {self.drafts}, the chain {chain.mtp.drafts}")
        if chain.misses_forbidden:
            raise Qwen38LanesSessionError("the lanes prepare before the chain's captures (misses allowed)")
        self.chain = chain
        self.mesh = mesh = chain.mesh
        self.model = model = chain.built_target.model
        contract = model.mesh_contract
        context = model.allocated_context
        self.marker("before-lanes-prepare")
        ttnn.synchronize_device(mesh)
        self.dram["before_prepare"] = _dram_view(mesh)
        started = self.clock_ns()
        self.paged = paged = chain.paging is not None
        self.lane_pages = {}
        self.synced_pages = None
        # A lane's conversation between its turns: on private caches only (a pool's blocks are the caller's), and only where
        # the traced reset seeds the chunk states a turn goes on from.
        self.conversations = [None] * self.lanes
        self.carries = []
        if not paged and chain.chunk_state is not None:
            self.carries = [
                mtp_lanes.Qwen38TTNNLaneCarry.allocate(chain.state, chain.chunk_state) for _ in range(self.lanes)
            ]
        ttnn.synchronize_device(mesh)
        self.dram["after_carries"] = _dram_view(mesh)
        self.verify = mtp_lanes.allocate_lane_verify_state(
            model,
            lanes=self.lanes,
            drafts=self.drafts,
            mtp_components=chain.mtp.components,
            positions=[0] * self.lanes,
            **({"pools": chain.pools, "mtp_pools": chain.mtp_paged_pools, "paging": chain.paging} if paged else {}),
        )
        self.draft = mtp_lanes.allocate_lane_draft_state(model, self.verify)
        # the L1 the lanes' pass shares with the prefill: here while the lane programs compile and from their captures on
        l1_free = lambda: int(ttnn.get_memory_view(mesh, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank)
        l1_before = l1_free()
        self._transient_l1("allocate")
        self.buckets = mtp_lane_buckets_from_env(self.lanes, self.drafts, self.environ)
        self.width_sets = {}
        for width in self.buckets[:-1]:  # the narrow widths: views of the full state, per-width constants and MoE
            view = mtp_lanes.allocate_lane_width_view(model, self.verify, width, parent_draft=self.draft)
            self.width_sets[width] = mtp_lanes.Qwen38TTNNMTPLaneWidthSet(
                width, view.verify, view.draft, None, view=view  # traces after the captures
            )
            ttnn.synchronize_device(mesh)
            self.dram[f"after_view_w{width}"] = _dram_view(mesh)
        self.contexts = mtp_context_buckets_from_env(model.allocated_context, paged, self.environ)
        self.context_sets = {}
        for (
            width
        ) in self.buckets:  # a context-width set per width and context: the width's states, narrower QSA constants
            base = self if width == self.lanes else self.width_sets[width]
            for narrow in self.contexts:
                view = mtp_lanes.allocate_lane_context_view(model, base.verify, base.draft, narrow)
                self.context_sets[(width, narrow)] = mtp_lanes.Qwen38TTNNMTPLaneWidthSet(
                    width, view.verify, view.draft, None, context=narrow, context_view=view  # traces after the captures
                )
                ttnn.synchronize_device(mesh)
                self.dram[f"after_ctx_w{width}_c{narrow}"] = _dram_view(mesh)
        ttnn.synchronize_device(mesh)
        self.dram["after_states"] = _dram_view(mesh)
        self.warmup_ms["allocate"] = (self.clock_ns() - started) / 1e6
        # -- the warm imports: the generic state as the warm pass left it, into every lane.  They compile the one program
        # that every later move runs (the lanes' conversations too).
        started = self.clock_ns()
        base = int(chain.state.position.read())
        if paged:  # real, distinct blocks per lane: the eager passes write their rows
            self._write_warm_page_table(base)
        for lane in range(self.lanes):
            mtp_lanes.import_lane_state(
                model, self.verify, lane, **self.chain_states(), position=base, ple_context=None
            )
        ttnn.synchronize_device(mesh)
        self.warmup_ms["imports"] = (self.clock_ns() - started) / 1e6
        # -- the eager passes: the bootstrap on host-written rows, then one split step.  Narrow widths first (their device
        # bodies on the views, every host write and mirror on the parent), the full width LAST: the chain's next tokens
        # and pending commit belong to the full set when the captures end.
        started = self.clock_ns()
        for width in self.buckets[:-1]:
            self._eager_passes_at(self.width_sets[width])
        for context_set in self.context_sets.values():  # the context sets' bodies, still before the full width's
            self._eager_passes_at(context_set)
        mtp_lanes.write_lane_accepted(model, self.verify, [-1] * self.lanes)
        mtp_lanes.write_lane_active(model, self.verify, [1] * self.lanes, commit=[1] * self.lanes)
        tokens = [[WARM_TOKEN_ID] + [mtp_lanes.BOOTSTRAP_DRAFT_TOKEN] * self.drafts for _ in range(self.lanes)]
        next_tokens = None
        for index in range(EAGER_PASSES):
            if index == 0:
                mtp_lanes.write_lane_verify_inputs(model, self.verify, tokens)
            else:
                mtp_lanes.forward_commit_lanes(model, self.verify)
                mtp_lanes.write_lane_ple_rows(model, self.verify, tokens)
            eager_output = mtp_lanes.forward_verify_lanes(model, self.verify, catch_up=False, land_accept=True)
            mtp_lanes.forward_draft_lanes(model, self.verify, self.draft, eager_output)
            ttnn.synchronize_device(mesh)
            readback, next_tokens = mtp_lanes.read_lane_pass_row(self.verify, self.draft)
            eager_output.release_tensors()
            mtp_lanes.commit_lane_verify_host(model, self.verify, [a + 1 for a in readback.accepted])
            tokens = [list(block) for block in next_tokens]
        device_positions = self.verify.positions.read()
        if device_positions != self.verify.positions.positions:
            raise Qwen38LanesSessionError(
                f"device lane positions {device_positions} vs the host mirror {self.verify.positions.positions} after the eager passes"
            )
        self.eager_next_tokens = next_tokens
        ttnn.synchronize_device(mesh)
        self.warmup_ms["eager_passes"] = (self.clock_ns() - started) / 1e6
        # The host-written and device-read buffers of the lane pass loop, acknowledged to the allocation tracker as the
        # chain acknowledges its own before the miss guard closes.
        verify = self.verify
        extra = []
        for width_set in self.width_sets.values():  # the per-width aliases and own tensors the host writes or reads
            extra += [
                width_set.verify.ple_rows.embedding_rows,
                width_set.verify.accepted_lanes,
                width_set.verify.active_lanes,
                width_set.verify.commit_lanes,
                width_set.verify.alignment.residual,
                width_set.draft.pass_row,
            ]
        for tensor in (
            verify.token_row,
            verify.draft_lanes,
            verify.ple_rows.embedding_rows,
            verify.accepted_lanes,
            verify.accepted_row,
            verify.active_lanes,
            verify.active_row,
            verify.inactive_row,
            verify.commit_lanes,
            verify.positions.row,
            self.draft.pass_row,
            *extra,
        ):
            acknowledge_corruptible(tensor)
        if paged:  # every lane parked until an admission sets its pages
            self.lane_pages = {}
            self.synced_pages = None
            self.sync_page_tables()
        ttnn.synchronize_device(mesh)
        l1_lanes = l1_free()
        self._transient_l1("release")
        logger.info(
            f"mtp lanes: free L1 per core {l1_before} B before, {l1_lanes} B in the pass, {l1_free()} B for the prefill"
        )
        self.program_cache_entries["after_prepare"] = resident_decode.program_cache_count(mesh)
        self.dram["after_prepare"] = _dram_view(mesh)
        self.marker("after-lanes-prepare")

    def _transient_l1(self, action: str) -> None:
        """``allocate`` / ``release`` the buffers whose L1 the lanes' pass shares with the prefill
        (``fused/transient_l1.py``), if it has any."""

        shared = transient_l1.live(self.mesh)
        if shared is not None:
            getattr(shared, action)()

    def _write_warm_page_table(self, base: int) -> None:
        """Every lane's row = its own blocks 1..n (block 0 is the null block), n covering the warm imports and the eager
        passes past ``base``.  Lane 0 sits in every set and each set runs ``EAGER_PASSES`` eager passes that advance it
        by up to ``rows`` (``drafts + 1``) tokens each: one set per (width, context) pair of the session (the full width
        and the narrow widths, each at the model's context and at every narrower context), so the span past the imports
        is ``sets * EAGER_PASSES * rows``."""

        paging = self.chain.paging
        sets = len(self.buckets) * (1 + len(self.contexts))
        span = base + sets * EAGER_PASSES * self.verify.rows + 1
        blocks = max(1, -(-span // paging.page_size))
        if blocks > paging.max_blocks or 1 + self.lanes * blocks > paging.num_pages:
            raise Qwen38LanesSessionError(
                f"the warm page table needs {self.lanes} x {blocks} blocks, the pool has {paging.num_pages - 1}"
            )
        rows = [list(range(1 + lane * blocks, 1 + (lane + 1) * blocks)) for lane in range(self.lanes)]
        mtp_lanes.write_lane_page_table(self.model, self.verify, rows, range(self.lanes), draft=self.draft)
        self.synced_pages = None

    # -- the lane page table (paged mode) ----------------------------------------------------------

    def set_lane_pages(self, lane: int, block_ids: Sequence[int]) -> None:
        """Host mirror only: lane ``lane`` holds ``block_ids`` (in order).  :meth:`sync_page_tables` uploads."""

        if not 0 <= int(lane) < self.lanes:
            raise ValueError(f"lane must be in [0, {self.lanes}), got {lane!r}")
        ids = [int(block) for block in block_ids]
        if not ids:
            raise ValueError("a lane's pages must not be empty (clear_lane_pages parks it)")
        self.lane_pages[int(lane)] = ids

    def clear_lane_pages(self, lane: int) -> None:
        """Host mirror only: lane ``lane`` is parked (its rows go to zeros at the next sync)."""

        self.lane_pages.pop(int(lane), None)

    def sync_page_tables(self, keep: list | None = None) -> bool:
        """Upload the lane, verify and draft page tables when the mirror changed since the last upload; True if
        written.  Between passes only, never during a replay (``keep`` collects the host tensors of the upload)."""

        state = tuple(sorted((lane, tuple(ids)) for lane, ids in self.lane_pages.items()))
        if state == self.synced_pages:
            return False
        rows = [self.lane_pages.get(lane, []) for lane in range(self.lanes)]
        mtp_lanes.write_lane_page_table(self.model, self.verify, rows, sorted(self.lane_pages), keep, draft=self.draft)
        self.synced_pages = state
        return True

    def _eager_passes_at(self, width_set) -> None:
        """The two eager passes (bootstrap, one split step) of a narrow width: the device bodies on its view and draft view,
        the host writes and the mirror on the parent with the lanes past the width inactive (their counts and commits 0).
        """

        model, parent, width = self.model, self.verify, width_set.width
        view, draft = width_set.verify, width_set.draft
        pad = [0] * (self.lanes - width)
        mtp_lanes.write_lane_accepted(model, parent, [-1] * self.lanes)
        mtp_lanes.write_lane_active(model, parent, [1] * width + pad, commit=[1] * width + pad)
        tokens = [[WARM_TOKEN_ID] + [mtp_lanes.BOOTSTRAP_DRAFT_TOKEN] * self.drafts for _ in range(self.lanes)]
        for index in range(EAGER_PASSES):
            if index == 0:
                mtp_lanes.write_lane_verify_inputs(model, parent, tokens)
            else:
                mtp_lanes.forward_commit_lanes(model, view)
                mtp_lanes.write_lane_ple_rows(model, parent, tokens)
            output = mtp_lanes.forward_verify_lanes(model, view, catch_up=False, land_accept=True)
            mtp_lanes.forward_draft_lanes(model, view, draft, output)
            ttnn.synchronize_device(self.mesh)
            readback, next_tokens = mtp_lanes.read_lane_pass_row(view, draft)
            output.release_tensors()
            mtp_lanes.commit_lane_verify_host(model, parent, [a + 1 for a in readback.accepted] + pad)
            tokens = [list(block) for block in next_tokens] + [list(block) for block in tokens[width:]]

    # -- the captures after the chain's --------------------------------------------------------

    def capture(self, chain, session) -> None:
        """After the traced chain opened (its traces captured, the miss guard closed): the three lane traces, the
        tracker over every trace, the lane chain with every lane parked."""

        if chain is not self.chain or self.verify is None:
            raise Qwen38LanesSessionError("capture follows prepare on the same chain")
        if not chain.misses_forbidden:
            raise Qwen38LanesSessionError("the lane captures run under the chain's closed miss guard")
        self.session = session
        mesh, model = self.mesh, self.model
        self.marker("before-lanes-captures")
        ttnn.synchronize_device(mesh)
        self._transient_l1("allocate")
        before = _dram_view(mesh)
        self.dram["before_captures"] = before
        guard = lambda label: resident_decode.forbid_trace_body_host_io_and_sync(phase=f"lanes {label}")  # noqa: E731
        started = self.clock_ns()
        (head_id, verify_id), output = mtp_lanes.capture_verify_lanes(
            model, self.verify, catch_up=False, land_accept=True, guard=guard
        )
        self.capture_ms["verify_first"] = (self.clock_ns() - started) / 1e6
        started = self.clock_ns()
        commit_id = mtp_lanes.capture_commit_lanes(model, self.verify, guard=guard)
        self.capture_ms["commit"] = (self.clock_ns() - started) / 1e6
        started = self.clock_ns()
        draft_id = mtp_lanes.capture_draft_lanes(model, self.verify, self.draft, output, guard=guard)
        self.capture_ms["draft"] = (self.clock_ns() - started) / 1e6
        self.traces = mtp_lanes.Qwen38TTNNMTPLaneTraces(
            verify_first=verify_id, commit=commit_id, draft=draft_id, verify_head=head_id
        )
        self.output = output
        acknowledge_corruptible(output.readback)
        ttnn.synchronize_device(mesh)
        self.dram["after_captures_w%d" % self.lanes] = _dram_view(mesh)
        # the narrow widths, descending, each its own verify_first / commit / draft
        for width in reversed(self.buckets[:-1]):
            self._capture_width(self.width_sets[width], guard)
        for key in sorted(self.context_sets, key=lambda key: (-key[0], key[1])):  # the widths descending, as above
            self._capture_context(self.context_sets[key], guard)
        trace_ids = [*chain.trace_ids(), *self.traces.verify_ids, commit_id, draft_id]
        for width_set in self.width_sets.values():
            trace_ids += [*width_set.traces.verify_ids, width_set.traces.commit, width_set.traces.draft]
        for context_set in self.context_sets.values():  # the commit is the base set's, already listed
            trace_ids += [*context_set.traces.verify_ids, context_set.traces.draft]
        for trace_id in trace_ids:
            TraceAllocationTracker.verify_before_replay(mesh, trace_id)
        after = _dram_view(mesh)
        self.dram["after_captures"] = after
        entries = resident_decode.program_cache_count(mesh)
        self.program_cache_entries["after_captures"] = entries
        if entries != chain.program_cache_entries:
            raise Qwen38LanesSessionError(
                f"program cache {entries} entries after the lane captures vs {chain.program_cache_entries} at the chain's"
            )
        self.lane_chain = mtp_lanes.Qwen38TTNNMTPLaneChain(
            model,
            self.verify,
            self.draft,
            self.traces,
            output=self.output,
            replay=chain._replay,
            enqueue=chain._enqueue,
            next_tokens=self.eager_next_tokens,
            width_sets=self.width_sets,
            context_sets=self.context_sets,
        )
        self.lane_chain.set_active([0] * self.lanes)  # every lane parked until an admission
        ttnn.synchronize_device(mesh)
        self.enforce_free_dram()
        self.marker("after-lanes-captures")

    def _capture_width(self, width_set, guard) -> None:
        mesh, model, width = self.mesh, self.model, width_set.width
        view, draft = width_set.verify, width_set.draft
        started = self.clock_ns()
        (head_id, verify_id), output = mtp_lanes.capture_verify_lanes(
            model, view, catch_up=False, land_accept=True, guard=guard
        )
        self.capture_ms[f"w{width}_verify_first"] = (self.clock_ns() - started) / 1e6
        started = self.clock_ns()
        commit_id = mtp_lanes.capture_commit_lanes(model, view, guard=guard)
        self.capture_ms[f"w{width}_commit"] = (self.clock_ns() - started) / 1e6
        started = self.clock_ns()
        draft_id = mtp_lanes.capture_draft_lanes(model, view, draft, output, guard=guard)
        self.capture_ms[f"w{width}_draft"] = (self.clock_ns() - started) / 1e6
        width_set.traces = mtp_lanes.Qwen38TTNNMTPLaneTraces(
            verify_first=verify_id, commit=commit_id, draft=draft_id, verify_head=head_id
        )
        width_set.output = output
        acknowledge_corruptible(output.readback)
        ttnn.synchronize_device(mesh)
        self.dram[f"after_captures_w{width}"] = _dram_view(mesh)

    def _base_set_commit(self, width: int) -> int:
        return self.traces.commit if width == self.lanes else self.width_sets[width].traces.commit

    def _capture_context(self, context_set, guard) -> None:
        """A context-width set's verify_first and draft traces; its commit is the base width set's."""

        mesh, model = self.mesh, self.model
        width, context = context_set.width, context_set.context
        verify, draft = context_set.verify, context_set.draft
        started = self.clock_ns()
        (head_id, verify_id), output = mtp_lanes.capture_verify_lanes(
            model, verify, catch_up=False, land_accept=True, guard=guard
        )
        self.capture_ms[f"w{width}_c{context}_verify_first"] = (self.clock_ns() - started) / 1e6
        started = self.clock_ns()
        draft_id = mtp_lanes.capture_draft_lanes(model, verify, draft, output, guard=guard)
        self.capture_ms[f"w{width}_c{context}_draft"] = (self.clock_ns() - started) / 1e6
        context_set.traces = mtp_lanes.Qwen38TTNNMTPLaneTraces(
            verify_first=verify_id, commit=self._base_set_commit(width), draft=draft_id, verify_head=head_id
        )
        context_set.output = output
        acknowledge_corruptible(output.readback)
        ttnn.synchronize_device(mesh)
        self.dram[f"after_captures_w{width}_c{context}"] = _dram_view(mesh)

    def free_dram_bytes_per_bank(self) -> int:
        return int(_dram_view(self.mesh)["free_bytes_per_bank"])

    def enforce_free_dram(self, floor: int = FREE_DRAM_FLOOR_BYTES_PER_BANK) -> list[int]:
        """After the captures: log the free DRAM per bank; below ``floor`` drop the context sets (the narrow widths'
        first, larger contexts first), then the 4-lane width, then the 2-lane width (their traces and views released,
        a warning logged), re-measuring after each.  The full width always stays.  Returns the widths dropped."""

        free = self.free_dram_bytes_per_bank()
        logger.info(
            f"mtp lanes: free DRAM after the captures {free / 2**20:.1f} MiB/bank, widths {self.buckets}, "
            f"contexts {self.contexts}"
        )
        dropped_sets: list[tuple[int, int]] = []
        for key in sorted(self.context_sets, key=lambda key: (key[0] == self.lanes, -key[1])):
            if free >= floor:
                break
            logger.warning(
                f"mtp lanes: {free / 2**20:.1f} MiB/bank free after the captures is below {floor / 2**20:.0f}: "
                f"dropping the {key[0]}-lane width's {key[1]}-row context set"
            )
            self.drop_context(*key)
            dropped_sets.append(key)
            free = self.free_dram_bytes_per_bank()
        if dropped_sets:
            logger.warning(
                f"mtp lanes: context sets {dropped_sets} dropped, serving contexts {sorted(self.context_sets)}, "
                f"{free / 2**20:.1f} MiB/bank free"
            )
        dropped: list[int] = []
        for width in DROP_ORDER:
            if free >= floor:
                break
            if width not in self.width_sets:
                continue
            logger.warning(
                f"mtp lanes: {free / 2**20:.1f} MiB/bank free after the captures is below {floor / 2**20:.0f}: "
                f"dropping the {width}-lane width"
            )
            self.drop_width(width)
            dropped.append(width)
            free = self.free_dram_bytes_per_bank()
        if dropped:
            logger.warning(
                f"mtp lanes: widths {dropped} dropped, serving widths {self.buckets}, {free / 2**20:.1f} MiB/bank free"
            )
        return dropped

    def drop_context(self, width: int, context: int) -> None:
        """Release a context set's verify_first and draft traces, its output and its view (the chain forgets it first).
        The commit trace is the base width set's and stays."""

        if self.lane_chain is not None:
            context_set = self.lane_chain.drop_context(width, context)
        else:
            context_set = self.context_sets[(width, context)]
        self.context_sets.pop((width, context), None)
        self._release_context_set(context_set)
        self.dropped_contexts.append((width, context))

    def _release_context_set(self, context_set) -> None:
        ttnn.synchronize_device(self.mesh)
        if context_set.traces is not None:
            for trace_id in (*context_set.traces.verify_ids, context_set.traces.draft):
                ttnn.release_trace(self.mesh, trace_id)
            context_set.traces = None
        if context_set.output is not None and context_set.output.active:
            context_set.output.release_tensors()
        context_set.output = None
        if context_set.context_view is not None:
            mtp_lanes.release_lane_context_view(self.model, context_set.context_view)
            context_set.context_view = None

    def drop_width(self, width: int) -> None:
        """Release a narrow width's context sets, traces, output and views (the chain forgets them first)."""

        for key in [key for key in self.context_sets if key[0] == width]:
            self.drop_context(*key)
        if self.lane_chain is not None:
            width_set = self.lane_chain.drop_width(width)
        else:
            width_set = self.width_sets[width]
        self.width_sets.pop(width, None)
        self._release_width_set(width_set)
        self.buckets = tuple(w for w in self.buckets if w != width)
        self.dropped_widths.append(width)

    def _release_width_set(self, width_set) -> None:
        ttnn.synchronize_device(self.mesh)
        if width_set.traces is not None:
            for trace_id in (*width_set.traces.verify_ids, width_set.traces.commit, width_set.traces.draft):
                ttnn.release_trace(self.mesh, trace_id)
            width_set.traces = None
        if width_set.output is not None and width_set.output.active:
            width_set.output.release_tensors()
        width_set.output = None
        if width_set.view is not None:
            mtp_lanes.release_lane_width_view(self.model, width_set.view)
            width_set.view = None

    def warm_widths(self) -> list[int]:
        """Replay every width's verify_first / commit / draft once, so no first replay happens while serving: the passes
        run on the lanes that are active now (the warm requests) with the width forced, full width first then down to the
        smallest the active lanes fit, and once more at that width (each width's commit follows the pass at it).  The
        caller releases the warm requests afterwards.  Then every remaining context set whose width is run and that
        covers the active lanes replays once (the chain would refuse one that does not).  Returns the widths run."""

        chain = self.lane_chain
        if chain is None:
            raise Qwen38LanesSessionError("the lanes are not captured")
        floor = chain.width_for()
        widths = [width for width in reversed(chain.buckets) if width >= floor]
        for width in [*widths, widths[-1]]:
            chain.step(force_width=width)
        run_contexts: list[tuple[int, int]] = []
        for width, context in sorted(chain.context_sets, key=lambda key: (-key[0], key[1])):
            if width < floor:
                continue
            need = chain._need_rows(width, chain.active, chain.held)
            if need is not None and need > context:
                continue  # the active lanes do not fit this context
            chain.step(force_width=width, force_context=context)
            run_contexts.append((width, context))
        logger.info(f"mtp lanes: warm replays at widths {widths}, context sets {run_contexts}")
        return widths

    def growth_bytes_per_bank(self) -> dict[str, int]:
        """The MEASURED DRAM growth of the lanes per bank: the states (carries + lane states, the hook's allocations)
        and the three traces."""

        states = (
            self.dram["after_prepare"]["allocated_bytes_per_bank"]
            - self.dram["before_prepare"]["allocated_bytes_per_bank"]
        )
        traces = (
            self.dram["after_captures"]["allocated_bytes_per_bank"]
            - self.dram["before_captures"]["allocated_bytes_per_bank"]
        )
        return {"states": states, "traces": traces}

    def growth_by_width(self) -> dict[str, int]:
        """The MEASURED DRAM growth per bank of each width's three traces (``traces_w<W>``), from the allocation views
        taken after each width's captures (the full width first, then the narrow ones descending)."""

        if "before_captures" not in self.dram:
            return {}
        out: dict[str, int] = {}
        last = self.dram["before_captures"]["allocated_bytes_per_bank"]
        for width in sorted(self.width_sets_captured(), reverse=True):
            now = self.dram[f"after_captures_w{width}"]["allocated_bytes_per_bank"]
            out[f"traces_w{width}"] = now - last
            last = now
        return out

    def width_sets_captured(self) -> list[int]:
        return [
            int(key.rsplit("w", 1)[1])
            for key in self.dram
            if key.startswith("after_captures_w") and "_c" not in key  # not a context set's ``_w<W>_c<C>``
        ]

    def summary(self) -> dict[str, Any]:
        return {
            "lanes": self.lanes,
            "drafts": self.drafts,
            "rows": self.rows,
            "moe_rows": None if self.verify is None else self.verify.moe_rows,
            "traces": 0 if self.traces is None else 3,
            "buckets": list(self.buckets),
            "dropped_widths": list(self.dropped_widths),
            "contexts": list(self.contexts),
            "context_sets": [f"w{w}_c{c}" for w, c in sorted(self.context_sets)],
            "dropped_contexts": [f"w{w}_c{c}" for w, c in self.dropped_contexts],
            "dram_growth_bytes_per_bank_by_width": self.growth_by_width(),
            "capture_ms": dict(self.capture_ms),
            "warmup_ms": dict(self.warmup_ms),
            "program_cache_entries": dict(self.program_cache_entries),
            "dram": {name: dict(view) for name, view in self.dram.items()},
            "dram_growth_bytes_per_bank": None if "after_captures" not in self.dram else self.growth_bytes_per_bank(),
            "admission": dict(self.admission),
        }

    def chain_states(self) -> dict[str, Any]:
        """The single-stream states a lane's caches and carries are copied from and to."""

        return {"generic": self.chain.state, "alignment": self.chain.mtp.alignment.generic_state.attention}

    # -- the device protocol (the driver thread) ------------------------------------------------

    def lane_for(self, ticket: Qwen38LaneTicket, free: Sequence[int]) -> int:
        """The lane of ``free`` that takes the request: the one that holds its conversation, else, among those the narrowest
        width runs, one that holds none or the one whose conversation was served longest ago."""

        held = {lane: self.conversations[lane] for lane in free if self.conversations[lane] is not None}
        if not ticket.images:
            going_on = [lane for lane, kept in held.items() if kept.goes_on_in(ticket.prompt_ids)]
            if going_on:
                return max(going_on, key=lambda lane: held[lane].position)
        width = min(width for width in self.buckets if width > free[0])
        return min(
            (lane for lane in free if lane < width), key=lambda lane: held[lane].served if lane in held else -1
        )

    def admit(
        self,
        lane: int,
        ticket: Qwen38LaneTicket,
        between: Callable[[str, int, int], float] | None = None,
        block_ids: Sequence[int] | None = None,
    ) -> Qwen38LaneAdmitted:
        """Prefill the request's prompt on the traced chain and import its state into ``lane``, device to device.  A
        prompt that goes on from the lane's last one (:class:`_Conversation`) starts at the last pass boundary of that
        prompt: the chain takes the rows before it back from the lane, and the lane keeps them.  An image
        prompt runs its images through the resident tower first; the lane takes the
        prompt's rotary shift at the import (0 for text).

        ``between`` is the scheduler's yield point, called between the admission's device segments
        (:data:`ADMISSION_SEGMENTS`) with the device idle; it returns the seconds it spent (the decoding lanes'
        passes), which the segment records exclude.  None runs the admission whole.

        Paged mode: ``block_ids`` (the request's blocks, required) go into the chain's page table before the prefill,
        and into the lane's row (host mirror, then uploaded) after the import; the import moves only the state
        families, the KV and compressed rows are already in the pools."""

        session, chain, model = self.session, self.chain, self.model
        if session is None or self.lane_chain is None:
            raise Qwen38LanesSessionError("the lanes are not captured")
        ids = [int(token) for token in ticket.prompt_ids]
        if not ids:
            raise Qwen38LanesSessionError("an admission needs a prompt")
        if self.paged:
            if not block_ids:
                raise Qwen38LanesSessionError("a paged admission needs the request's block ids")
            chain.write_page_table(block_ids)
        spent = 0.0  # seconds ``between`` took inside the prefill segment

        def between_chunks(done: int, total: int) -> None:
            nonlocal spent
            spent += float(between("chunks", done, total))

        vision = vision_record = None
        tower_seconds = 0.0
        if ticket.images:
            # The tower on this (device) thread, before the prefill: the feature rows and the splice's prompt object
            # (validated against the prompt); a text-only process never sees an image ticket.
            if self.tower is None:
                raise Qwen38LanesSessionError("an image prompt reached the lanes without a resident tower")
            tower_started = self.clock_ns()
            ttnn.synchronize_device(self.mesh)
            self._transient_l1("release")  # no pass is in flight: the tower's programs take their L1
            try:
                vision, vision_record = self.tower(ids, ticket.vision_positions, ticket.images)
            finally:
                ttnn.synchronize_device(self.mesh)
                self._transient_l1("allocate")
            tower_seconds = (self.clock_ns() - tower_started) / 1e9
            if between is not None:
                between("tower", len(ids), len(ids))
        started = self.clock_ns()
        kept, self.conversations[lane] = self.conversations[lane], None  # until this request's state is in the lane
        held, self.prefilled = self.prefilled, None
        session.reset()
        start = 0
        if kept is not None and not ticket.images and kept.goes_on_in(ids) and chain.chunk_states_at == 0:
            start = kept.position
            mtp_lanes.load_lane_carry(
                model,
                self.verify,
                lane,
                self.carries[lane],
                **self.chain_states(),
                chunk_state=chain.chunk_state,
                position=start,
                caches=held is not kept,
            )
            chain.chunk_states_at = start
            session.committed, session.ple_context = ids[:start], kept.ple_context
        suffix = ids[start:]
        boundary = None  # where this prompt's last passes met, and the n-gram context there

        def keep_boundary(position: int, context: tuple[int, int] | None) -> None:
            nonlocal boundary
            self.carries[lane].save(chain.state, chain.chunk_state)
            boundary = position, context

        first: tuple[Any, Any] | None = None  # the first token's queued read and its event

        def queue_first_token() -> None:
            nonlocal first
            chain.execute_first_token()
            first = chain.read_token_row_nonblocking(), chain.record_event()

        # A text prompt runs whole in the passes, and its first token comes from the last row of the last one; the last
        # token of an image prompt, and one that would need a pass of its own, takes a decode step.
        whole = (
            vision is None and chain.first_token_trace_id is not None and chain.last_token_joins(len(suffix), start)
        )
        chunked = None
        if vision is not None and (
            session.prefill_mode != "chunked" or session.chunk_prefill_rows(len(suffix) - 1) < CHUNK_PREFILL_MIN_ROWS
        ):
            raise Qwen38LanesSessionError("an image prompt needs the chunked prefill (its pads never take 1-row steps)")
        if start or (
            session.prefill_mode == "chunked" and session.chunk_prefill_rows(len(suffix) - 1) >= CHUNK_PREFILL_MIN_ROWS
        ):
            chunked = session._prefill_chunked(
                suffix if whole else suffix[:-1],
                None if whole else suffix[-1],
                None,
                vision,
                between_chunks=None if between is None else between_chunks,
                event_rows=None if between is None else ADMISSION_EVENT_ROWS,
                at_boundary=keep_boundary if self.carries and vision is None else None,
                after_last_row=queue_first_token if whole else None,
            )
            if chunked.stopped is not None:
                raise Qwen38LanesSessionError(f"the chunked prefill stopped: {chunked.stopped!r}")
            suffix = [] if whole else suffix[-1:]
        if suffix:
            with chain.loop_guard():
                finish = session._prefill(suffix, None, None)
            if finish is not None:
                raise Qwen38LanesSessionError(f"the prefill ended early: {finish!r}")
        position, ple_context = len(ids), session.ple_context

        def import_state() -> None:
            # The lane's rotary shift: the prompt's (the chunk driver's hand-off set the same on the traced chain; the
            # prompt ends in text after its last image, so the shift is within the position's block start), 0 for text.
            rope_shift = 0 if vision is None else min(vision.positions.shift_at(position), position & ~3)
            mtp_lanes.import_lane_state(
                model,
                self.verify,
                lane,
                **self.chain_states(),
                position=position,
                ple_context=ple_context,
                rope_shift=rope_shift,
                kept_rows=start,
            )

        if first is not None:
            if between is None:
                import_state()  # queued behind the last pass: its host work hides there
            ttnn.event_synchronize(first[1])
            pending = int(chain.pending_value(first[0]))
            chain.mark_ple_fenced()
        else:
            pending = int(chain.read_token_row())
        prefilled = self.clock_ns()
        if between is not None:
            between("prefilled", len(ids), len(ids))
        import_started = self.clock_ns()
        if first is None or between is not None:
            import_state()
        if int(chain.position()) != position:
            raise Qwen38LanesSessionError(f"device position {chain.position()} after prefilling {len(ids)} tokens")
        self.admitted += 1
        if boundary is None and start:
            boundary = start, kept.ple_context  # no later boundary: the carry stands
        if boundary is not None:
            self.conversations[lane] = self.prefilled = _Conversation(tuple(ids), *boundary, served=self.admitted)
        if self.paged:
            self.set_lane_pages(lane, block_ids)
            self.sync_page_tables()
        ttnn.synchronize_device(self.mesh)
        imported = self.clock_ns()
        timing = None if chunked is None else chunked.timing
        seconds = {
            "prefill": (prefilled - started) / 1e9 - spent,
            "import": (imported - import_started) / 1e9,
        }
        if vision is not None:
            seconds = {"tower": tower_seconds, **seconds}
        return Qwen38LaneAdmitted(
            pending=pending,
            position=position,
            ple_context=ple_context,
            seconds=seconds,
            vision=vision_record,
            prefill={
                "mode": "teacher_forced" if chunked is None else "chunked",
                "tokens": len(ids) - start,
                "reused_tokens": start,
                "forced_tokens": len(ids) if chunked is None else timing.alignment_steps + (not whole),
                "chunks": 0 if timing is None else timing.chunks,
                "long_chunks": 0 if timing is None else timing.long_chunks,
                "slabs": 0 if timing is None else timing.slabs,
            },
        )

    def write_counts(self, counts: Sequence[int]) -> None:
        mtp_lanes.write_lane_accepted(self.model, self.verify, list(counts))

    def override_commit(self, lane: int, record, committed_rows: int) -> None:
        """Lane ``lane`` commits ``committed_rows`` of the pass ``record`` instead of the device's count (the forced
        ``</think>``): the position mirror and the device row rewound to the pass's start plus the rows kept, the
        checkpoint layer's n-gram context that of the rows kept.  The count itself goes with the boundary's
        ``write_counts``."""

        verify = self.verify
        if not 1 <= committed_rows <= verify.rows:
            raise ValueError(f"committed rows must be in [1, {verify.rows}], got {committed_rows!r}")
        mirror = list(verify.positions.positions)
        mirror[lane] = int(record.positions[lane]) + committed_rows
        verify.positions.write(mirror)
        ple_state = verify.layers[PLE_CHECKPOINT_LAYER].ple
        contexts = list(ple_state.token_contexts)
        contexts[lane] = verify.pass_contexts[lane][committed_rows]
        ple_state.token_contexts = tuple(contexts)
        ple_state.validate()

    def set_blocks(self, blocks: Sequence[Sequence[int] | None]) -> None:
        current = [list(block) for block in self.lane_chain.next_tokens]
        for lane, block in enumerate(blocks):
            if block is not None:
                current[lane] = [int(token) for token in block]
        self.lane_chain.set_next_tokens(current)

    def set_held(self, held: Sequence[int] | None) -> None:
        """The lanes that hold a request (the lane chain's width pick covers them even when they are parked)."""

        self.lane_chain.set_held(held)

    def set_active(self, mask: Sequence[int]) -> None:
        flags = [int(flag) for flag in mask]
        if flags != list(self.lane_chain.active):
            self.lane_chain.set_active(flags)

    def step(self):
        return self.lane_chain.step()

    def step_enqueue(self, defer_read: bool = True, drafts_later: bool = False):
        """The launch half of :meth:`step`; :meth:`finish` lands the pass.  ``defer_read`` False: the pass row is read
        blocking in :meth:`finish`, as :meth:`step` reads it.  ``drafts_later``: :meth:`finish` lands the pass while its
        draft still runs; :meth:`settle` waits for that."""

        return self.lane_chain.step_enqueue(defer_read=defer_read, drafts_later=drafts_later)

    def settle(self) -> None:
        self.lane_chain.settle()

    def finish(self, pending):
        return self.lane_chain.finish(pending)

    def room(self, position: int) -> bool:
        return mtp_v2.verify_pass_fits(int(position), self.model.allocated_context)

    # -- release ---------------------------------------------------------------------------------

    def close(self) -> None:
        """The lane traces, the output, the draft and verify states, the carries; before the chain's own close.  The
        shared pools (paged mode) belong to the chain and stay."""

        if self.closed or self.mesh is None:
            return
        mesh = self.mesh
        ttnn.synchronize_device(mesh)
        for context_set in list(self.context_sets.values()):  # the context sets first, before the sets they share with
            self._release_context_set(context_set)
        self.context_sets = {}
        for width_set in list(self.width_sets.values()):  # the narrow widths next, before the parent they alias
            self._release_width_set(width_set)
        self.width_sets = {}
        if self.traces is not None:
            for trace_id in (*self.traces.verify_ids, self.traces.commit, self.traces.draft):
                ttnn.release_trace(mesh, trace_id)
            self.traces = None
        if self.output is not None and self.output.active:
            self.output.release_tensors()
        self.output = None
        if self.draft is not None:
            mtp_lanes.release_lane_draft_state(self.model, self.verify, self.draft)
            self.draft = None
        if self.verify is not None:
            mtp_lanes.release_lane_verify_state(self.model, self.verify)
            self.verify = None
        self._transient_l1("release")
        for carry in self.carries:
            carry.deallocate()
        self.carries = []
        ttnn.synchronize_device(mesh)
        self.closed = True
