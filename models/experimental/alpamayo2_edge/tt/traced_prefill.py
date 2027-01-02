# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Callable, NamedTuple

import torch
import torch.nn.functional as F

import ttnn
from models.experimental.alpamayo2_edge.common.inputs import ModelInputs
from models.experimental.alpamayo2_edge.tt.positions import TtDecodePositions
from models.experimental.alpamayo2_edge.tt.frame_store import FrameKeys, FrameStore, SlotPlan, StoreShape
from models.experimental.alpamayo2_edge.tt.text.model import TtLanguageModel
from models.experimental.alpamayo2_edge.tt.text.model_config import PREFILL_INPUT_MEMORY_CONFIG, prefill_rows
from models.experimental.alpamayo2_edge.tt.text.prefill import prefill_chunks
from models.experimental.alpamayo2_edge.tt.text.rope import host_prefill_tables
from models.experimental.alpamayo2_edge.tt.text.sampling import TtTokenSampler
from models.experimental.alpamayo2_edge.tt.trace import PendingTokens, StepOutputs, TtTrace, copy_to_device
from models.experimental.alpamayo2_edge.tt.vision.frames import select_frames
from models.experimental.alpamayo2_edge.tt.vision.model import TtVisionTower


def prompt_len(inputs: ModelInputs) -> int:
    if inputs.input_ids.shape[0] != 1:
        raise ValueError(f"the model prefills one prompt, got a batch of {inputs.input_ids.shape[0]}")
    return inputs.input_ids.shape[1]


def host_row_tile(values: torch.Tensor) -> ttnn.Tensor:
    """``[n]`` ids or flags as a uint32 ``[1, 1, 1, n]`` tile on host."""
    return ttnn.from_torch(values.reshape(1, 1, 1, -1), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT)


def host_indices(indices: torch.Tensor) -> ttnn.Tensor:
    """``[n]`` token ids or row indices as uint32 ``[1, n]`` on host, as the embedding lookups read them."""
    return ttnn.from_torch(indices[None].to(torch.int32), dtype=ttnn.uint32)


class PrefillShape(NamedTuple):
    """What the prefill's ops depend on besides the prompt's values."""

    rows: int
    encoded_grids: tuple  # the grids of the frames the tower encodes
    store: StoreShape | None  # None without frame keys
    drafted: bool  # with rows after the prompt for a draft of its chain of thought


@dataclass(frozen=True)
class FramePlan:
    """Which of a prompt's frames the tower encodes; with frame keys, also where each frame is stored."""

    encoded: tuple[int, ...]  # indices into the prompt's frames, in the order the tower encodes them
    slots: SlotPlan | None  # None without frame keys
    shape: PrefillShape


@dataclass
class PrefillInputs:
    """Everything a prefill reads that the prompt writes, on host or on device alike.

    The prefill gathers its inputs from one row-major table, ``[0, rows)`` the token embeddings of every prefill
    row, then the tower's outputs (``TtVisionTower.output_rows``, each group's padding included), then, with
    frame keys, the frame store (``FrameStore.flat``).
    """

    patches: list[ttnn.Tensor]  # one per frame group, as the vision tower runs them
    token_ids: ttnn.Tensor  # uint32 [1, rows], the draft after the prompt, then token id 0
    # uint32 [1, rows]: each row's table row. A text row takes its token embedding, an image row its image token,
    # from the tower if its frame is encoded and else from the store, so the gather copies the image tokens exactly.
    source_rows: ttnn.Tensor
    cos: list[ttnn.Tensor]  # one per prefill chunk
    sin: list[ttnn.Tensor]
    logit_row_selector: ttnn.Tensor  # TtLanguageModel.host_logit_row_selector
    # None unless the prompt has frame keys and encodes frames: uint32 [1, k * slot_rows], the table rows of
    # the k encoded frames' tokens, a slot each (SlotPlan.write_rows), and their slots (SlotPlan.host_slot_table).
    store_write_rows: ttnn.Tensor | None = None
    store_write_slots: ttnn.Tensor | None = None
    # None without draft rows; else uint32 [1, 1, 1, draft tokens + 1] tiles, as TtTokenSampler.draw_draft reads them.
    # The draft, then the vocabulary size, which no draw takes.
    draft_expected: ttnn.Tensor | None = None
    # One in the row that takes the anchor, else zero.
    draft_anchor: ttnn.Tensor | None = None

    def tensors(self) -> list[ttnn.Tensor]:
        """Every tensor, in field order."""
        return [t for f in fields(self) for t in _as_list(getattr(self, f.name))]

    def map(self, fn: Callable[[ttnn.Tensor], ttnn.Tensor]) -> "PrefillInputs":
        """The same inputs with ``fn`` applied to every tensor."""
        return PrefillInputs(**{f.name: _apply(fn, getattr(self, f.name)) for f in fields(self)})


def _as_list(value) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _apply(fn, value):
    if value is None:
        return None
    return [fn(t) for t in value] if isinstance(value, list) else fn(value)


class TtTracedPrefill:
    """The prefill, from a prompt's frames to its next token, replayed from a trace
    (``TtTrace``) over device inputs it owns.

    Each prompt is planned first (``plan``). A prompt of the shape (``PrefillShape``) the inputs were allocated
    for overwrites them, so the trace stays valid. A prompt of another shape gets new inputs, and the prefill runs
    op by op before it is captured again. New inputs, like the tower's position embeddings and masks of new frame
    grids, would be overwritten by the replays of any trace captured before them, so the owner releases its other
    traces when ``needs_new_inputs``.

    A prompt with frame keys keeps its image tokens in the frame store (``frame_store.py``) and, while the store
    keeps its shape, encodes only the frames it does not hold. A stream whose ticks each add one frame per camera
    then encodes those frames only, at one shape from tick to tick, once the store holds every frame its prompts list.
    The store outlives the inputs, so a prompt without keys leaves it as it is.

    A drafted prompt (``plan`` with ``drafted``) has the sampler's ``draft_tokens`` rows after it for a draft of
    its chain of thought, such as a stream's previous one, at the rows and rotary positions decode steps would give them. The
    sampler draws after the prompt and after each draft row (``TtTokenSampler.draw_draft``), and the prefill
    leaves the decode positions after the draft tokens it keeps, so the decode steps continue from there.
    """

    def __init__(
        self,
        device,
        vision: TtVisionTower,
        language_model: TtLanguageModel,
        text_config,
        sampler: TtTokenSampler,
        positions: TtDecodePositions,
        frame_store_slots: int,
    ):
        self.device = device
        self.draft_tokens = sampler.draft_tokens
        self.positions = positions
        self.vision = vision
        self.language_model = language_model
        self.text_config = text_config
        self.sampler = sampler
        self.shape = None
        self.inputs = None
        self.groups = None
        self.chunks = None
        self.store = FrameStore(device, text_config.hidden, frame_store_slots)
        self.trace = TtTrace(device, self.forward)

    def plan(self, inputs: ModelInputs, frame_keys: FrameKeys | None = None, drafted: bool = False) -> FramePlan:
        """Which frames the prefill of ``inputs`` encodes and where it stores them, and whether it has draft rows.
        Changes nothing; the plan holds until the next keyed prefill, so a prompt is planned once and the plan
        passed to ``needs_new_inputs`` and the prefill.

        Raises:
            ValueError: A batch of prompts; frame keys for no frames, not one per frame or not distinct; draft
                rows for a prefill without them, or past the prefill chunk the prompt ends in.
        """
        grid_thw = inputs.image_grid_thw
        n = prompt_len(inputs)
        if drafted and not self.draft_tokens:
            raise ValueError("this prefill has no draft rows")
        rows = prefill_rows(n + (self.draft_tokens if drafted else 0))
        if drafted and not self.drafts(n):
            raise ValueError(f"the draft rows after a {n}-token prompt cross into another prefill chunk")
        tokens = self.vision.frame_tokens(grid_thw)
        if frame_keys is None:
            encoded, slots = range(len(grid_thw)), None
        else:
            slots = self.store.plan(frame_keys, tokens)
            encoded = slots.new_frames
        # Largest frames first: equally sized frames then sit side by side, so the tower's attention runs one
        # batched call per frame size.
        encoded = tuple(sorted(encoded, key=lambda i: -tokens[i]))
        grids = tuple(map(tuple, grid_thw[list(encoded)].tolist()))
        return FramePlan(encoded, slots, PrefillShape(rows, grids, slots.shape if slots else None, drafted))

    def drafts(self, n: int) -> bool:
        """Whether an ``n``-token prompt can take draft rows: they and the prompt's last token must share its last
        prefill chunk."""
        return bool(self.draft_tokens) and self.language_model.selects_last_chunk(
            n, prefill_rows(n + self.draft_tokens), self.draft_tokens + 1
        )

    def host_inputs(
        self, inputs: ModelInputs, plan: FramePlan, draft: Sequence[int] = (), anchor_index: int | None = None
    ) -> PrefillInputs:
        """With draft rows, ``anchor_index`` is required: the index of the chain-of-thought token the anchor takes,
        so the row that draws it takes the anchor; an index past the draws marks none. ``draft`` needs draft
        rows."""
        assert plan.shape.drafted or not draft, "a draft needs a drafted plan"
        assert not plan.shape.drafted or anchor_index is not None, "a drafted plan needs the anchor's index"
        n = prompt_len(inputs)
        rows = plan.shape.rows
        grid_thw = inputs.image_grid_thw
        encoded_grids = grid_thw[list(plan.encoded)]
        tokens = self.vision.frame_tokens(grid_thw)
        # Each frame's rows in the prompt, and each encoded frame's rows in the table.
        prompt_rows = (inputs.mm_token_type_ids[0] == 1).nonzero().flatten().split(tokens)
        tower_rows = (rows + self.vision.token_rows(encoded_grids)).split([tokens[i] for i in plan.encoded])
        tower_rows = dict(zip(plan.encoded, tower_rows))
        store_offset = rows + self.vision.output_rows(encoded_grids)

        source_rows = torch.arange(rows)
        for frame, frame_prompt_rows in enumerate(prompt_rows):
            if frame in tower_rows:
                source_rows[frame_prompt_rows] = tower_rows[frame]
            else:
                first = store_offset + plan.slots.first_row(frame)
                source_rows[frame_prompt_rows] = torch.arange(first, first + tokens[frame])

        store_write_rows = store_write_slots = None
        if plan.slots is not None and plan.encoded:
            store_write_rows = host_indices(plan.slots.write_rows(tower_rows))
            store_write_slots = plan.slots.host_slot_table()

        token_ids, position_ids = inputs.input_ids[0], inputs.position_ids[:, 0]
        logit_rows = 1
        draft_expected = draft_anchor = None
        if plan.shape.drafted:
            assert len(draft) <= self.draft_tokens, f"a {len(draft)}-token draft exceeds {self.draft_tokens} rows"
            token_ids = torch.cat([token_ids, torch.tensor(draft, dtype=token_ids.dtype)])
            # A decoded token's rotary position is its cache row plus the rope delta, the same on every axis.
            draft_positions = torch.arange(n, n + self.draft_tokens) + int(inputs.rope_deltas.reshape(-1)[0])
            position_ids = torch.cat([position_ids, draft_positions.expand(3, -1).to(position_ids.dtype)], dim=1)
            logit_rows = self.draft_tokens + 1
            expected = torch.full((logit_rows,), self.language_model.vocab, dtype=torch.int32)
            expected[: len(draft)] = torch.tensor(draft, dtype=torch.int32)
            anchor = (torch.arange(logit_rows) == anchor_index).to(torch.int32)
            draft_expected, draft_anchor = host_row_tile(expected), host_row_tile(anchor)
        cos, sin = host_prefill_tables(
            self.text_config, position_ids, rows, self.language_model.chunk_rows, self.device
        )
        return PrefillInputs(
            patches=self.vision.host_patches(select_frames(inputs.patches, grid_thw, plan.encoded), encoded_grids),
            token_ids=host_indices(F.pad(token_ids, (0, rows - len(token_ids)))),
            source_rows=host_indices(source_rows),
            cos=cos,
            sin=sin,
            logit_row_selector=self.language_model.host_logit_row_selector(n, rows, logit_rows),
            store_write_rows=store_write_rows,
            store_write_slots=store_write_slots,
            draft_expected=draft_expected,
            draft_anchor=draft_anchor,
        )

    def needs_new_inputs(self, plan: FramePlan) -> bool:
        return plan.shape != self.shape

    def write(
        self,
        inputs: ModelInputs,
        plan: FramePlan,
        seed: int,
        draft: Sequence[int] = (),
        anchor_index: int | None = None,
    ):
        """Writes a prompt's inputs, and its draft's with draft rows, to the device, over the current ones if it
        has their shape, else to new ones, and the sampler's ``seed``; with frame keys, readies the store for the
        prefill that writes it.

        Raises:
            ValueError: A stale plan (``FrameSlots``), before any change.
        """
        if plan.slots is not None:
            self.store.check(plan.slots)
        self.sampler.set_seed(seed)
        host = self.host_inputs(inputs, plan, draft, anchor_index)
        if plan.shape != self.shape:
            # Before the store: a store of a new shape comes with a new prefill shape, and no trace may outlive
            # the store it reads.
            self.trace.reset()
            self._free_inputs()
        if plan.slots is not None:
            self.store.prepare(plan.slots)
        if self.inputs is not None:
            copy_to_device(host.tensors(), self.inputs.tensors())
            return
        self.inputs = host.map(lambda t: ttnn.to_device(t, self.device, memory_config=PREFILL_INPUT_MEMORY_CONFIG))
        self.shape = plan.shape
        self.groups = self.vision.group_inputs(self.inputs.patches, inputs.image_grid_thw[list(plan.encoded)])
        self.chunks = prefill_chunks(plan.shape.rows, self.language_model.chunk_rows, self.inputs.cos, self.inputs.sin)

    def gather_table(self) -> ttnn.Tensor:
        """The written prompt's gather table ``[table rows, hidden]``, row-major (``PrefillInputs``)."""
        image_tokens = self.vision(self.groups)
        text = self.language_model.embed(self.inputs.token_ids, PREFILL_INPUT_MEMORY_CONFIG)
        store = [self.store.flat()] if self.shape.store is not None else []
        stacked = ttnn.concat([text, *image_tokens, *store], dim=2, memory_config=PREFILL_INPUT_MEMORY_CONFIG)
        for t in [text, *image_tokens]:
            ttnn.deallocate(t)
        # The gathers read their table row-major.
        table = ttnn.to_layout(stacked, ttnn.ROW_MAJOR_LAYOUT, memory_config=PREFILL_INPUT_MEMORY_CONFIG)
        ttnn.deallocate(stacked)
        return ttnn.reshape(table, (table.shape[-2], table.shape[-1]))

    def gather(self, rows: ttnn.Tensor, table: ttnn.Tensor) -> ttnn.Tensor:
        """Table rows ``rows`` as ``[1, 1, len(rows), hidden]`` tiles."""
        x = ttnn.embedding(rows, table, layout=ttnn.TILE_LAYOUT, memory_config=PREFILL_INPUT_MEMORY_CONFIG)
        return ttnn.reshape(x, (1, 1, x.shape[-2], x.shape[-1]))

    def store_encoded_frames(self, table: ttnn.Tensor):
        """Writes the encoded frames' tokens from ``table`` to their store slots."""
        tokens = self.gather(self.inputs.store_write_rows, table)
        self.store.write(tokens, self.inputs.store_write_slots)
        ttnn.deallocate(tokens)

    def forward(self) -> StepOutputs:
        """Fills the KV cache with the written prompt from index 0 and, with frame keys, stores its encoded
        frames. Runs on device only; returns the next token's logits ``[1, 1, 1, vocab]`` and the token the
        sampler draws from them into its ``token``. With draft rows, returns the logits after the prompt and
        each draft row and the draws ``TtTokenSampler.draw_draft`` checks the draft against, and advances the
        decode positions past the draft tokens it keeps."""
        table = self.gather_table()
        x = self.gather(self.inputs.source_rows, table)
        if self.inputs.store_write_rows is not None:
            # The table holds a copy of the store, so overwriting slots leaves this prompt's gather intact.
            self.store_encoded_frames(table)
        ttnn.deallocate(table)
        if not self.shape.drafted:
            logits = self.language_model.prefill(x, self.chunks, self.inputs.logit_row_selector)
            return StepOutputs(logits, self.sampler(logits))
        logits = self.language_model.prefill(
            x, self.chunks, self.inputs.logit_row_selector, logit_rows=self.draft_tokens + 1
        )
        drawn, accepted = self.sampler.draw_draft(logits, self.inputs.draft_anchor, self.inputs.draft_expected)
        self.positions.advance_by(accepted)
        ttnn.deallocate(accepted)
        return StepOutputs(logits, drawn)

    def _run(
        self,
        inputs: ModelInputs,
        plan: FramePlan,
        seed: int,
        read: Callable = lambda outputs: None,
        draft: Sequence[int] = (),
        anchor_index: int | None = None,
    ):
        """Writes the prompt, queues its prefill and returns ``read`` of the outputs (``TtTrace``)."""
        self.write(inputs, plan, seed, draft, anchor_index)
        out = self.trace(read)
        if plan.slots is not None:
            self.store.record(plan.slots)
        return out

    def launch(
        self,
        inputs: ModelInputs,
        plan: FramePlan,
        *,
        seed: int,
        draft: Sequence[int] = (),
        anchor_index: int | None = None,
    ) -> PendingTokens:
        """Prefills the prompt without waiting for it; returns the token drawn with ``seed``, which the next
        decode step reads, on its way to the host. With draft rows, returns every row's draw
        (``TtTokenSampler.draw_draft``) instead: ``draft`` is checked against them, and the row at
        ``anchor_index`` takes the anchor."""
        return self._run(inputs, plan, seed, StepOutputs.read_token, draft, anchor_index)

    def queue(self, inputs: ModelInputs, plan: FramePlan, *, seed: int):
        """Prefills the prompt, reading nothing back. Not for a drafted plan."""
        assert not plan.shape.drafted, "a drafted prefill is launched"
        self._run(inputs, plan, seed)

    def read_logits(self, inputs: ModelInputs, plan: FramePlan, *, seed: int) -> torch.Tensor:
        """Prefills the prompt and waits for the next token's logits, ``[vocab]``. Not for a drafted plan."""
        assert not plan.shape.drafted, "a drafted prefill is launched"
        return self._run(inputs, plan, seed, StepOutputs.read_logits)

    def release(self):
        """Frees the trace, the inputs and the frame store; the tower keeps its position embeddings and
        masks."""
        self.trace.release()
        self._free_inputs()
        self.store.release()

    def _free_inputs(self):
        if self.inputs is not None:
            for t in self.inputs.tensors():
                ttnn.deallocate(t)
        self.shape = self.inputs = self.groups = self.chunks = None
