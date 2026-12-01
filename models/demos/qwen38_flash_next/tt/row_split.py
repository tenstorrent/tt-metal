# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Prefill of ONE prompt on all mesh rows (row-split prefill, concurrency 1).

The default prefill gives every mesh row its own sequence (data parallel): a single request is copied to all rows and
each row computes the whole prompt. Here the prompt's tokens are dealt out to the rows instead, so every row computes
1/rows of them, and every row ends with the state of the whole prompt (the same state the copied prefill leaves), so
decode continues unchanged.

Why the rows run in lockstep (one layer at a time, all rows together): the routed experts are spread over all chips and
dispatch / combine run along the row axis, so every MoE layer needs every row. The rows therefore split the SEQUENCE:

  step k: row r holds the tokens [S_k + r C, S_k + (r + 1) C)   (round robin; S_{k+1} = S_k + rows * C)

so within a layer a row only needs data of earlier steps (already in the caches / carried state) and of the rows before
it in the same step. What crosses rows, per layer:
- attention / QSA indexer: the step's K / V and indexer keys (all_gather along the rows), written to every row's
  caches; each row's queries are causally masked at their own positions,
- GDN recurrence: linear in (state, v), so a segment maps S_start -> A S_start + B. Each row runs the existing chunk op
  three times: (o0, B) from a zero state, A from the identity state with v = 0, then the correction from its true start
  state (a scan over the gathered (A, B) of the rows before it) with v = 0: o = o0 + correction. No new kernel.
- the causal convolutions (GDN conv1d, PLE dilated conv): the last few inputs of the previous row (a halo).
Everything else (projections, MoE, hyper-connections, norms, PLE gates) is per token and unchanged.

Per-row selection without per-row control flow: a gathered [1, rows, ...] tensor is reduced with row weights w_j (a
[1, 1, 1, 1] tensor that is 1 on mesh row j and 0 elsewhere): sum_j w_j * x_j picks row r's entry on row r.

QSA dense / sparse queries: a query below the budget keeps every token (dense rows), above it the top blocks (sparse).
The plan keeps every step all-dense or all-sparse: the positions below the budget form the first step(s) and the budget
is a multiple of rows * 128 (the real model: 2048 = 8 * 256).

Host-side plan: plan_row_split. Device helpers: RowSplitMesh (per mesh, built once) and RowSplitStep (per step).

Fixed addresses (for tracing the split steps): the state a step carries to the next one (conv halo carries, the
GDN state, the PLE history) is written in place into buffers allocated once, and the mesh constants (row weights,
identity states) are built by RowSplitMesh.prepare before any step runs, so a step allocates nothing that outlives it.
A step's host-made inputs (token ids, RoPE rows, n-gram embeddings, QSA index rows / query positions, masks, and the
one-hot selections of where the prompt ends) are written IN PLACE into persistent buffers (RowSplitMesh.write_input,
one per name and shape), so the step's ops read them at fixed addresses and none of them depends on a host value
other than the step's plan (start, chunk, first / last).
"""

from dataclasses import dataclass, field

import torch

import ttnn
from models.demos.qwen38_flash_next.tt.step_inputs import MeshInputs, StepInputs

# Token alignment of a row's chunk: the GDN prefill chunk and the indexer's cache tiles (ratio * TILE_SIZE).
ROW_ALIGN = 128


def _round_up(x, m):
    return -(-x // m) * m


def zero_(t):
    """Zero the device tensor t in place (keeps its address; an on-device fill and a copy, no host write)."""
    zero = ttnn.zeros_like(t)
    ttnn.copy(zero, t)
    ttnn.deallocate(zero)


@dataclass(frozen=True)
class SplitStepPlan:
    start: int  # first position of the step
    chunk: int  # tokens per row
    rows: int

    @property
    def end(self):
        return self.start + self.rows * self.chunk

    def row_start(self, r):
        return self.start + r * self.chunk


def budget_fits_rows(dense_limit, rows, align=ROW_ALIGN):
    """Whether a QSA budget can end a dense step exactly: the dense steps give every row whole align-token chunks, so
    the budget must be a multiple of rows * align (the real model: 2048 = 8 * 256; a test budget of 256 on 8 rows is
    not)."""
    return dense_limit % (rows * align) == 0


def row_split_fits(n, rows, max_chunk, max_seq_len, dense_limit=None, align=ROW_ALIGN):
    """Whether an n-token prompt can take the row-split prefill: the QSA budget suits the rows (budget_fits_rows), and
    the last step, padded to rows * align-token chunks, ends inside max_seq_len. (A coarse last chunk, plan_row_split's
    coarse_last, never changes the answer: it is only taken where it ends inside max_seq_len.)"""
    if dense_limit is not None and not budget_fits_rows(dense_limit, rows, align):
        return False
    return plan_row_split(n, rows, max_chunk, dense_limit=dense_limit, align=align)[-1].end <= max_seq_len


# Coarse last chunks are multiples of this many align-token tiles once they pass it (plan_row_split's coarse_last).
COARSE_LAST_TILES = 4


def coarse_chunk(chunk, max_chunk, align=ROW_ALIGN):
    """The last step's chunk on a coarse grid: align multiples up to COARSE_LAST_TILES * align (128 .. 512 tokens per
    row), then multiples of COARSE_LAST_TILES * align (1024, 1536, 2048), at most max_chunk. A last step's chunk is
    part of its trace key (RowSplitStep.key), so the grid cuts the last-step keys of every QSA width from
    max_chunk / align (16) to 7, at the cost of padding: at most 511 tokens per row, and only in a last step of more
    than 4K tokens."""
    step = COARSE_LAST_TILES * align
    if chunk <= step:
        return chunk
    return min(max_chunk, _round_up(chunk, step))


def row_split_mode(model, enabled):
    """The row split as it can run on a model: 'off' (QWEN38_ROW_SPLIT=0), 'unsupported(<why>)' when the model can never
    take it (Qwen38FlashNextModel.row_split_unsupported), else 'on'."""
    if not enabled:
        return "off"
    why = model.row_split_unsupported()
    return f"unsupported({why})" if why else "on"


def takes_row_split(model, lengths, others_live, enabled, split_min_tokens):
    """Whether a prefill takes the row split (Qwen38FlashNextModel.prefill_slot_split): one new prompt, longer than
    split_min_tokens and within the split's padded length (model.split_fits), and no other live user (others_live).
    The vLLM wrapper and the generator decide with this, so the bench takes the path the server takes."""
    return (
        enabled
        and not others_live
        and len(lengths) == 1
        and lengths[0] > split_min_tokens
        and model.split_fits(lengths[0])
    )


def plan_row_split(n, rows, max_chunk, dense_limit=None, align=ROW_ALIGN, coarse_last=False, max_end=None):
    """Steps of a row-split prefill of n tokens. max_chunk: most tokens per row and step (the model's prefill_chunk).
    dense_limit: the QSA budget when the model has attention layers (None: no constraint): every step is entirely below
    it or entirely at/above it. coarse_last: the prompt's last step takes a chunk on the coarse grid (coarse_chunk), so
    fewer step keys exist (traced split steps: split_trace.py), when it still ends at or before max_end (None: no
    bound); otherwise the fine one. -> [SplitStepPlan], covering [0, end) with end >= n (the tail is padding)."""
    assert n > 0 and rows > 0
    assert max_chunk % align == 0, f"max_chunk {max_chunk} is not a multiple of {align}"
    steps = []
    pos = 0

    def fill(limit):
        """Steps from pos up to `limit` (the last one may run past it, as padding)."""
        nonlocal pos
        while pos < limit:
            remaining = limit - pos
            chunk = min(max_chunk, _round_up(-(-remaining // rows), align))
            steps.append(SplitStepPlan(pos, chunk, rows))
            pos += rows * chunk

    if dense_limit is not None:
        assert budget_fits_rows(
            dense_limit, rows, align
        ), f"QSA budget {dense_limit} is not a multiple of {rows * align}"
    if dense_limit is not None and n > dense_limit:
        fill(dense_limit)  # dense steps end exactly at the budget (it is a multiple of rows * align)
        assert pos == dense_limit, (pos, dense_limit)
    first_tail = len(steps)
    fill(n)
    if coarse_last and len(steps) > first_tail:  # the last step of the prompt (not one that ends at the budget)
        last = steps[-1]
        coarse = SplitStepPlan(last.start, coarse_chunk(last.chunk, max_chunk, align), rows)
        crosses_budget = dense_limit is not None and coarse.start < dense_limit < coarse.end
        if not crosses_budget and (max_end is None or coarse.end <= max_end):
            steps[-1] = coarse
    return steps


@dataclass
class RowSplitStep(StepInputs):
    """One step of a row-split prefill: the plan, the prompt length, and the per-row device tensors of the step (shared
    by every layer, freed by close())."""

    mesh_split: "RowSplitMesh"
    plan: SplitStepPlan
    n: int  # prompt length (real tokens)
    is_first: bool
    is_last: bool
    tokens: torch.Tensor  # the prompt's token ids [n] (host)
    capturing: bool = False  # recorded into a trace (split_trace.py): inputs are looked up, not written
    # What else selects the step's ops besides its chunk and first / last: the QSA indexer's shape (dense, or sparse
    # over a power of two of block columns: SlotQSAIndexer.split_shape), set by the model (_split_variant).
    variant: object = None
    _owned: list = field(default_factory=list)
    _inputs: dict = field(default_factory=dict)  # name -> persistent buffer written this step (not owned)
    recorded: dict = field(default_factory=dict)  # name -> (make_host, dtype, layout, placement, key): how to write it

    @property
    def input_store(self):
        return self.mesh_split.inputs

    @property
    def key(self):
        """What selects the step's ops (and its trace): tokens per row, whether it starts / ends the prompt, and its
        variant (the QSA shape). Not where it starts: the KV rows and indexer blocks are written at device positions
        (start_positions, block_start_positions) and every position-dependent table is a step input, so the middle
        steps of one QSA width share one trace. Where the prompt ends inside the last step is device data too
        (token_mask, last_row_onehot, window_select)."""
        return (self.plan.chunk, self.is_first, self.is_last, self.variant)

    @property
    def rows(self):
        return self.plan.rows

    @property
    def chunk(self):
        return self.plan.chunk

    @property
    def start(self):
        return self.plan.start

    def valid(self, r):
        """Real tokens in row r's chunk (0 .. chunk)."""
        return max(0, min(self.chunk, self.n - self.plan.row_start(r)))

    @property
    def padded(self):
        return self.plan.end > self.n

    @property
    def last_row(self):
        """Row holding the prompt's last token (last step only)."""
        assert self.is_last
        return (self.n - 1 - self.start) // self.chunk

    @property
    def last_valid(self):
        """Real tokens in the last row's chunk (last step only)."""
        return self.valid(self.last_row)

    def positions(self):
        """Host positions [rows, chunk] of every row's tokens."""
        return torch.stack(
            [torch.arange(self.plan.row_start(r), self.plan.row_start(r) + self.chunk) for r in range(self.rows)]
        )

    def row_ids(self, pad_id=0):
        """Host token ids [rows, chunk] of every row's tokens (pad_id past the prompt). Only the step's tokens are
        copied: a long prompt has tens of steps, and each asks for its ids several times."""
        ids = torch.full((self.plan.end - self.start,), int(pad_id), dtype=torch.long)
        real = self.tokens[self.start : min(self.plan.end, self.n)]
        ids[: real.numel()] = real
        return ids.reshape(self.rows, self.chunk)

    def mtp_row_ids(self, pad_id=0):
        """Host token ids [rows, chunk] of the MTP head's pairs at every row's positions: the token after each one
        (position t pairs the main model's residual h_t with token t + 1, tt/mtp.py). The prompt's last position has no
        next token yet (the first output token comes from the step's logits): it takes pad_id, as the padding past the
        prompt (Qwen38MtpHead.prefill_split). Only the step's tokens are copied, as row_ids."""
        ids = torch.full((self.plan.end - self.start,), int(pad_id), dtype=torch.long)
        real = self.tokens[self.start + 1 : min(self.plan.end, self.n - 1) + 1]
        ids[: real.numel()] = real
        return ids.reshape(self.rows, self.chunk)

    def _context_before(self, p, k, eos):
        ctx = torch.full((k,), int(eos), dtype=torch.long)
        lo = max(0, p - k)
        hi = min(p, self.n)
        if hi > lo:
            ctx[k - (p - lo) : k - (p - lo) + (hi - lo)] = self.tokens[lo:hi]
        return ctx

    def row_context(self, k, eos):
        """[rows, k]: the k token ids before each row's chunk (eos before position 0) - the n-gram context."""
        return torch.stack([self._context_before(self.plan.row_start(r), k, eos) for r in range(self.rows)])

    def final_context(self, k, eos):
        """[rows, k]: the prompt's last k token ids on every row - the n-gram context decode continues from."""
        return self._context_before(self.n, k, eos)[None].expand(self.rows, k).clone()

    def keep(self, t):
        self._owned.append(t)
        return t

    # Where the prompt ends (last_row, last_valid) reaches the device only through the inputs below, never through an
    # op's shape or slice bounds: the programs of a step depend on its plan alone (Qwen38FlashNextModel.ensure_warm),
    # so a prompt of a length never seen runs no new program.
    def start_positions(self):
        """uint32 [1, 1, 1, 1] on every chip: the step's first position (SparseKVCache.write_at, so the KV write's
        program does not depend on where the step starts). A step input: written before the step, read by a replay."""
        return self.input(
            "start_positions",
            lambda s: torch.full((1, 1, 1, 1), s.start, dtype=torch.int32),
            ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            placement="replicate",
        )

    def block_start_positions(self, ratio):
        """uint32 [1, 1, 1, 1] on every chip: the step's first QSA block (start / ratio), for the indexer's block-cache
        write at a device position (as start_positions for the KV rows). A step input."""
        return self.input(
            ("block_start_positions", ratio),
            lambda s: torch.full((1, 1, 1, 1), s.start // ratio, dtype=torch.int32),
            ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            placement="replicate",
        )

    def token_mask(self):
        """fp32 [1, chunk, 1] per row: 1 on real tokens, 0 on padding. Every last step has one (all ones when it has
        no padding), so the step's ops do not depend on where the prompt ends; None on the other steps (no padding)."""
        if not self.is_last:
            assert not self.padded
            return None

        def make(s):
            m = torch.zeros(s.rows, s.chunk, 1)
            for r in range(s.rows):
                m[r, : s.valid(r)] = 1.0
            return m

        return self.input("token_mask", make, ttnn.float32)

    def last_row_onehot(self, dtype):
        """[1, rows, 1, 1] on every mesh row: 1 at the row holding the prompt's last token (last step only); the
        input of RowSplitMesh.select_row."""

        def make(s):
            m = torch.zeros(s.rows, s.rows, 1, 1)
            m[:, s.last_row] = 1.0
            return m

        return self.input(("last_row", dtype), make, dtype)

    def window_select(self, name, length, total, lead=0, dtype=ttnn.bfloat16):
        """One-hot [*(1,) * lead, length, total] on every mesh row: row i picks column last_valid + i (last step only),
        i.e. the `length` inputs before the last real token of a [carry (length) | chunk] tensor - a matmul in place of
        a slice at the host value last_valid."""

        def make(s):
            v = s.last_valid
            m = torch.zeros(s.rows, *([1] * lead), length, total)
            m[..., torch.arange(length), v + torch.arange(length)] = 1.0
            return m

        return self.input((name, length, total), make, dtype)

    def close(self):
        for t in self._owned:
            ttnn.deallocate(t)
        self._owned.clear()
        self.close_inputs()


class RowSplitMesh:
    """Per-mesh helpers of the row-split prefill: row weights and row-sharded uploads."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.rows, self.cols = mesh.shape
        self._weights = {}
        self._identity = {}
        self._zero_state = {}
        self.inputs = MeshInputs(mesh)  # the steps' persistent inputs (step_inputs.py)

    def prepare(self, dtypes=(ttnn.bfloat16, ttnn.float32), identity_shapes=()):
        """Build the mesh constants up front (before any step runs or is captured): the row weights of every row in
        each of dtypes, and the identity and zero states of identity_shapes [(heads, dim)]. Later uses only look them
        up."""
        for dtype in dtypes:
            for j in range(self.rows):
                self.row_weight(j, dtype)
        for heads, dim in identity_shapes:
            self.identity_state(heads, dim)
            self.zero_state(heads, dim)
        return self

    def put_rows(self, host, dtype, layout=ttnn.TILE_LAYOUT, device=True):
        """host [rows, *local] -> row r's slice on mesh row r (replicated across its columns), local shape kept.
        device=False: the host-side multi-device tensor of the same layout (for copy_host_to_device_tensor)."""
        assert host.shape[0] == self.rows, f"{host.shape[0]} != {self.rows} rows"
        placement = dict(device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG) if device else {}
        return ttnn.from_torch(
            host,
            dtype=dtype,
            layout=layout,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, None)),
            **placement,
        )

    def write_input(self, name, host, dtype, layout=ttnn.TILE_LAYOUT, write=True):
        """A row-sharded step input into its persistent buffer (MeshInputs.write, placement "rows") -> (buffer, key)."""
        return self.inputs.write(name, host, dtype, layout, placement="rows", write=write)

    @property
    def _inputs(self):
        return self.inputs.buffers

    def retain_inputs(self, keys):
        self.inputs.retain(keys)

    def free_inputs(self):
        self.inputs.free()

    def _state_constant(self, cache, heads, dim, host):
        """fp32 recurrent state [1, heads, dim, dim] of host [dim, dim] in every head, replicated (kept for the mesh's
        lifetime, shared by every GDN layer of that shape)."""
        key = (heads, dim)
        if key not in cache:
            cache[key] = ttnn.from_torch(
                host.expand(1, heads, dim, dim).contiguous(),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        return cache[key]

    def identity_state(self, heads, dim):
        """The identity recurrent state [1, heads, dim, dim] (_state_constant)."""
        return self._state_constant(self._identity, heads, dim, torch.eye(dim, dtype=torch.float32))

    def zero_state(self, heads, dim):
        """The zero recurrent state [1, heads, dim, dim] (_state_constant). The GDN chunk op builds its own when given
        none, which uploads from the host: illegal under trace capture."""
        return self._state_constant(self._zero_state, heads, dim, torch.zeros(dim, dim, dtype=torch.float32))

    def row_weight(self, j, dtype):
        """[1, 1, 1, 1]: 1 on mesh row j, 0 on the others (kept for the mesh's lifetime)."""
        key = (j, dtype)
        if key not in self._weights:
            host = torch.zeros(self.rows, 1, 1, 1)
            host[j] = 1.0
            self._weights[key] = self.put_rows(host, dtype)
        return self._weights[key]

    def pick(self, entries):
        """entries[j] (one tensor per row index j, same shape, TILE) -> on mesh row r: entries[r]. Exact (x * 1 and
        x * 0, then sums with zeros)."""
        assert len(entries) == self.rows
        out = None
        for j, e in enumerate(entries):
            term = ttnn.multiply(e, self.row_weight(j, e.dtype), memory_config=ttnn.DRAM_MEMORY_CONFIG)
            if out is None:
                out = term
            else:
                total = ttnn.add(out, term, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(out)
                ttnn.deallocate(term)
                out = total
        return out

    def gather_rows(self, x, dim):
        """all_gather along the mesh rows: every row gets the rows' x concatenated on dim (in row order)."""
        return ttnn.all_gather(x, dim=dim, cluster_axis=0, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def entry(self, gathered, j, dim=1):
        """Entry j of a [1, rows, ...] gathered tensor (dim 1) -> [1, 1, ...]."""
        shape = list(gathered.shape)
        begin = [0] * len(shape)
        end = list(shape)
        begin[dim], end[dim] = j, j + 1
        return ttnn.slice(gathered, begin, end, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def halo(self, tail, carry):
        """Halo of a causal convolution. tail [1, 1, L, W] TILE: each row's last L inputs of this step; carry
        [1, 1, L, W] TILE (identical on every row): the last L inputs before this step (previous step's last row, zeros
        at the sequence start). -> halo [1, 1, L, W]: on row r the last L inputs before its chunk, i.e. row r - 1's tail
        or the carry on row 0. The carry is then advanced IN PLACE (its address is kept) to this step's last row's
        tail, identical on every row: the next step's carry."""
        gathered = self.gather_rows(tail, dim=1)  # [1, rows, L, W]
        entries = [carry] + [self.entry(gathered, j) for j in range(self.rows - 1)]
        halo = self.pick(entries)
        for e in entries[1:]:
            ttnn.deallocate(e)
        next_carry = self.entry(gathered, self.rows - 1)
        ttnn.deallocate(gathered)
        ttnn.copy(next_carry, carry)  # after pick: halo is its own tensor
        ttnn.deallocate(next_carry)
        return halo

    def select_row(self, x, onehot):
        """x [1, 1, ...] -> on every row the value of the row onehot marks (onehot [1, rows, 1, ...]: 1 at that row,
        a step input, e.g. RowSplitStep.last_row_onehot). As from_row with the row as device data: exact (x * 1 and
        x * 0, then sums with zeros)."""
        gathered = self.gather_rows(x, dim=1)  # [1, rows, ...]
        weighted = ttnn.multiply(gathered, onehot, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(gathered)
        out = self.entry(weighted, 0)
        for j in range(1, self.rows):
            e = self.entry(weighted, j)
            total = ttnn.add(out, e, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(out)
            ttnn.deallocate(e)
            out = total
        ttnn.deallocate(weighted)
        return out

    def from_row(self, x, r):
        """x [1, 1, ...] (row r's value is the one wanted) -> row r's value on every row."""
        gathered = self.gather_rows(x, dim=1)
        out = self.entry(gathered, r)
        ttnn.deallocate(gathered)
        return out
