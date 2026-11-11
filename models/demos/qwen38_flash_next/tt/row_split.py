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
"""

from dataclasses import dataclass, field

import torch

import ttnn

# Token alignment of a row's chunk: the GDN prefill chunk and the indexer's cache tiles (ratio * TILE_SIZE).
ROW_ALIGN = 128

# One-hot row selection (RowSplitStep.window_select): exact on bf16 inputs (fp32 accumulation, full fidelity).
SELECT_COMPUTE = ttnn.types.BlackholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False
)


def _round_up(x, m):
    return -(-x // m) * m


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
    the last step, padded to rows * align-token chunks, ends inside max_seq_len."""
    if dense_limit is not None and not budget_fits_rows(dense_limit, rows, align):
        return False
    return plan_row_split(n, rows, max_chunk, dense_limit=dense_limit, align=align)[-1].end <= max_seq_len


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


def plan_row_split(n, rows, max_chunk, dense_limit=None, align=ROW_ALIGN):
    """Steps of a row-split prefill of n tokens. max_chunk: most tokens per row and step (the model's prefill_chunk).
    dense_limit: the QSA budget when the model has attention layers (None: no constraint): every step is entirely below
    it or entirely at/above it. -> [SplitStepPlan], covering [0, end) with end >= n (the tail is padding)."""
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
    fill(n)
    return steps


@dataclass
class RowSplitStep:
    """One step of a row-split prefill: the plan, the prompt length, and the per-row device tensors of the step (shared
    by every layer, freed by close())."""

    mesh_split: "RowSplitMesh"
    plan: SplitStepPlan
    n: int  # prompt length (real tokens)
    is_first: bool
    is_last: bool
    tokens: torch.Tensor  # the prompt's token ids [n] (host)
    _owned: list = field(default_factory=list)
    _cache: dict = field(default_factory=dict)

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
        """Host token ids [rows, chunk] of every row's tokens (pad_id past the prompt)."""
        padded = torch.full((max(self.plan.end, self.n),), int(pad_id), dtype=torch.long)  # whole prompt + padding
        padded[: self.n] = self.tokens[: self.n]
        return padded[self.start : self.plan.end].reshape(self.rows, self.chunk)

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

    def cached(self, key, make):
        """A step tensor shared by the layers (built on first use, freed by close)."""
        if key not in self._cache:
            self._cache[key] = self.keep(make())
        return self._cache[key]

    # Where the prompt ends (last_row, last_valid) reaches the device only through the inputs below, never through an
    # op's shape or slice bounds: the programs of a step depend on its plan alone (Qwen38FlashNextModel.ensure_warm),
    # so a prompt of a length never seen runs no new program.
    def window_select(self, k, total, first, rank=4):
        """bf16 one-hot [1, .., 1, k, total] of this rank (replicated): row i picks entry first + i of a [.., total, ..]
        tensor (RowSplitMesh.select_rows, exact on bf16). first: an int (host)."""
        assert 0 <= first and first + k <= total, f"rows {first} .. {first + k} of {total}"

        def make():
            sel = torch.zeros(k, total)
            sel[torch.arange(k), first + torch.arange(k)] = 1.0
            return self.mesh_split.put_replicated(sel.reshape((1,) * (rank - 2) + (k, total)), ttnn.bfloat16)

        return self.cached(("window_select", k, total, first, rank), make)

    def last_row_weights(self, dtype):
        """[1, 1, 1, 1] per row index j (replicated): 1 for the row holding the prompt's last token, 0 for the others
        (RowSplitMesh.select_row; last step only)."""

        def make(j):
            return self.mesh_split.put_replicated(torch.full((1, 1, 1, 1), float(j == self.last_row)), dtype)

        return [self.cached(("last_row_weight", j, dtype), lambda j=j: make(j)) for j in range(self.rows)]

    def start_positions(self):
        """uint32 [1, 1, 1, 1] on every chip: the step's first position (SparseKVCache.write_at, so the KV write's
        program does not depend on where the step starts)."""
        return self.cached(
            "start_positions",
            lambda: self.mesh_split.put_replicated(
                torch.full((1, 1, 1, 1), self.start, dtype=torch.int32), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
            ),
        )

    def token_mask(self):
        """fp32 [1, chunk, 1] per row: 1 on real tokens, 0 on padding (None when the step has no padding)."""
        if not self.padded:
            return None

        def make():
            m = torch.zeros(self.rows, self.chunk, 1)
            for r in range(self.rows):
                m[r, : self.valid(r)] = 1.0
            return self.mesh_split.put_rows(m, ttnn.float32)

        return self.cached("token_mask", make)

    def close(self):
        for t in self._owned:
            ttnn.deallocate(t)
        self._owned.clear()
        self._cache.clear()


class RowSplitMesh:
    """Per-mesh helpers of the row-split prefill: row weights and row-sharded uploads."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.rows, self.cols = mesh.shape
        self._weights = {}
        self._identity = {}

    def put_rows(self, host, dtype, layout=ttnn.TILE_LAYOUT):
        """host [rows, *local] -> row r's slice on mesh row r (replicated across its columns), local shape kept."""
        assert host.shape[0] == self.rows, f"{host.shape[0]} != {self.rows} rows"
        return ttnn.from_torch(
            host,
            dtype=dtype,
            layout=layout,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=tuple(self.mesh.shape), dims=(0, None)),
        )

    def put_replicated(self, host, dtype, layout=ttnn.TILE_LAYOUT):
        """host tensor -> the same on every chip."""
        return ttnn.from_torch(
            host,
            dtype=dtype,
            layout=layout,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def identity_state(self, heads, dim):
        """fp32 identity recurrent state [1, heads, dim, dim], replicated (kept for the mesh's lifetime, shared by every
        GDN layer of that shape)."""
        key = (heads, dim)
        if key not in self._identity:
            eye = torch.eye(dim, dtype=torch.float32).expand(1, heads, dim, dim).contiguous()
            self._identity[key] = ttnn.from_torch(
                eye,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        return self._identity[key]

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
        at the sequence start). -> (halo [1, 1, L, W]: on row r the last L inputs before its chunk, i.e. row r - 1's tail
        or the carry on row 0; next carry: this step's last row's tail, identical on every row)."""
        gathered = self.gather_rows(tail, dim=1)  # [1, rows, L, W]
        entries = [carry] + [self.entry(gathered, j) for j in range(self.rows - 1)]
        halo = self.pick(entries)
        for e in entries[1:]:
            ttnn.deallocate(e)
        next_carry = self.entry(gathered, self.rows - 1)
        ttnn.deallocate(gathered)
        return halo, next_carry

    def from_row(self, x, r):
        """x [1, 1, ...] (row r's value is the one wanted) -> row r's value on every row."""
        gathered = self.gather_rows(x, dim=1)
        out = self.entry(gathered, r)
        ttnn.deallocate(gathered)
        return out

    def select_row(self, x, weights):
        """As from_row, with the row chosen by device weights (RowSplitStep.last_row_weights) rather than by the slice
        bounds: the same programs whichever row it is. Exact (x * 1 and x * 0, then sums with zeros)."""
        gathered = self.gather_rows(x, dim=1)
        out = None
        for j, w in enumerate(weights):
            e = self.entry(gathered, j)
            term = ttnn.multiply(e, w, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(e)
            if out is None:
                out = term
            else:
                total = ttnn.add(out, term, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ttnn.deallocate(out)
                ttnn.deallocate(term)
                out = total
        ttnn.deallocate(gathered)
        return out

    @staticmethod
    def select_rows(sel, x):
        """sel [.., k, M] one-hot (RowSplitStep.window_select) @ x [.., M, W] -> [.., k, W], exact on bf16."""
        return ttnn.matmul(sel, x, compute_kernel_config=SELECT_COMPUTE, memory_config=ttnn.DRAM_MEMORY_CONFIG)
