# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free bookkeeping of the vLLM interface of DeepSeek-V4.1-Flash (``tt/generator_vllm.py``): the slot map, the per-slot token history and the
batch building / padding / output scatter helpers. Only ``torch`` is imported here, so ``tests/test_vllm_interface.py`` runs without a device.

Vocabulary
  * *logical slot*: the row of the vLLM TT plugin's persistent batch / state-slot table (0 .. max_num_seqs-1). The plugin hands a new request a free logical slot
    (``empty_slots`` of ``prefill_forward``) and permutes the slots of the running requests between decode steps (``slot_remap`` of ``decode_forward``: row i of the
    new layout reads old slot ``slot_remap[i]``).
  * *physical slot*: the model's user index b (0 .. B-1, B = 4 mesh rows x U users per row; user b lives on mesh row b // U with its pages, rings, compressor state,
    index keys and Engram history). Device state never moves: the permutation is applied to this host table instead (``SlotTable.apply_remap``).
"""

import torch

MESH_ROWS = 4
MAX_USERS_PER_ROW = (
    16  # largest supported build: batch 64 (16 users per mesh row); B=128 (32) is no longer supported by the adapter
)
PAGE_TOKENS = 128
SUPPORTED_BATCHES = (
    4,
    8,
    16,
    32,
    64,
    128,
)  # decode / prefill batch sizes: 4 mesh rows x U users per row, U = 1, 2, 4, 8, 16, 32


def decode_buckets(users_per_row: int, min_batch: int = 16, spec=None):
    """Users-per-row sizes U' (ascending) a decode step may run at: the supported batch sizes B' = 4 U' >= ``min_batch`` (plain decode is flat below 16: 43-44 ms at B = 4 / 8 / 16)
    that are <= the build's U, plus the build's own U. ``spec`` (env DSV41_VLLM_BUCKETS, e.g. "4,8,16,32" = batch sizes) overrides the list. -> [U', ...] (contains ``users_per_row``).
    """
    if spec:
        bs = sorted({int(x) for x in str(spec).split(",") if x.strip()})
    else:
        bs = [b for b in SUPPORTED_BATCHES if b >= min_batch]
    out = sorted(
        {b // MESH_ROWS for b in bs if b % MESH_ROWS == 0 and b // MESH_ROWS < users_per_row} | {users_per_row}
    )
    return out


def pick_bucket(users_needed: int, buckets) -> int:
    """smallest bucket (users per row) >= ``users_needed``."""
    for u in buckets:
        if u >= users_needed:
            return u
    return buckets[-1]


def filler_tokens(n: int, vocab: int = 129280, seed: int = 20260508):
    """Deterministic diverse token ids for the rows of a decode step that hold no request (a constant token routes every filler row to the same experts)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1000, vocab, (n,), generator=g)


def padded_batch(max_num_seqs: int, rows: int = MESH_ROWS) -> int:
    """Model batch for ``max_num_seqs`` requests: a multiple of the mesh rows (users per row = ceil(n / rows)), at most 32 users per row."""
    if max_num_seqs < 1:
        raise ValueError(f"max_num_seqs must be >= 1, got {max_num_seqs}")
    b = -(-max_num_seqs // rows) * rows
    if b // rows > MAX_USERS_PER_ROW:
        raise ValueError(
            f"max_num_seqs {max_num_seqs} needs {b // rows} users per mesh row; at most {MAX_USERS_PER_ROW} (batch 64)"
        )
    return b


def s_pad_bucket(max_len: int, chunk: int | None, policy: str = "bucket") -> int:
    """Padded prompt length (``s_pad_max`` of ``Model.prefill_forward``) of one prefill call. The captured prefill trace is keyed by (chunk, S_pad) and a longer
    S_pad than the one in the process is a teardown + recapture (and can OOM), so S_pad is rounded up to a power-of-two multiple of 1024 tokens (policy
    ``bucket``), is exact (``exact``: ceil to the chunk, the demo's behaviour) or a fixed integer (``DSV41_VLLM_S_PAD=<tokens>``: every prompt is padded to it).
    """
    unit = chunk or PAGE_TOKENS
    if policy == "exact":
        return -(-max_len // unit) * unit
    if policy.isdigit():
        fixed = int(policy)
        if max_len > fixed:
            raise ValueError(f"prompt of {max_len} tokens exceeds DSV41_VLLM_S_PAD={fixed}")
        return -(-fixed // unit) * unit
    if policy != "bucket":
        raise ValueError(f"unknown S_pad policy {policy!r} (bucket | exact | <tokens>)")
    b = 1024
    while b < max_len:
        b *= 2
    return -(-b // unit) * unit


class SlotTable:
    """logical slot -> physical slot map (an injective map of ``n_logical`` plugin slots into ``n_phys`` model users) and the set of occupied physical slots."""

    def __init__(self, n_logical: int, n_phys: int):
        if n_logical > n_phys:
            raise ValueError(f"{n_logical} plugin slots exceed the model batch {n_phys}")
        self.n_logical, self.n_phys = n_logical, n_phys
        self.phys = list(range(n_logical))
        self.live: set[int] = set()  # occupied PHYSICAL slots

    def physical(self, logical: int) -> int:
        return self.phys[logical]

    def dodge(self, logical: int, avoid) -> None:
        """``logical`` is about to get a NEW request: when its model user is one the paged prefix cache reserved for a hit (``avoid``), swap it with a free logical slot whose user is not (free
        logical slots hold no state: the swap is invisible to the plugin). No such slot: unchanged."""
        if not avoid or self.phys[logical] not in avoid:
            return
        for j in range(self.n_logical):
            if j != logical and self.phys[j] not in self.live and self.phys[j] not in avoid:
                self.phys[logical], self.phys[j] = self.phys[j], self.phys[logical]
                return

    def claim(self, logical_slots, avoid=()) -> list[int]:
        """Prefill: the physical slots of the (free) logical slots the plugin assigned to new requests. A slot that is still occupied is a re-prefill of the same
        request (preemption / restart) and is claimed again."""
        out = []
        for s in logical_slots:
            if not 0 <= int(s) < self.n_logical:
                raise ValueError(f"empty slot {s} outside 0..{self.n_logical - 1}")
            if avoid and self.phys[int(s)] not in self.live:
                self.dodge(int(s), avoid)
            out.append(self.phys[int(s)])
        if len(set(out)) != len(out):
            raise ValueError(f"duplicate prefill slots {list(logical_slots)}")
        self.live.update(out)
        return out

    def bind(self, logical: int, phys: int) -> None:
        """A chunk continuation arrives in logical slot ``logical`` (the plugin re-picks the state slot of a partly prefilled request every step) while its model user is
        ``phys``: make the slot map point at ``phys`` (swap with the logical slot that currently maps to it, so the map stays a permutation).
        """
        cur = self.phys[logical]
        if cur == phys:
            return
        j = self.phys.index(phys)
        self.phys[j], self.phys[logical] = cur, phys

    def claim_balanced(self, logical: int, load: dict, users_per_row: int, avoid=(), full_rows=(), ukey=None) -> int:
        """Prefill of a NEW request into logical slot ``logical`` with few prefill slots per mesh row (``DSV41_PREFILL_UP``): swap its model user with that of the free
        logical slot whose mesh row has the fewest users in prefill (``load`` {mesh row: users in prefill}; counted and updated here), so that concurrent prompts spread
        over the mesh rows. Free logical slots hold no state, so the swap is invisible to the plugin. Returns the physical user.
        """
        if not 0 <= logical < self.n_logical:
            raise ValueError(f"empty slot {logical} outside 0..{self.n_logical - 1}")
        self.dodge(logical, avoid)
        free = [
            j
            for j in range(self.n_logical)
            if j == logical or (self.phys[j] not in self.live and self.phys[j] not in avoid)
        ]
        best = min(
            free,
            key=lambda j: (
                self.phys[j] // users_per_row in full_rows,
                ukey(self.phys[j]) if ukey is not None else 0,
                load.get(self.phys[j] // users_per_row, 0),
                self.phys[j] % users_per_row if ukey is not None else 0,
                j != logical,
                j,
            ),
        )
        if best != logical:
            self.phys[logical], self.phys[best] = self.phys[best], self.phys[logical]
        p = self.phys[logical]
        self.live.add(p)
        load[p // users_per_row] = load.get(p // users_per_row, 0) + 1
        return p

    def claim_rowaware(self, logical: int, busy_rows, users_per_row: int, avoid=(), full_rows=()):
        """Prefill of a NEW request with few prefill slots per mesh row (DSV41_PREFILL_ROW_AWARE=1): a free model user of a mesh row WITHOUT an in-progress prompt (``busy_rows``), the row
        with the fewest live users first (decoders spread over the rows, so that every row keeps a free user for the next prompt), then the lowest in-row index, then the user the logical slot
        already maps to. Only free users are candidates: the logical slot's own user is no exception (a continuation of the same prefill call may still be bound to it). The swap is invisible
        to the plugin (free logical slots hold no state). Falls back to a busy row when no clean row has a free user. -> (physical user, True when its row was clean).
        """
        if not 0 <= logical < self.n_logical:
            raise ValueError(f"empty slot {logical} outside 0..{self.n_logical - 1}")
        U = users_per_row
        live_row = {}
        for q in self.live:
            live_row[q // U] = live_row.get(q // U, 0) + 1
        self.dodge(logical, avoid)
        free = [j for j in range(self.n_logical) if self.phys[j] not in self.live and self.phys[j] not in avoid] or [
            j for j in range(self.n_logical) if self.phys[j] not in self.live
        ]
        if (
            not free
        ):  # (cannot happen while the plugin keeps to max_num_seqs): the legacy answer, the user of the logical slot
            p = self.phys[logical]
            self.live.add(p)
            return p, False
        best = min(
            free,
            key=lambda j: (
                self.phys[j] // U
                in full_rows,  # (DSV41_PROTECT_PARTIAL: a row whose prefill slots all hold a prompt in progress is the very last resort)
                self.phys[j] // U in busy_rows,
                live_row.get(self.phys[j] // U, 0),
                self.phys[j] % U,
                j != logical,
                self.phys[j],
            ),
        )
        if best != logical:
            self.phys[logical], self.phys[best] = self.phys[best], self.phys[logical]
        p = self.phys[logical]
        self.live.add(p)
        return p, (p // U) not in busy_rows

    def claim_packed(self, logical: int, load: dict, users_per_row: int, avoid=(), full_rows=()) -> int:
        """Prefill of a NEW request with decode buckets: like ``claim_balanced`` (concurrent prompts spread over the mesh rows: ``load`` {mesh row: users in prefill}) but among the rows
        of equal prefill load the free model user with the LOWEST in-row index u is taken (then the row with the fewest live users), so that the live set stays inside the smallest
        decode bucket (a step runs the users u < U' of every row). Free logical slots hold no state: the swap is invisible to the plugin.
        """
        if not 0 <= logical < self.n_logical:
            raise ValueError(f"empty slot {logical} outside 0..{self.n_logical - 1}")
        U = users_per_row
        live_row = {}
        for q in self.live:
            live_row[q // U] = live_row.get(q // U, 0) + 1
        self.dodge(logical, avoid)
        free = [
            j
            for j in range(self.n_logical)
            if j == logical or (self.phys[j] not in self.live and self.phys[j] not in avoid)
        ]
        best = min(
            free,
            key=lambda j: (
                self.phys[j] // U in full_rows,
                load.get(self.phys[j] // U, 0),
                self.phys[j] % U,
                live_row.get(self.phys[j] // U, 0),
                j != logical,
                self.phys[j],
            ),
        )
        if best != logical:
            self.phys[logical], self.phys[best] = self.phys[best], self.phys[logical]
        p = self.phys[logical]
        self.live.add(p)
        load[p // U] = load.get(p // U, 0) + 1
        return p

    def claim_least_context(
        self,
        logical: int,
        ctx: dict,
        users_per_row: int,
        avoid=(),
        full_rows=(),
        new_len: int = 0,
        fit: bool = False,
        row_free: dict | None = None,
        hold_users=(),
        ukey=None,
    ) -> int:
        """Prefill of a NEW request (pone, DSV41_PONE_PLACEMENT=ctx; audit-base's PLACEMENT rule 12-03): the free model user of the mesh row with the SMALLEST
        total live context (``ctx`` {physical user: tokens it holds or will hold}; a decode round runs at the busiest row: every row's users scan their whole
        context and the rows meet at each layer's CCL), among rows with a free user; ties: fewer live users, then the lower row, then the logical slot's own
        user, then the lowest user. ``fit`` (DSV41_PONE_PLACEMENT=fit): the row whose choice gives the smallest busiest row after the admission, ties to
        the HEAVIEST such row (best fit: a short prompt pairs with a long decoder and the light rows keep their free users for the next long prompt).
        ``row_free`` {mesh row: free APC pages} (coordinator 12-04, apc's B=16 replay: 203 / 350 claims saw no live context and the lowest-row tie
        sent every warm-up request to row 0): rows tied on the lead key go to the row with the MOST free APC pages (fewest resident blocks), then
        the fewer live users, then the lower row. ``hold_users`` (coordinator 12-04 (c), apc's "ctxhome"): users whose request finished a few seconds
        ago (that conversation's next turn hits only on their row without a cross-row copy): a new request without a hit takes one of them
        only when no other free user is left. The new user enters ``ctx`` with ``new_len`` (a later new prompt of the same call sees it).
        Free logical slots hold no state: the swap is invisible to the plugin. ``ukey`` (physical user -> sort key, after the held users): the
        decode bucket the admission leaves (``bucket_after``), so that a smaller load-based trace keeps covering the live users; with it, a row's lower
        in-row index wins over the logical slot's own user (a straggler at a high index would pin the bigger trace later). Returns the physical user.
        """
        if not 0 <= logical < self.n_logical:
            raise ValueError(f"empty slot {logical} outside 0..{self.n_logical - 1}")
        U = users_per_row
        row_ctx, live_row = {}, {}
        for q in self.live:
            row_ctx[q // U] = row_ctx.get(q // U, 0) + int(ctx.get(q, 0))
            live_row[q // U] = live_row.get(q // U, 0) + 1
        self.dodge(logical, avoid)
        free = [
            j
            for j in range(self.n_logical)
            if j == logical or (self.phys[j] not in self.live and self.phys[j] not in avoid)
        ]
        n_rows = -(-self.n_phys // U)

        def after(r):  # the busiest row once the new prompt sits on row r
            return max([row_ctx.get(x, 0) for x in range(n_rows) if x != r] + [row_ctx.get(r, 0) + int(new_len)])

        def key(j):
            r = self.phys[j] // U
            lead = (after(r), -row_ctx.get(r, 0)) if fit else (row_ctx.get(r, 0),)
            free_ = -int(row_free.get(r, 0)) if row_free else 0
            uk, ui = (ukey(self.phys[j]), self.phys[j] % U) if ukey is not None else (0, 0)
            return (
                r in full_rows,
                self.phys[j] in hold_users,
                uk,
                *lead,
                free_,
                live_row.get(r, 0),
                r,
                ui,
                j != logical,
                self.phys[j],
            )

        best = min(free, key=key)
        if best != logical:
            self.phys[logical], self.phys[best] = self.phys[best], self.phys[logical]
        p = self.phys[logical]
        self.live.add(p)
        ctx[p] = int(new_len)
        return p

    def bucket_after(self, users_per_row: int, buckets, extra=()):
        """physical user -> the decode bucket (users per mesh row, ``pick_bucket`` over ``buckets``) the live set needs once that user is
        admitted too: the placement key of the load-based traces (DSV41_QW292_PLACE)."""
        need = self.users_needed(users_per_row, extra)
        return lambda p: pick_bucket(max(need, p % users_per_row + 1), buckets)

    def users_needed(self, users_per_row: int, extra=()) -> int:
        """1 + the highest in-row index of the live users (and ``extra`` physical users, e.g. parked ones): the decode bucket must cover them. 1 when nothing is live."""
        U = users_per_row
        return 1 + max([p % U for p in set(self.live) | set(extra)], default=0)

    def release(self, logical: int) -> int | None:
        """The request in logical slot ``logical`` finished / was preempted: free its physical slot. Returns it (None when the slot held no request)."""
        if not 0 <= logical < self.n_logical:
            return None
        p = self.phys[logical]
        if p not in self.live:
            return None
        self.live.discard(p)
        return p

    def apply_remap(self, remap) -> None:
        """Decode: new logical slot i holds what old logical slot ``remap[i]`` held. ``remap`` must be a permutation of 0..n_logical-1 (the plugin's contract)."""
        remap = [int(x) for x in (remap.tolist() if hasattr(remap, "tolist") else remap)]
        if sorted(remap) != list(range(self.n_logical)):
            raise ValueError(f"slot_remap is not a permutation of 0..{self.n_logical - 1}: {remap}")
        self.phys = [self.phys[r] for r in remap]


class TokenBook:
    """Token history per PHYSICAL slot: the prompt plus every token fed to the model. Needed to re-prefill a live user (``context``), nothing else reads it."""

    def __init__(self, n_phys: int, capacity: int):
        self.tok = torch.zeros(n_phys, capacity, dtype=torch.int32)
        self.n = torch.zeros(n_phys, dtype=torch.long)  # tokens whose KV the model holds

    def set_prompt(self, p: int, tokens: torch.Tensor) -> None:
        n = int(tokens.numel())
        if n > self.tok.shape[1]:
            raise ValueError(f"prompt of {n} tokens exceeds the history capacity {self.tok.shape[1]}")
        self.tok[p, :n] = tokens.to(torch.int32)
        self.n[p] = n

    def note_fed(self, p: int, pos: int, token: int) -> None:
        """The decode step fed ``token`` at position ``pos`` of slot p."""
        if pos >= self.tok.shape[1]:
            raise ValueError(f"position {pos} exceeds the history capacity {self.tok.shape[1]}")
        self.tok[p, pos] = int(token)
        self.n[p] = pos + 1

    def context(self, p: int) -> torch.Tensor:
        return self.tok[p, : int(self.n[p])].long()

    def clear(self, p: int) -> None:
        self.n[p] = 0


class PrefillTracker:
    """Users whose prompt is being prefilled in chunks (or just finished and not yet decoding), by physical slot: {phys: (end position, prompt tokens [:end])}.
    The plugin gives a chunk continuation no stable id (its state slot is re-picked every step), so a continuation is recognised by its token prefix. While such a user
    is not part of a decode step the decode loop feeds it the PARKED position ``end`` (a position nothing of its prompt state lives at) instead of token 0 at position 0
    (position 0 would overwrite its ring row 0, its first latent and its Engram history of the first token)."""

    def __init__(self):
        self.users: dict[int, tuple[int, torch.Tensor]] = {}
        self.reported: dict[
            int, int
        ] = (
            {}
        )  # piece lag (DSV41_PIECE_LAG): the end vLLM believes the user has reached, when the model computed less (an unaligned / image-cut piece end)

    def update(self, p: int, end: int, tokens: torch.Tensor, reported: int | None = None) -> None:
        self.users[p] = (int(end), tokens[: int(end)].clone().reshape(-1).long())
        self.reported[p] = int(end if reported is None else reported)

    def bump(self, p: int, reported: int) -> None:
        """a piece of user ``p`` was skipped (nothing to compute before its cut): vLLM's next piece starts at ``reported``"""
        if p in self.users:
            self.reported[p] = int(reported)

    def find(self, start: int, prefix: torch.Tensor, exclude=(), lag: bool = False, ahead: bool = False):
        """physical slot of the in-progress user whose processed prefix is exactly ``prefix`` (``start`` tokens), else None. ``exclude``: slots already taken by another row of the same call
        (two prompts that share their first ``start`` tokens have identical carried state, each continuation must get its own). ``lag``: also a user whose model-side end is below ``start``
        (its last piece was cut back to a chunk boundary: ``reported`` end == ``start``) and whose computed prefix matches ``prefix[:end]``: the caller resumes at ``users[p][0]``.
        """
        prefix = prefix.reshape(-1).long()
        for p, (end, toks) in tuple(self.users.items()):
            if p not in exclude and end == start and toks.numel() == start and torch.equal(toks, prefix):
                return p
        if (
            ahead
        ):  # (DSV41_PROTECT_PARTIAL) the model computed one chunk MORE than vLLM's piece (a prefix hit whose piece was shorter than a chunk): vLLM's next piece starts at ``reported`` < end
            for p, (end, toks) in tuple(self.users.items()):
                if (
                    p not in exclude
                    and self.reported.get(p, end) == start < end
                    and toks.numel() == end
                    and prefix.numel() >= start
                    and torch.equal(toks[:start], prefix[:start])
                ):
                    return p
        if lag:
            for p, (end, toks) in self.users.items():
                if (
                    p not in exclude
                    and end < start == self.reported.get(p, end)
                    and toks.numel() == end
                    and torch.equal(toks, prefix[:end])
                ):
                    return p
        return None

    def drop(self, p: int) -> None:
        self.users.pop(p, None)
        self.reported.pop(p, None)

    def parked(self) -> dict[int, int]:
        return {p: end for p, (end, _) in self.users.items()}


def build_prefill_batch(B, phys_new, tokens, prompt_lens, live_context=None):
    """-> (tokens_B [B, L] int64, lens_B [B] int64, active_B [B] bool, index_of {physical slot: row in ``tokens``}).

    ``tokens`` [N, L] right padded prompts of the new requests, ``phys_new`` their physical slots, ``prompt_lens`` their lengths. ``live_context`` {physical slot:
    1-D token tensor}: users that are re-prefilled from their history instead of being left alone (``active`` stays True for them too). Rows of users that are not
    prefilled hold token 0 and length 0."""
    N = tokens.shape[0]
    lens = [int(x) for x in (prompt_lens.tolist() if hasattr(prompt_lens, "tolist") else prompt_lens)]
    if len(lens) != N or len(phys_new) != N:
        raise ValueError(f"{N} prompts, {len(lens)} lengths, {len(phys_new)} slots")
    ctx = live_context or {}
    L = max([max(lens, default=0)] + [int(c.numel()) for c in ctx.values()])
    toks = torch.zeros(B, L, dtype=torch.long)
    lens_b = torch.zeros(B, dtype=torch.long)
    act = torch.zeros(B, dtype=torch.bool)
    index_of = {}
    for i, p in enumerate(phys_new):
        if lens[i] < 1 or lens[i] > tokens.shape[1]:
            raise ValueError(f"prompt length {lens[i]} outside 1..{tokens.shape[1]}")
        toks[p, : lens[i]] = tokens[i, : lens[i]].long()
        lens_b[p], act[p] = lens[i], True
        index_of[p] = i
    for p, c in ctx.items():
        if p in index_of:
            continue
        toks[p, : c.numel()] = c.long()
        lens_b[p], act[p] = int(c.numel()), True
    return toks, lens_b, act, index_of


def build_decode_inputs(B, slots: SlotTable, tokens, start_pos, parked=None):
    """Plugin decode inputs (row i = logical slot i; ``start_pos`` -1 = padding row) -> model inputs.
    -> (tok_B [B] int64, pos_B [B] int64, rows [(logical row, physical slot, position)]). Unused physical slots feed token 0 at position 0, except the PARKED ones
    ({physical slot: position}, users that are being prefilled in chunks and are not decoding yet): token 0 at their parked position.
    """
    tok = tokens.reshape(-1).long()
    pos = start_pos.reshape(-1).long()
    if tok.numel() != pos.numel():
        raise ValueError(f"{tok.numel()} tokens vs {pos.numel()} positions")
    if tok.numel() > slots.n_logical:
        raise ValueError(f"decode batch of {tok.numel()} rows exceeds the {slots.n_logical} plugin slots")
    tok_b = torch.zeros(B, dtype=torch.long)
    pos_b = torch.zeros(B, dtype=torch.long)
    rows = []
    for i in range(tok.numel()):
        if int(pos[i]) < 0:
            continue
        p = slots.physical(i)
        tok_b[p], pos_b[p] = tok[i], pos[i]
        rows.append((i, p, int(pos[i])))
    taken = {p for _, p, _ in rows}
    for p, pp in (parked or {}).items():
        if p not in taken:
            pos_b[p] = int(pp)
    return tok_b, pos_b, rows


def build_decode_inputs_bucket(U, Ub, slots: SlotTable, tokens, start_pos, parked=None, filler=None, rows_n=MESH_ROWS):
    """Decode inputs of a step at ``Ub`` users per mesh row (batch ``rows_n * Ub``) out of a model built for ``U``: bucket row i = r * Ub + u is model user r * U + u.
    -> (tok [rows_n * Ub], pos [rows_n * Ub], rows [(logical row, bucket row, position)], phys [rows_n * Ub] model user of every bucket row).
    Every live user must satisfy u < Ub (the adapter picks the bucket with ``SlotTable.users_needed``). Rows without a request feed a deterministic diverse token (``filler``,
    indexed by model user) at position 0; parked users (prefill in progress) feed token 0 at their parked position."""
    tok = tokens.reshape(-1).long()
    pos = start_pos.reshape(-1).long()
    if tok.numel() != pos.numel():
        raise ValueError(f"{tok.numel()} tokens vs {pos.numel()} positions")
    if tok.numel() > slots.n_logical:
        raise ValueError(f"decode batch of {tok.numel()} rows exceeds the {slots.n_logical} plugin slots")
    n = rows_n * Ub
    phys = torch.tensor([(i // Ub) * U + i % Ub for i in range(n)], dtype=torch.long)
    row_of = {int(p): i for i, p in enumerate(phys.tolist())}
    tok_b = torch.zeros(n, dtype=torch.long) if filler is None else filler[phys].clone().long()
    pos_b = torch.zeros(n, dtype=torch.long)
    rows = []
    for i in range(tok.numel()):
        if int(pos[i]) < 0:
            continue
        p = slots.physical(i)
        if p not in row_of:
            raise ValueError(f"user {p} (in-row index {p % U}) is outside the decode bucket of {Ub} users per row")
        r = row_of[p]
        tok_b[r], pos_b[r] = tok[i], pos[i]
        rows.append((i, r, int(pos[i])))
    taken = {r for _, r, _ in rows}
    for p, pp in (parked or {}).items():
        r = row_of.get(int(p))
        if r is not None and r not in taken:
            tok_b[r], pos_b[r] = 0, int(pp)
    return tok_b, pos_b, rows, phys


def scatter_rows(values, rows, width, fill=0):
    """values [B, ...] indexed by physical slot -> [width, ...] in plugin row order (padding rows = ``fill``)."""
    out = torch.full((width, *values.shape[1:]), fill, dtype=values.dtype)
    for i, p, _ in rows:
        out[i] = values[p]
    return out


def _col(x, rows):
    if x is None:
        return None
    v = x.reshape(-1).tolist() if isinstance(x, torch.Tensor) else (list(x) if isinstance(x, (list, tuple)) else [x])
    return v if rows is None else [v[i] for i in rows if i < len(v)]


def sampling_wants_greedy(sampling_params, rows=None) -> bool:
    """True when every (selected) row of the device-sampling params is greedy (temperature 0, or top_k 1). The model samples greedily on the device only."""
    t, k = _col(getattr(sampling_params, "temperature", None), rows), _col(
        getattr(sampling_params, "top_k", None), rows
    )
    if t is None:
        return True
    k = k if k is not None else [0] * len(t)
    return all(float(ti) == 0.0 or int(ki) == 1 for ti, ki in zip(t, k))


def wants_logprobs(sampling_params, rows=None) -> bool:
    e = _col(getattr(sampling_params, "enable_log_probs", None), rows)
    return bool(e) and any(bool(x) for x in e)


# ---- per-row sampling parameters of the plugin's device-sampling params; the host draw of a sampled request's FIRST token (the prefill's) over its full logits row ------------------------------------------------
def row_sampling(sampling_params, n):
    """Per plugin row (temperature, top_k, top_p, seed) of the device-sampling params; a missing field = greedy / no truncation."""
    t = _col(getattr(sampling_params, "temperature", None), None) or [0.0] * n
    k = _col(getattr(sampling_params, "top_k", None), None) or [-1] * n
    p = _col(getattr(sampling_params, "top_p", None), None) or [1.0] * n
    sd = _col(getattr(sampling_params, "seed", None), None) or [None] * n
    pad = lambda x, v: (list(x) + [v] * n)[:n]
    return pad(t, 0.0), pad(k, -1), pad(p, 1.0), pad(sd, None)


def row_is_greedy(temperature, top_k) -> bool:
    return float(temperature) == 0.0 or int(top_k) == 1


def sample_from_candidates(vals, ids, temperature, top_k=-1, top_p=1.0, gen=None):
    """One token from candidate logits ``vals`` [C] (token ids ``ids`` [C], any order): temperature, top-k (> 0), top-p (< 1; the smallest prefix of the sorted candidates whose mass reaches
    top_p, at least one token), renormalise, multinomial draw. The candidates are a superset of the global top-C of the vocabulary: the dropped tail is the approximation.
    """
    order = torch.argsort(vals.float(), descending=True)
    v, i = vals.float()[order], ids[order]
    if top_k is not None and int(top_k) > 0:
        v, i = v[: int(top_k)], i[: int(top_k)]
    pr = torch.softmax(v / float(temperature), dim=0)
    if top_p is not None and float(top_p) < 1.0:
        keep = (pr.cumsum(0) - pr) < float(
            top_p
        )  # a token stays while the mass BEFORE it is below top_p: the token that crosses top_p stays
        pr = pr * keep
        pr = pr / pr.sum()
    j = int(torch.multinomial(pr, 1, generator=gen))
    return int(i[j])


def sample_from_logits(logits, temperature, top_k=-1, top_p=1.0, gen=None):
    """Same over the FULL vocabulary row (the prefill's first token, reference of the candidate path)."""
    ids = torch.arange(logits.numel())
    return sample_from_candidates(logits.reshape(-1), ids, temperature, top_k, top_p, gen)
