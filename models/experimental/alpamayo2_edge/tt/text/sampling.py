# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The next token drawn on device from a prefill's or decode step's logits, as upstream's chain-of-thought
sampling draws it.

Trajectory codes and end-of-text are masked out, so the chain of thought ends only at the anchor. The token
is drawn from the 32 most likely ones, with temperature and nucleus (top-p) applied to them; upstream draws
from the nucleus of the whole vocabulary, which those 32 cover unless the nucleus is larger. Temperature 0
keeps only the most likely token. Each draw seeds the device's generator from a device seed and then adds
one to it, so the host writes a seed once per prompt and a given seed repeats its tokens, but not upstream's.
A draft's tokens are drawn at once, with the consecutive seeds their decode steps would take.
"""

from collections.abc import Sequence

import torch

import ttnn
from models.experimental.alpamayo2_edge.common.config import TokenIds
from models.experimental.alpamayo2_edge.common.sampling import TEMPERATURE, TOP_P
from models.experimental.alpamayo2_edge.tt.model_config import TILE
from models.experimental.alpamayo2_edge.tt.text.model_config import DECODE_MEMORY_CONFIG, DECODE_ROWS
from models.experimental.alpamayo2_edge.tt.trace import add_in_place, copy_to_device

# The most candidates ttnn.sampling draws from.
TOP_K = 32
# The masked logits row folds into this many rows, so one top-k finds every row's TOP_K candidates at
# once; FOLD_ROWS * TOP_K candidates is a power-of-two count of tiles, as ttnn.sampling takes them.
FOLD_ROWS = TILE


def logits_mask(tokens: TokenIds, vocab: int) -> torch.Tensor:
    """``[vocab]`` additive mask: lowest value on the trajectory codes and end-of-text, else zero."""
    mask = torch.zeros(vocab)
    mask[tokens.history_id0 : tokens.history_id0 + tokens.history_vocab] = -torch.inf
    mask[tokens.future_id0 : tokens.future_id0 + tokens.future_vocab] = -torch.inf
    mask[tokens.eos] = -torch.inf
    return mask


def _row_major(t: torch.Tensor, dtype, device=None) -> ttnn.Tensor:
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


def _host_settings(temperature: float, top_p: float, users: int) -> list[ttnn.Tensor]:
    """``k``, ``p`` and the inverse temperature of ``users`` draws at one setting, on host."""
    greedy = temperature == 0
    return [
        _row_major(torch.full((users,), 1 if greedy else TOP_K, dtype=torch.int32), ttnn.uint32),
        _row_major(torch.full((users,), top_p), ttnn.bfloat16),
        _row_major(torch.full((users,), 1.0 if greedy else 1 / temperature), ttnn.bfloat16),
    ]


class _DrawConstants:
    """Device constants of ``rows`` draws at once from ``[1, 1, rows, vocab]`` logits: one sampling user per
    row, each on its own core."""

    def __init__(self, device, mask: torch.Tensor, rows: int, temperature: float, top_p: float):
        vocab = mask.shape[0]
        self.rows = rows
        self.mask = ttnn.from_torch(
            mask.expand(rows, vocab).reshape(1, 1, rows, vocab).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.fold = vocab // FOLD_ROWS
        offsets = (torch.arange(FOLD_ROWS, dtype=torch.int32) * self.fold)[:, None].expand(FOLD_ROWS, TOP_K)
        self.row_offsets = ttnn.from_torch(
            offsets.repeat(rows, 1)[None, None].contiguous(), dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device
        )
        self.cores = ttnn.num_cores_to_corerangeset(rows, device.compute_with_storage_grid_size(), row_wise=True)
        self.users = _row_major(torch.arange(rows, dtype=torch.int32), ttnn.uint32, device)
        self.settings = [ttnn.to_device(t, device) for t in _host_settings(temperature, top_p, rows)]

    def write_settings(self, temperature: float, top_p: float):
        copy_to_device(_host_settings(temperature, top_p, self.rows), self.settings)


class TtTokenSampler:
    """Draws the next token from a logits row ``[1, 1, 1, vocab]`` row-major into ``token``:
    ``[1, DECODE_ROWS]`` uint32, the token repeated over the rows, as ``embed`` reads it, so the next
    decode step reads it on device. ``temperature`` 0 draws the most likely token.

    The host writes ``seed`` through ``set_seed``, before the first draw of a prompt; each draw then adds
    one to it on device. A decode step passes ``TtDecodePositions.at_anchor``, so the step at the cap takes
    the anchor in place of its draw. ``set_token`` makes a token of the host's own the next step's input.
    Every device input is allocated here, before any trace that reads it is captured.

    With ``draft_tokens``, ``draw_draft`` checks a draft of the chain of thought of up to that many tokens in a
    prefill: it draws after the prompt's last token and after each draft token, ``draft_tokens + 1`` draws.
    """

    def __init__(
        self,
        device,
        tokens: TokenIds,
        vocab: int,
        temperature: float = TEMPERATURE,
        top_p: float = TOP_P,
        draft_tokens: int = 0,
    ):
        assert vocab % (FOLD_ROWS * TILE) == 0, f"{vocab} columns do not fold into {FOLD_ROWS} rows of tiles"
        mask = logits_mask(tokens, vocab)
        self.token = _row_major(torch.zeros(1, DECODE_ROWS, dtype=torch.int32), ttnn.uint32, device)
        self.anchor = tokens.future_start
        self.vocab = vocab
        self.seed = _row_major(torch.zeros(1, dtype=torch.int32), ttnn.uint32, device)
        self.draft_tokens = draft_tokens
        self._settings = self._written_settings = (temperature, top_p)
        self.single_draw = _DrawConstants(device, mask, 1, temperature, top_p)
        self.draft_draws = None
        self.draft_seeds = None
        if draft_tokens:
            self.draft_draws = _DrawConstants(device, mask, draft_tokens + 1, temperature, top_p)
            self.draft_seeds = _row_major(torch.zeros(draft_tokens + 1, dtype=torch.int32), ttnn.uint32, device)

    def set_seed(self, seed: int):
        """Seeds the next draw; a draft's rows take ``seed`` and the seeds after it."""
        ttnn.copy_host_to_device_tensor(_row_major(torch.tensor([seed], dtype=torch.int32), ttnn.uint32), self.seed)
        if self.draft_draws is not None:
            seeds = torch.arange(seed, seed + self.draft_draws.rows, dtype=torch.int32)
            ttnn.copy_host_to_device_tensor(_row_major(seeds, ttnn.uint32), self.draft_seeds)

    def set_greedy(self, greedy: bool):
        """From the next draw on, draws the most likely token, or with the constructor's temperature and top-p;
        writes only a change."""
        settings = (0, self._settings[1]) if greedy else self._settings
        if settings == self._written_settings:
            return
        for draws in (self.single_draw, self.draft_draws):
            if draws is not None:
                draws.write_settings(*settings)
        self._written_settings = settings

    def set_token(self, token: int):
        """Makes ``token`` the next decode step's input."""
        host = _row_major(torch.full((1, DECODE_ROWS), token, dtype=torch.int32), ttnn.uint32)
        ttnn.copy_host_to_device_tensor(host, self.token)

    def __call__(self, logits: ttnn.Tensor, at_anchor: ttnn.Tensor | None = None) -> ttnn.Tensor:
        """Draws from ``logits``, or takes the anchor where ``at_anchor`` (``TtDecodePositions.at_anchor``) is
        set; writes the token to ``token``, advances ``seed`` and returns a copy of the token
        ``[1, DECODE_ROWS]``. Consumes neither input."""
        ids = self._draw(logits, self.single_draw, self.seed)
        ttnn.plus_one(self.seed)
        token = ttnn.repeat(ttnn.reshape(ids, (1, 1)), (1, DECODE_ROWS))
        ttnn.deallocate(ids)
        if at_anchor is not None:
            token = self._anchor_where(at_anchor, token)
        ttnn.copy(token, self.token)
        return token

    def draw_draft(
        self, logits: ttnn.Tensor, row_anchor: ttnn.Tensor, expected: ttnn.Tensor
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Checks a draft against draws from ``logits`` ``[1, 1, draft_tokens + 1, vocab]``: row 0 the logits
        after the prompt, row ``j`` after the draft's first ``j`` tokens. Row ``j`` draws with ``set_seed``'s seed
        plus ``j``, the seed of the decode step that would draw it, or takes the anchor where ``row_anchor`` is
        set. ``expected`` holds the draft, then ids no draw takes. Both are uint32 ``[1, 1, 1, draft_tokens + 1]``
        tiles.

        The draft is kept up to its first token that is not the draw of its row; ``accepted`` counts the kept
        tokens. The draw after them becomes ``token``, and ``seed`` the next draw's, as if each had come from
        its own decode step. Each kept token is the one its decode step would have drawn, so the chain of
        thought is drawn as without a draft. Returns the draws ``[1, draft_tokens + 1]`` and ``accepted``, a
        uint32 ``[1, 1, 1, 1]`` tile. Consumes no input."""
        rows = self.draft_draws.rows
        ids = self._draw(logits, self.draft_draws, self.draft_seeds)
        drawn_rows = ttnn.to_layout(ttnn.reshape(ids, (1, 1, 1, rows)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(ids)
        drawn = ttnn.where(row_anchor, float(self.anchor), drawn_rows)
        ttnn.deallocate(drawn_rows)
        mismatch = ttnn.ne(drawn, expected)
        mismatch_rows = ttnn.to_layout(mismatch, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(mismatch)
        # Ties go to the first index, and ``expected`` holds a mismatch past the draft, so this is the first one.
        first_mismatch = ttnn.argmax(mismatch_rows, dim=-1, keepdim=True)
        ttnn.deallocate(mismatch_rows)
        accepted = ttnn.to_layout(first_mismatch, ttnn.TILE_LAYOUT)
        ttnn.deallocate(first_mismatch)

        next_tile = ttnn.gather(drawn, -1, accepted)
        next_id = ttnn.to_layout(next_tile, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(next_tile)
        token = ttnn.repeat(ttnn.reshape(next_id, (1, 1)), (1, DECODE_ROWS))
        ttnn.deallocate(next_id)
        ttnn.copy(token, self.token)
        ttnn.deallocate(token)
        ttnn.plus_one(self.seed)
        add_in_place(self.seed, accepted)

        drawn_ids = ttnn.to_layout(drawn, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(drawn)
        return ttnn.reshape(drawn_ids, (1, rows)), accepted

    @staticmethod
    def accepted_draft(drawn: list[int], draft: Sequence[int]) -> int:
        """The count of draft tokens ``draw_draft`` keeps, from its draws on the host. The host recounts it to
        know how many decode steps to launch; it must count as ``draw_draft`` does on device."""
        kept = 0
        while kept < len(draft) and drawn[kept] == draft[kept]:
            kept += 1
        return kept

    def _anchor_where(self, at_anchor: ttnn.Tensor, token: ttnn.Tensor) -> ttnn.Tensor:
        """``token`` with the anchor where ``at_anchor`` is set; consumes ``token``. ``where`` takes tiles."""
        drawn = ttnn.to_layout(ttnn.reshape(token, (1, 1, 1, DECODE_ROWS)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(token)
        chosen = ttnn.where(at_anchor, float(self.anchor), drawn)
        ttnn.deallocate(drawn)
        ids = ttnn.to_layout(chosen, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(chosen)
        return ttnn.reshape(ids, (1, DECODE_ROWS))

    def _draw(self, logits: ttnn.Tensor, draws: _DrawConstants, seeds: ttnn.Tensor) -> ttnn.Tensor:
        """One token per logits row, ``draws.rows`` in all: each folded row's top-k, then sampling over all of a
        row's candidates, the user of each row seeded from ``seeds``."""
        rows = draws.rows
        masked = ttnn.add(logits, draws.mask, memory_config=DECODE_MEMORY_CONFIG)
        folded = ttnn.to_layout(
            ttnn.reshape(masked, (1, 1, rows * FOLD_ROWS, draws.fold)),
            ttnn.TILE_LAYOUT,
            memory_config=DECODE_MEMORY_CONFIG,
        )
        ttnn.deallocate(masked)
        values, indices = ttnn.topk(folded, k=TOP_K, dim=-1)
        ttnn.deallocate(folded)
        local = ttnn.typecast(indices, dtype=ttnn.int32)
        ttnn.deallocate(indices)
        ids = ttnn.add(local, draws.row_offsets, dtype=ttnn.int32)
        ttnn.deallocate(local)
        candidates = FOLD_ROWS * TOP_K
        values_rm = ttnn.to_layout(values, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(values)
        flat_values = ttnn.to_layout(ttnn.reshape(values_rm, (1, 1, rows, candidates)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(values_rm)
        flat_ids = ttnn.reshape(ttnn.to_layout(ids, ttnn.ROW_MAJOR_LAYOUT), (1, 1, rows, candidates))
        ttnn.deallocate(ids)
        ttnn.manual_seed(seeds=seeds, user_ids=draws.users, sub_core_grids=draws.cores)
        k, p, inverse_temperature = draws.settings
        token = ttnn.sampling(flat_values, flat_ids, k=k, p=p, temp=inverse_temperature, sub_core_grids=draws.cores)
        ttnn.deallocate(flat_values)
        ttnn.deallocate(flat_ids)
        return token
