# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The next token drawn on device from a decode step's logits, as ``host/generation.py`` draws it.

Trajectory codes and end-of-text are masked out. The token is drawn from the 32 most likely ones, with
temperature and nucleus (top-p) applied to them; the host draws from the nucleus of the whole
vocabulary, which those 32 cover unless the nucleus is larger. Temperature 0 keeps only the most likely
token. The device's generator is seeded every step from a seed the host writes, so a given seed repeats
its tokens, but not the host's.
"""

import torch

import ttnn
from models.experimental.alpamayo2_edge.config import PromptConfig
from models.experimental.alpamayo2_edge.host.generation import mask_logits
from models.experimental.alpamayo2_edge.tt.model_config import TILE
from models.experimental.alpamayo2_edge.tt.text.model_config import DECODE_MEMORY_CONFIG, DECODE_ROWS

# The most candidates ttnn.sampling draws from.
TOP_K = 32
# The masked logits row folds into this many rows, so one top-k finds every row's TOP_K candidates at
# once; FOLD_ROWS * TOP_K candidates is a power-of-two count of tiles, as ttnn.sampling takes them.
FOLD_ROWS = TILE


def _row_major(t: torch.Tensor, dtype, device=None) -> ttnn.Tensor:
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)


def _host_settings(temperature: float, top_p: float) -> list[ttnn.Tensor]:
    """``k``, ``p`` and the inverse temperature for one drawing setting, on host."""
    greedy = temperature == 0
    return [
        _row_major(torch.tensor([1 if greedy else TOP_K], dtype=torch.int32), ttnn.uint32),
        _row_major(torch.tensor([top_p]), ttnn.bfloat16),
        _row_major(torch.tensor([1.0 if greedy else 1 / temperature]), ttnn.bfloat16),
    ]


class TtTokenSampler:
    """Draws the next token from a logits row ``[1, 1, 1, vocab]`` row-major into ``token``:
    ``[1, DECODE_ROWS]`` uint32, the token repeated over the rows, as ``embed`` reads it, so the next
    decode step reads it on device.

    Its device inputs are written from the host through ``set_settings`` (before a chain of thought;
    greedy until then), ``set_seed`` (before every step) and ``set_token`` (a token of the host's own);
    every one is allocated here, before any trace that reads it is captured.
    """

    def __init__(self, device, config: PromptConfig, vocab: int):
        self.mask = ttnn.from_torch(
            mask_logits(torch.zeros(vocab), config).reshape(1, 1, 1, vocab),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.token = _row_major(torch.zeros(1, DECODE_ROWS, dtype=torch.int32), ttnn.uint32, device)
        self.seed = _row_major(torch.zeros(1, dtype=torch.int32), ttnn.uint32, device)
        assert vocab % (FOLD_ROWS * TILE) == 0, f"{vocab} columns do not fold into {FOLD_ROWS} rows of tiles"
        self.fold = vocab // FOLD_ROWS
        offsets = (torch.arange(FOLD_ROWS, dtype=torch.int32) * self.fold)[:, None].expand(FOLD_ROWS, TOP_K)
        self.row_offsets = ttnn.from_torch(
            offsets[None, None].contiguous(), dtype=ttnn.int32, layout=ttnn.TILE_LAYOUT, device=device
        )
        # One user: the token's row.
        self.core = ttnn.num_cores_to_corerangeset(1, device.compute_with_storage_grid_size(), row_wise=True)
        self.user = _row_major(torch.zeros(1, dtype=torch.int32), ttnn.uint32, device)
        self.settings = [ttnn.to_device(t, device) for t in _host_settings(0, 1.0)]
        self.current_settings = (0, 1.0)

    def set_settings(self, temperature: float, top_p: float):
        if (temperature, top_p) != self.current_settings:
            for host, device_setting in zip(_host_settings(temperature, top_p), self.settings):
                ttnn.copy_host_to_device_tensor(host, device_setting)
            self.current_settings = (temperature, top_p)

    def set_seed(self, seed: int):
        ttnn.copy_host_to_device_tensor(_row_major(torch.tensor([seed], dtype=torch.int32), ttnn.uint32), self.seed)

    def set_token(self, token: int):
        """Makes ``token`` the next decode step's input."""
        host = _row_major(torch.full((1, DECODE_ROWS), token, dtype=torch.int32), ttnn.uint32)
        ttnn.copy_host_to_device_tensor(host, self.token)

    def __call__(self, logits: ttnn.Tensor) -> ttnn.Tensor:
        """Writes the token to ``token`` and returns a copy ``[1, DECODE_ROWS]``. Does not consume ``logits``."""
        row = ttnn.add(logits, self.mask, memory_config=DECODE_MEMORY_CONFIG)
        ids = self._draw(row)
        ttnn.deallocate(row)
        token = ttnn.repeat(ttnn.reshape(ids, (1, 1)), (1, DECODE_ROWS))
        ttnn.deallocate(ids)
        ttnn.copy(token, self.token)
        return token

    def _draw(self, row):
        """The drawn token ``[1, 1, 1, 1]``: each folded row's top-k, then sampling over all of them."""
        folded = ttnn.to_layout(
            ttnn.reshape(row, (1, 1, FOLD_ROWS, self.fold)), ttnn.TILE_LAYOUT, memory_config=DECODE_MEMORY_CONFIG
        )
        values, indices = ttnn.topk(folded, k=TOP_K, dim=-1)
        ttnn.deallocate(folded)
        local = ttnn.typecast(indices, dtype=ttnn.int32)
        ttnn.deallocate(indices)
        ids = ttnn.add(local, self.row_offsets, dtype=ttnn.int32)
        ttnn.deallocate(local)
        candidates = FOLD_ROWS * TOP_K
        values_rm = ttnn.to_layout(values, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(values)
        flat_values = ttnn.to_layout(ttnn.reshape(values_rm, (1, 1, 1, candidates)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(values_rm)
        flat_ids = ttnn.reshape(ttnn.to_layout(ids, ttnn.ROW_MAJOR_LAYOUT), (1, 1, 1, candidates))
        ttnn.deallocate(ids)
        ttnn.manual_seed(seeds=self.seed, user_ids=self.user, sub_core_grids=self.core)
        k, p, inverse_temperature = self.settings
        token = ttnn.sampling(flat_values, flat_ids, k=k, p=p, temp=inverse_temperature, sub_core_grids=self.core)
        ttnn.deallocate(flat_values)
        ttnn.deallocate(flat_ids)
        return token
