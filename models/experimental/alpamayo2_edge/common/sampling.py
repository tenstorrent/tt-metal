# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CoT sampling of Alpamayo 2 Edge on the host, ported from NVlabs `Alpamayo2Edge.sample_trajectories_from_data`.

The upstream logits processors (no trajectory codes, no text EOS) followed by transformers' temperature and top-p
warpers, in the order `generate` applies them; the tests check them against the official chain's captured output.
"""

import torch

from models.experimental.alpamayo2_edge.common.config import TokenIds

# Upstream `sample_trajectories_from_data` defaults; MAX_NEW_TOKENS is max(256, tokens_per_future_traj) with the
# checkpoint's 128 future tokens.
TEMPERATURE = 0.6
TOP_P = 0.98
MAX_NEW_TOKENS = 256


def process_logits(logits: torch.Tensor, tokens: TokenIds) -> torch.Tensor:
    """Upstream CoT logits processors, then HF's temperature and top-p warpers, on a copy of [B, V] logits.

    Trajectory codes and the text EOS are banned, so the CoT can only end at the anchor.
    """
    scores = logits.clone()
    scores[:, tokens.history_id0 : tokens.history_id0 + tokens.history_vocab] = -torch.inf
    scores[:, tokens.future_id0 : tokens.future_id0 + tokens.future_vocab] = -torch.inf
    if tokens.eos != tokens.future_start:
        scores[:, tokens.eos] = -torch.inf
    scores = scores / TEMPERATURE
    sorted_logits, sorted_indices = torch.sort(scores, descending=False)
    cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
    remove = cumulative_probs <= (1 - TOP_P)
    remove[..., -1:] = 0
    return scores.masked_fill(remove.scatter(1, sorted_indices, remove), -torch.inf)


def sample(logits: torch.Tensor, *, tokens: TokenIds, generator: torch.Generator) -> torch.Tensor:
    """One id per row of the [B, V] raw logits, drawn as the official `generate` draws it."""
    probs = torch.softmax(process_logits(logits, tokens), dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(1)


def find_anchor_offsets(generated: torch.Tensor, anchor: int) -> torch.Tensor:
    """[B, T] generated ids -> [B] index just past each row's first anchor; every row must have one."""
    is_anchor = generated == anchor
    has_anchor = is_anchor.any(dim=1)
    if not has_anchor.all():
        rows = (~has_anchor).nonzero(as_tuple=True)[0].tolist()
        raise ValueError(
            f"No <traj_future_start> token found in generated rows {rows}. "
            "Increase max_new_tokens or check the prompt and checkpoint tokenizer."
        )
    return is_anchor.int().argmax(dim=1) + 1
