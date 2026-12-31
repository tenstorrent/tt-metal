# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Sampler of the opt-in fast mode: confidence-threshold parallel decoding (Fast-dLLM, arXiv 2505.22618).

Every step writes all open masked positions whose confidence is above the threshold, and always the most confident one,
so the number of steps depends on the text. With a threshold above 1 it makes the reference sampler's choices.
"""

import torch

import ttnn
from models.experimental.llada15.tt.sampler import MASK_TOKEN_ID, LLaDASampler, predict_tokens


class FastSampler(LLaDASampler):
    """The threshold, the block length and the end-token option are data: ``reset`` changes them without a retrace.

    ``end_tokens_last``: a predicted end token is held back while any open position still predicts text (LLaDA,
    arXiv 2502.09992, appendix B.4, gives it confidence 0). Once only end tokens are predicted, the threshold applies to
    them as to any other token, so the tail does not take one step per position.
    """

    def __init__(self, mesh_device, *, end_token_ids, **kwargs):
        super().__init__(mesh_device, **kwargs)
        self._end_token_ids = end_token_ids
        self._compute_config = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        self.positions = self._to_device(torch.arange(self.gen_length))
        self.from_end = self._to_device(self.gen_length - torch.arange(self.gen_length))
        self.threshold = self._to_device(torch.zeros(1))
        self.end_tokens_last = self._to_device(torch.zeros(1))

    def reset(self, *, block_length, threshold, end_tokens_last=False):
        super().reset(block_length=block_length)
        ttnn.copy_host_to_device_tensor(self._host_tensor(torch.tensor([threshold])), self.threshold)
        ttnn.copy_host_to_device_tensor(self._host_tensor(torch.tensor([float(end_tokens_last)])), self.end_tokens_last)

    def _max(self, x):
        return ttnn.max(x, dim=-1, keepdim=True, compute_kernel_config=self._compute_config)

    def _argmax(self, x):
        index = ttnn.argmax(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), dim=-1, keepdim=True)
        return ttnn.typecast(ttnn.to_layout(index, ttnn.TILE_LAYOUT), ttnn.float32)

    def step(self, logits):
        """Write one or more tokens. Once no position is masked, a step changes nothing but the step index."""
        token, probability = predict_tokens(logits, ccl_manager=self.ccl_manager, mesh_axis=self.mesh_axis)

        masked = ttnn.eq(self.tokens, float(MASK_TOKEN_ID))
        # A block opens when everything before it is written. The step index only matters when a prediction is the mask
        # token itself: that position stays masked, and the reference opens the next block all the same.
        first_masked = ttnn.rsub(self._max(ttnn.multiply(masked, self.from_end)), float(self.gen_length))
        candidate = ttnn.multiply(masked, ttnn.le(self.opens_at, ttnn.maximum(first_masked, self.step_index)))

        is_end = ttnn.eq(token, float(self._end_token_ids[0]))
        for end in self._end_token_ids[1:]:
            is_end = ttnn.maximum(is_end, ttnn.eq(token, float(end)))
        held = ttnn.multiply(is_end, self.end_tokens_last)
        text_left = self._max(ttnn.where(held, 0.0, candidate))

        confidence = ttnn.where(candidate, ttnn.where(held, 0.0, probability), -1.0)
        most_confident = ttnn.eq(self.positions, self._argmax(confidence))
        above = ttnn.where(ttnn.multiply(held, text_left), 0.0, ttnn.gt(probability, self.threshold))
        write = ttnn.multiply(candidate, ttnn.maximum(most_confident, above))

        ttnn.copy(ttnn.where(write, token, self.tokens), self.tokens)
        ttnn.copy(ttnn.add(self.step_index, 1.0), self.step_index)
