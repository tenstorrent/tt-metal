# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""On-device sampler for LLaDA: low-confidence remasking (arXiv 2502.09992) at temperature 0.

Every step predicts a token for each generated position, scores it by its softmax probability, and writes the most
confident prediction among the positions that are still masked. The vocabulary is split over the mesh axis ``mesh_axis``.

Token ids are held in FP32, which is exact below 2^24, so that the whole step is float arithmetic on tiles.
"""

import torch

import ttnn

MASK_TOKEN_ID = 126336


def _fp32_compute_config(device):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )


def _argmax_last_dim(x):
    """Argmax over the last dim as FP32 tiles. ``ttnn.argmax`` is multi-core only for row-major input."""
    index = ttnn.argmax(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), dim=-1, keepdim=True)
    return ttnn.typecast(ttnn.to_layout(index, ttnn.TILE_LAYOUT), ttnn.float32)


def predict_tokens(logits, *, ccl_manager, mesh_axis=1):
    """Most likely token of every row and its softmax probability, over a vocabulary split across ``mesh_axis``.

    Args:
        logits: [1, 1, rows, vocab / devices] tiles per device, BFLOAT16 or FLOAT32.

    Returns:
        (token, probability), each [1, 1, 1, rows] FLOAT32 tiles, equal on every device. Ties go to the lowest id.
    """
    device = logits.device()
    num_shards = device.shape[mesh_axis]
    shard_width = logits.shape[-1]
    compute = _fp32_compute_config(device)

    if logits.dtype != ttnn.float32:
        logits = ttnn.typecast(logits, ttnn.float32)

    # Per shard: the maximum, its local id, and sum(exp(logit - maximum)). One small gather then combines the shards.
    peak = ttnn.max(logits, dim=-1, keepdim=True, compute_kernel_config=compute)
    index = _argmax_last_dim(logits)
    # The maximum's own terms (1.0 each) are summed apart from the tail: added to a running total that already
    # holds them, thousands of tiny terms lose 1e-5 to rounding, enough to swap two close confidences.
    shifted = ttnn.subtract(logits, peak)
    at_peak = ttnn.eq(shifted, 0.0)
    tail = ttnn.where(at_peak, 0.0, ttnn.exp(shifted))
    mass = ttnn.add(
        ttnn.sum(at_peak, dim=-1, keepdim=True, compute_kernel_config=compute),
        ttnn.sum(tail, dim=-1, keepdim=True, compute_kernel_config=compute),
    )
    stats = ttnn.concat([ttnn.transpose(t, -2, -1) for t in (peak, index, mass)], dim=1)
    if num_shards > 1:
        stats = ccl_manager.all_gather_persistent_buffer(stats, dim=1, mesh_axis=mesh_axis)

    rows = stats.shape[-1]

    def stat(shard, i):
        c = 3 * shard + i
        return ttnn.slice(stats, [0, c, 0, 0], [1, c + 1, 1, rows])

    best, token = stat(0, 0), stat(0, 1)
    for shard in range(1, num_shards):
        shard_peak = stat(shard, 0)
        higher = ttnn.gt(shard_peak, best)  # strict: an equal maximum in a later shard has a higher id
        token = ttnn.where(higher, ttnn.add(stat(shard, 1), float(shard * shard_width)), token)
        best = ttnn.where(higher, shard_peak, best)

    total = None
    for shard in range(num_shards):
        part = ttnn.multiply(stat(shard, 2), ttnn.exp(ttnn.subtract(stat(shard, 0), best)))
        total = part if total is None else ttnn.add(total, part)
    return token, ttnn.reciprocal(total)


class LLaDASampler:
    """State and step of the sampler. All state lives on device, so ``step`` can run inside a trace.

    ``block_length`` is data, not part of the program: ``reset`` takes a new one without a retrace. One token is
    written per step (as many steps as generated tokens), which is LLaDA's schedule at ``steps == gen_length``.
    """

    def __init__(self, mesh_device, *, ccl_manager, gen_length=256, mesh_axis=1):
        self.mesh_device = mesh_device
        self.ccl_manager = ccl_manager
        self.gen_length = gen_length
        self.mesh_axis = mesh_axis

        self.positions = self._to_device(torch.arange(gen_length))
        self.tokens = self._to_device(torch.full((gen_length,), MASK_TOKEN_ID))
        self.opens_at = self._to_device(torch.zeros(gen_length))
        self.step_index = self._to_device(torch.zeros(1))

    def _host_tensor(self, values):
        return ttnn.from_torch(
            values.reshape(1, 1, 1, -1).to(torch.float32),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )

    def _to_device(self, values):
        return ttnn.to_device(self._host_tensor(values), self.mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def reset(self, *, block_length):
        """Start a request: every position masked, step 0. Writes from host; call outside a trace."""
        if block_length <= 0 or self.gen_length % block_length:
            raise ValueError(f"block_length {block_length} does not divide gen_length {self.gen_length}")
        # A block of n positions takes n steps, so the block starting at position p opens at step p. Earlier
        # blocks stay open: a position whose prediction was the mask token itself is still masked and competes.
        opens_at = torch.arange(self.gen_length) // block_length * block_length
        ttnn.copy_host_to_device_tensor(self._host_tensor(opens_at), self.opens_at)
        ttnn.copy_host_to_device_tensor(
            self._host_tensor(torch.full((self.gen_length,), MASK_TOKEN_ID)), self.tokens
        )
        ttnn.copy_host_to_device_tensor(self._host_tensor(torch.zeros(1)), self.step_index)

    def step(self, logits):
        """Write one token, given the logits [1, 1, gen_length, vocab / devices] of the generated positions."""
        token, probability = predict_tokens(logits, ccl_manager=self.ccl_manager, mesh_axis=self.mesh_axis)

        masked = ttnn.eq(self.tokens, float(MASK_TOKEN_ID))
        candidate = ttnn.multiply(masked, ttnn.le(self.opens_at, self.step_index))
        confidence = ttnn.where(candidate, probability, -1.0)
        chosen = ttnn.eq(self.positions, _argmax_last_dim(confidence))
        # Without the candidate factor, a step with nothing left to unmask would overwrite position 0.
        write = ttnn.multiply(chosen, candidate)

        ttnn.copy(ttnn.where(write, token, self.tokens), self.tokens)
        ttnn.copy(ttnn.add(self.step_index, 1.0), self.step_index)

    def token_ids(self):
        """Generated ids so far, [1, 1, 1, gen_length] row-major UINT32, as ``ttnn.embedding`` takes them."""
        return ttnn.to_layout(ttnn.typecast(self.tokens, ttnn.uint32), ttnn.ROW_MAJOR_LAYOUT)
