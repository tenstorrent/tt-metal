# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic damp-gate projections for GLM-5.4 tests and performance runs.

Used by both weight tiers: tier 1 (tests/glm54_weights.py: all weights random, reduced config) and tier 2 (the
glm_5_4 runner adapter: GLM-5.3 FP8 weights for every shared tensor). The gate formula is A1 (``ops.damp_gate_reference``):

    beta_k = sigmoid(RMSNorm(x_{k-1}; norm_weight) @ proj_weight^T + proj_bias)

Initialization, per loop pass k:

* ``proj_bias`` = logit(GATE_BETA_CENTER[k]): it sets where beta sits (pass 1 ~0.2, pass 2 ~0.9), so performance
  runs see a pass-2 input close to a realistic mix and a realistic MoE load downstream.
* ``proj_weight`` ~ N(0, (GATE_LOGIT_STD / sqrt(hidden))^2): the normed input has unit RMS, so for one token the
  logit's spread over weight draws is GATE_LOGIT_STD; beta then varies per token (pass 1 about 0.11-0.33 at
  +-2 sigma) and a gate that reads the wrong input or drops the weight is visible.
* ``norm_weight`` is a vector of BF16 ones so the distributed RMSNorm implements non-affine normalization.

On 8192 rows of the GLM-5.3 golden trace (vllm-glm53-indexer-kcache-55k), seed 1 gives beta1 2/50/98th
percentiles 0.144 / 0.211 / 0.276 and beta2 0.863 / 0.913 / 0.946. See test_gate_beta_on_glm53_activations.
"""

import math

import torch

# Loop pass -> beta the bias centres the gate on (user, 2026-11-23: beta1 ~0.1-0.3, beta2 ~0.9).
GATE_BETA_CENTER = {1: 0.2, 2: 0.9}
# Logit standard deviation per token on a unit-RMS input: (logit(0.3) - logit(0.1)) / 4, so +-2 sigma around a
# 0.2 centre spans about 0.11..0.33.
GATE_LOGIT_STD = 0.34
# Seed of every GLM-5.4 synthetic weight (layers in tier 1, gates in both tiers); see the module docstring.
GLM54_SYNTHETIC_SEED = 1
# Generator version: bump when the drawn values for a given seed change (cache and provenance identity).
SYNTHETIC_GATES_VERSION = 2


def gate_seed(seed: int, loop_pass: int) -> int:
    """Seed of loop pass ``loop_pass``'s gate, disjoint from the per-layer seeds (seed + 10 * layer + 0..3)."""
    return seed + 100_000 + loop_pass


def synthetic_gate_weights(hidden: int, loop_pass: int, *, seed: int, per_channel: bool = False) -> dict:
    """One loop pass's gate weights ``{"norm_weight", "proj_weight", "proj_bias"}`` in bf16.

    ``per_channel`` gives a [hidden, hidden] Linear (one beta per channel), else [1, hidden] (one beta per token);
    A1a: the width is read from the weight, synthetic runs use the scalar form.
    """
    if loop_pass not in GATE_BETA_CENTER:
        raise ValueError(f"loop pass must be one of {sorted(GATE_BETA_CENTER)}, got {loop_pass}")
    g = torch.Generator().manual_seed(gate_seed(seed, loop_pass))
    width = hidden if per_channel else 1
    center = GATE_BETA_CENTER[loop_pass]
    # Skip the former gain draw to preserve the seeded projections used by performance tests.
    torch.randn(hidden, generator=g)
    proj_weight = torch.randn(width, hidden, generator=g) * (GATE_LOGIT_STD / math.sqrt(hidden))
    proj_bias = torch.full((width,), math.log(center / (1.0 - center)))
    return {
        "norm_weight": torch.ones(hidden, dtype=torch.bfloat16),
        "proj_weight": proj_weight.to(torch.bfloat16),
        "proj_bias": proj_bias.to(torch.bfloat16),
    }


def synthetic_gates(hidden: int, loop_count: int, *, seed: int, per_channel: bool = False) -> list[dict]:
    """Gate weights for loop passes 1..loop_count, the ``gate_weights`` list ``glm54_stack_reference`` takes."""
    return [synthetic_gate_weights(hidden, k, seed=seed, per_channel=per_channel) for k in range(1, loop_count + 1)]


__all__ = [
    "GATE_BETA_CENTER",
    "GATE_LOGIT_STD",
    "GLM54_SYNTHETIC_SEED",
    "SYNTHETIC_GATES_VERSION",
    "gate_seed",
    "synthetic_gate_weights",
    "synthetic_gates",
]
