# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""The device side of a LoRA GRPO run: the policy trainer, and the policy head rollouts are sampled with.

Import the module you need, not the package: ``grpo_lora.trainer`` needs ttml, ``grpo_lora.sampler.policy_head``
needs only ttnn, and an inference worker runs the second without the first.
"""
