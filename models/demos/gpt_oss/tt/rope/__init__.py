# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gpt-oss's prefill RoPE with the KC1 cos / sin reuse (TT_ROPE_KC1=1) as a ttnn.experimental.generic_op (ProgramSpec)
op (op.py), running the rotary_embedding_llama interleaved kernels copied into ./kernels."""

from .op import rotary_embedding_llama_kc1, rotary_embedding_llama_prefill

__all__ = ["rotary_embedding_llama_kc1", "rotary_embedding_llama_prefill"]
