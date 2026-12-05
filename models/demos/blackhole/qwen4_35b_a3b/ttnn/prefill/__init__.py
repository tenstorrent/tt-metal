# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B6-PREFILL-BUILD1 (SP4 prefill, step 1, stock ops only): component C3 = MoE block + HC / norms + PLE + head hand-in + driver skeleton.

Everything here is NEW files; the decode path is untouched.  One-chip view: the chip holds ALL T tokens of the chunk for its 64 experts (what the
4-chip all-gather delivers) and T/4 tokens for the token-sharded pieces (router, shared expert, HC, PLE).  Modules: ``moe`` (router + shared +
routed experts, S0 = stock moe_compute looped at <= 128 tokens/call, S1U = unified per-expert op behind ``QWEN4_PREFILL_MOE=unified``), ``hc`` (HC read /
write on [1,4,M,2048], stock chain), ``ple_rows`` (host n-gram rows of a chunk, multi-thread, prefetched; numpy only), ``ple`` (device block for M rows + the decode-ring hand-off), ``head`` (last-row -> the decode head), ``driver``
(chunk plan, slot binding, ``prefill_forward``, hand-off checklist, collective hooks; no device import)."""
