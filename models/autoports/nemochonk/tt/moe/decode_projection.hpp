// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifndef NEMO_ROUTED_PRECISION
#define NEMO_ROUTED_PRECISION 0
#endif
// A corrected latent projection reads the exact high and residual
// planes already produced for the gate. Both terms accumulate into
// the same stripe using one copy of the original BF16 weights.
constexpr bool paired_latent = role == latent && (NEMO_ROUTED_PRECISION & 1);
#ifdef NEMO_GATE_CORRECTION
constexpr bool split_projection = role == gate || paired_latent;
#else
constexpr bool split_projection = paired_latent;
#endif
constexpr uint32_t reader_tiles = split_projection ? 192 : 96;
// FP32 in L1 unpacks as TF32 in SrcB with FP32 destination accumulation.
constexpr uint32_t latent_bytes = (NEMO_ROUTED_PRECISION & 2) ? 128 : 64;
