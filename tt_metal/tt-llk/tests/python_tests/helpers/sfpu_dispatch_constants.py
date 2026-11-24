# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Fixed scalar dispatch constants, mirrored once from sfpu_operations.h.

These are the numbers a kernel bakes in: clamp's bounds, softplus' linear threshold, the
scalar the integer max/min compares against. Two consumers need each of them, for
different reasons:

  * ``golden_generators.UnarySFPUGolden`` reproduces the value so its result matches what
    the kernel computes.
  * ``sfpu_domains._OP_EDGES`` probes *exactly at* the value, because that is where
    the op's behaviour switches — the knee, the threshold, the comparison tie.

Held separately because two independent copies of one number is a silent-drift bug rather
than duplication: raise the golden's threshold and an edge table that restates it keeps
probing a point that is no longer a threshold, which reads as full coverage while testing
nothing. Neither consumer owns the number, so neither imports it from the other.

This module is the leaf of that dependency: it must not import from golden_generators or
sfpu_domains.
"""

import struct

# exp_with_base(x) = exp(EXP_WITH_BASE_SCALE * x), base e^0.5: EXP_WITH_BASE_SCALE_BF16
# (and its fp32 form for exp_init) in sfpu_operations.h.
EXP_WITH_BASE_SCALE = 0.5

# Comparison ops (UnaryGt/Lt/Ge/Le/Eq/Ne) compare x against this.
UNARY_COMP_THRESHOLD = 0.5

# UnaryMax / UnaryMin compare x against this.
UNARY_MAX_MIN_VALUE = 0.0

# clamp / hardtanh bounds (with offset 0).
CLAMP_MIN = -1.0
CLAMP_MAX = 1.0

# Shrinkage lambdas: the value below which the op returns 0.
SOFTSHRINK_LAMBDA = 0.5
HARDSHRINK_LAMBDA = 0.5

# softplus(x) = log1p(exp(beta*x))/beta, going linear above the threshold.
SOFTPLUS_BETA = 1.0
SOFTPLUS_THRESHOLD = 20.0

# threshold(x): below T the output jumps to V.
THRESHOLD_T = 5.0
THRESHOLD_V = 10.0

# relu_max clamps above at this value; relu_min clamps below at it.
RELU_MAX_THRESHOLD = 5.0
RELU_MIN_THRESHOLD = 5.0

# Negative-side slopes.
PRELU_SLOPE = 0.25
LRELU_NEGATIVE_SLOPE = 0.1

# UnaryMax/MinInt32 and UnaryMax/MinUint32 compare against this scalar.
INT_MAXMIN_SCALAR = 1000

# Unary bitwise and / or / xor (calculate_sfpu_unary_bitwise) combine x with this scalar: high bits
# set, a byte of ones, a byte of zeros and a mixed low byte. Non-negative, like RSUB_INT32_SCALAR:
# the harness stores Int32 in L1 as sign-magnitude, so only non-negative results round-trip.
UNARY_BITWISE_SCALAR = 0x70FF00F5

# rsub_scalar_int32 computes this scalar minus x (non-negative for every non-negative x).
RSUB_INT32_SCALAR = 0x7FFFFFFF

# remainder_uint32 (calculate_remainder_uint32_scalar) divides the unsigned bit pattern by this;
# a non-power-of-two below 2**31 takes the kernel's general branch.
REMAINDER_UINT32_SCALAR = 1000

# softcap(x) = beta * tanh(x / beta); the harness passes beta and 1 / beta.
SOFTCAP_BETA = 5.0

# Compile-time configs of the fused GLU kernels: clamped_silu_glu's DeepSeek-V4 clamp limit,
# situ_glu's Kimi gate / up betas.
CLAMPED_SILU_GLU_LIMIT = 10.0
SITU_GLU_BETA_GATE = 4.0
SITU_GLU_BETA_UP = 25.0

# rand's default interval [RAND_FROM, RAND_FROM + RAND_SCALE] (RAND_FROM_BITS / RAND_SCALE_BITS).
RAND_FROM = 1.0
RAND_SCALE = 2.0

# EMA weights for the Quasar and Wormhole/Blackhole EMA tests, mirrored by kEmaAlphaBits /
# kEmaBetaBits in sfpu_operations_quasar.h. 0.6 is non-dyadic, so the carry product rounds. Beta is
# fp32(1.0f - alpha), as ttnn.ema derives it (ema_program_factory.cpp): 1 ulp below 0.4f.
EMA_ALPHA_BITS = 0x3F19999A  # 0.6f
EMA_BETA_BITS = 0x3ECCCCCC  # 1.0f - 0.6f
EMA_ALPHA = struct.unpack("<f", struct.pack("<I", EMA_ALPHA_BITS))[0]
EMA_BETA = struct.unpack("<f", struct.pack("<I", EMA_BETA_BITS))[0]

# Dropout harness defaults (kDropoutScaleBits / kDropoutSeed); probability is p * INT_MAX.
DROPOUT_SCALE = 2.0
DROPOUT_PROBABILITY_MAX = 0x7FFFFFFF
DROPOUT_SEED = 0xDEADBEEF

# add_rsqrt_scaled multiplies x by this fp32 (about 1/3, not a power of two, so the product rounds) before
# the add: ADD_RSQRT_FUSER_INPUT_SCALE in sfpu_operations_quasar.h.
ADD_RSQRT_INPUT_SCALE_BITS = 0x3EAAAAAB
ADD_RSQRT_INPUT_SCALE = struct.unpack(
    "<f", struct.pack("<I", ADD_RSQRT_INPUT_SCALE_BITS)
)[0]

# csa_index_remap_offset's ROW_OFFSET: CSA_INDEX_REMAP_FUSER_ROW_OFFSET in sfpu_operations_quasar.h. Not a
# multiple of 8, so the output bank moves as well as the row; past 2**15, like the Blackhole test's largest.
CSA_INDEX_REMAP_ROW_OFFSET = 32773
