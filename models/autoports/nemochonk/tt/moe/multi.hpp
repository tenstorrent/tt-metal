// SPDX-License-Identifier: Apache-2.0
#pragma once
constexpr uint32_t shared = 0, gate = 1, latent = 2, expert = 3;
constexpr uint32_t role = get_compile_time_arg_val(0);
constexpr uint32_t batch = get_compile_time_arg_val(1);
constexpr uint32_t routers = get_compile_time_arg_val(2);
#if NEMO_MOE_STRIPE
constexpr uint32_t m = batch < 8 ? batch : 8, groups = batch / m;
#ifdef NEMO_MOE_ALIAS_INPUT
constexpr uint32_t activation_offset = 96 * 2048 / (64 * m);
#else
constexpr uint32_t activation_offset = 0;
#endif
static_assert(batch % m == 0 && (role == gate || role == latent));
#endif
constexpr bool routed = role == gate || role == expert;

#ifdef NEMO_GATE_CORRECTION
constexpr uint32_t reader_tiles = role == gate ? 192 : 96;
#else
constexpr uint32_t reader_tiles = 96;
#endif
