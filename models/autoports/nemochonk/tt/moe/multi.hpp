// SPDX-License-Identifier: Apache-2.0
#pragma once
constexpr uint32_t shared = 0, gate = 1, latent = 2, expert = 3;
constexpr uint32_t role = get_compile_time_arg_val(0);
constexpr uint32_t batch = get_compile_time_arg_val(1);
constexpr uint32_t routers = get_compile_time_arg_val(2);
constexpr bool routed = role == gate || role == expert;
