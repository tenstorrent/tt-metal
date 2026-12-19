// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "internal/template_string.h"

// The id of DFB `name` when the kernel binds it, else 0. The kernels bind some
// DFBs for one geometry or staging mode only, yet build a DataflowBuffer for
// each as a plain local, whose id the compiler folds; the other mode never
// uses it.
template <::internal::TemplateString name>
constexpr uint32_t dfb_id_if_bound() {
    constexpr auto token = dfb::get_token_if_present<name>();
    if constexpr (token == nullptr) {
        return 0;
    } else {
        return *token;
    }
}
