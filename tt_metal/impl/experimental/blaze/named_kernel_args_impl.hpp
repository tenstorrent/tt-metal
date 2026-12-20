// SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>

#include <tt-metalium/experimental/blaze/named_kernel_args.hpp>

#include "jit_build/jit_build_settings.hpp"

namespace tt::tt_metal::experimental::blaze {

// Reject a cache hit whose merged per-core or common counts differ, including empty and omitted cores.
void validate_cached_runtime_arg_counts(
    Program& program, const KernelDescriptor& kernel_descriptor, uint32_t kernel_index);

// The RT and CT namespace maps of one MetalContext's kernels, shared between kernels built from the same names. The
// kernels own the maps; the cache only finds a live one.
class NamedArgNamespaceCache {
public:
    NamedArgNamespaceCache();
    ~NamedArgNamespaceCache();
    NamedArgNamespaceCache(const NamedArgNamespaceCache&) = delete;
    NamedArgNamespaceCache& operator=(const NamedArgNamespaceCache&) = delete;

    std::shared_ptr<const NamedRuntimeArgNamespaces> runtime_arg_namespaces(const KernelDescriptor& kernel_descriptor);
    std::shared_ptr<const NamedCTArgNamespaces> ct_arg_namespaces(const KernelDescriptor& kernel_descriptor);

private:
    struct Memos;
    std::unique_ptr<Memos> memos_;
};

}  // namespace tt::tt_metal::experimental::blaze
