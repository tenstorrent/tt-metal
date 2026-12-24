// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/discovery/cluster.hpp>

namespace tt::tt_metal {

class MetalEnv;

namespace experimental {

// EXPERIMENTAL: these declarations may change or be removed without notice and carry no stability guarantee.

/// @return The type of the cluster that `env` is bound to. Unlike GetClusterType(), this never reaches the
/// process-default context.
ClusterType get_cluster_type(const MetalEnv& env);

}  // namespace experimental

}  // namespace tt::tt_metal
