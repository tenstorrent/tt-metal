// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <internal/dry_run.hpp>

namespace tt::tt_metal {
class MetalEnvImpl;
}  // namespace tt::tt_metal

namespace tt::tt_metal::internal::dry_run {

// internal::dry_run::active (internal/dry_run.hpp) for code that holds the environment: a dry run is on for it and it
// is a mock.
bool active(const MetalEnvImpl& env);

}  // namespace tt::tt_metal::internal::dry_run
