// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// dnij ack-bridge CPU test stub (DS41F-0183): tt-logger's log_* as no-ops (only teardown warnings use them).
#pragma once
#define log_warning(...) ((void)0)
#define log_error(...) ((void)0)
