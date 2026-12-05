// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_ones has no compute kernel: per op_design.md it is a writer-only creation op (reads no
// tensor, performs no arithmetic). This file is intentionally NOT referenced by the
// program descriptor; it exists only so the op directory has the standard layout.
