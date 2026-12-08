# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Marks tensors for tt-triage to dump. See docs/source/tt-metalium/tools/inspector.rst."""

import ttnn

_inspector = ttnn._ttnn.operations.experimental.inspector

track_tensor = _inspector.track_tensor
untrack_tensor = _inspector.untrack_tensor

__all__ = ["track_tensor", "untrack_tensor"]
