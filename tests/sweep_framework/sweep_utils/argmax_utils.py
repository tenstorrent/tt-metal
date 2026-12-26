# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch


def check_argmax_indices(golden_indices, actual_indices):
    """Compare argmax index tensors exactly.

    argmax returns integer positions, so PCC is not a valid check: shifting a
    fraction of the indices by one still scores above 0.999 on typical shapes.
    """
    if tuple(golden_indices.shape) != tuple(actual_indices.shape):
        return (
            False,
            f"shape mismatch: golden {list(golden_indices.shape)} vs actual {list(actual_indices.shape)}",
        )
    golden = golden_indices.to(torch.int64)
    actual = actual_indices.to(torch.int64)
    mismatches = int((golden != actual).sum().item())
    if mismatches:
        return False, f"{mismatches} argmax indices differ from torch golden"
    return True, "argmax indices match torch golden exactly"
