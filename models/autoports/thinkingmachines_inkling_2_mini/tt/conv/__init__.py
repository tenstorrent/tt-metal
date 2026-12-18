# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0


def pack(weight):
    return weight.float().view(72, 32, 4).flip(2).transpose(1, 2).contiguous().view(72, 128)
