# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""DistogramHead (AF3 Algorithm 1 Line 17) TTNN module for Mol-1.

Matches upstream ``mol.model.modules.head.DistogramHead`` exactly in FP32 with
``strict=True`` state-dict loading.
"""

from __future__ import annotations

import ttnn
from models.experimental.mol1.modules.common import MolLinear, ensure_mesh_device
from models.tt_dit.layers.module import Module


class TTDistogramHead(Module):
    """Implements upstream ``mol.model.modules.head.DistogramHead``.

    Exact upstream state-dict keys:
      - ``linear.weight`` (``[no_bins, c_z]``)
      - ``linear.bias`` (``[no_bins]``)
    """

    def __init__(
        self,
        c_z: int = 448,
        no_bins: int = 64,
        *,
        mesh_device: ttnn.MeshDevice,
        dtype: ttnn.DataType = ttnn.float32,
        high_precision: bool = True,
    ) -> None:
        super().__init__()
        ensure_mesh_device(mesh_device)
        self.c_z = int(c_z)
        self.no_bins = int(no_bins)
        self.mesh_device = mesh_device
        self.dtype = dtype

        self.linear = MolLinear(
            self.c_z,
            self.no_bins,
            bias=True,
            mesh_device=mesh_device,
            dtype=dtype,
            high_precision=high_precision,
        )

    def forward(self, z: ttnn.Tensor) -> ttnn.Tensor:
        """Compute symmetrized distogram logits ``[*, N, N, no_bins]`` from pair embedding ``z``."""
        rank = len(z.shape)
        if rank < 3:
            raise ValueError(f"TTDistogramHead expects rank >= 3 tensor [*, N, N, c_z], got {tuple(z.shape)}")

        z_in = z
        owns_z_in = False
        if z_in.dtype != self.dtype:
            z_in = ttnn.typecast(z_in, self.dtype)
            owns_z_in = True

        logits = self.linear(z_in)
        if owns_z_in:
            ttnn.deallocate(z_in)

        perm = list(range(rank))
        perm[-3], perm[-2] = perm[-2], perm[-3]
        logits_t = ttnn.permute(logits, tuple(perm), pad_value=0.0)

        out = ttnn.add(logits, logits_t)
        ttnn.deallocate(logits)
        ttnn.deallocate(logits_t)
        return out
