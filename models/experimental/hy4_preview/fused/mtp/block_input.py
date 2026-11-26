# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MTP layer's block input in the form it takes on the device (goal50/draft/CHANGES.md section 3):

    x = eh_proj(cat(enorm(emb[t]), hnorm(h))) = T[t] + r (h H'^T)
    T[t] = E enorm(emb[t])        a table row of the token (BF16; what the model's IN kernel reads by id)
    H'   = H diag(hnorm.weight)   the hidden half with the norm's weight folded in, eh_proj = (E | H)
    r    = rsqrt(mean(h^2) + eps) the row's scalar

h is the verify pass's final normed hidden: the x the HEAD broadcast to every chip's MoE hub. A chip computes its
1/32 of the output columns from it: 192 columns, K = 6144: three units of fused/projections (the kind of the pre
group's "pool" unit: fed by the broadcast row tiles, the per-row scalar applied in the unit's finishing from the
hub's parameter page).

Built here: the host forms (``table_rows``, ``hidden_weights``, ``host_x``) and ``hidden_program``: the chip's share
as a stand-alone program of fused/projections (rung 1: one chip, x and the scalars from the host). Not built: the
table on the device (the IN kernel on it), the 32 chips' programs in one launch with the hub's x as their input
buffer, the gather of the 32 shares to the root (the MLP half's transport), the scalars from the device.
"""

from __future__ import annotations

import torch

from models.experimental.hy4_preview.fused.mtp import weights as W
from models.experimental.hy4_preview.reference.attention import rms_norm

HIDDEN = 6144
CHIPS = 32
COLUMNS = HIDDEN // CHIPS  # 192 output columns a chip: 6 tiles
EPS = 1e-5
UNIT_CT = 2  # output tiles a unit


class Parts:
    """The layer's four own tensors, split as the device takes them."""

    def __init__(self):
        norms = W.norms()
        (eh,) = W.tensors(["eh_proj.weight"])
        self.enorm, self.hnorm = norms["enorm"].float(), norms["hnorm"].float()
        self.E, self.H = eh[:, :HIDDEN].float(), eh[:, HIDDEN:].float()
        self.Hf = self.H * self.hnorm  # H' [out, in]

    def table_rows(self, embeddings: torch.Tensor) -> torch.Tensor:
        """T rows of tokens whose embedding rows are given [R, 6144] (a row at position 0: pass zeros)."""
        return torch.nn.functional.linear(rms_norm(embeddings.float(), self.enorm, EPS), self.E)

    def hidden_weights(self, chip: int) -> torch.Tensor:
        """The chip's right operand [6144, 192]: its output columns of H'^T."""
        return self.Hf[chip * COLUMNS : (chip + 1) * COLUMNS].t().contiguous()

    @staticmethod
    def scale(hidden: torch.Tensor) -> torch.Tensor:
        """r [R]: the rows' 1 / RMS."""
        return torch.rsqrt(hidden.float().pow(2).mean(-1) + EPS)

    def host_x(self, hidden, embeddings, scale=None) -> torch.Tensor:
        """x [R, 6144] in the device's form: the table row and the hidden half as BF16 values, added in fp32."""
        bf16 = lambda v: v.to(torch.bfloat16).float()
        r = self.scale(hidden) if scale is None else torch.as_tensor(scale).float()
        return bf16(self.table_rows(embeddings)) + bf16(r[:, None] * (hidden.float() @ self.Hf.t()))


def hidden_units(weights: torch.Tensor):
    """The chip's share as units of fused/projections: K = 192 tiles of the broadcast row, UNIT_CT output tiles
    each, the row's scalar in the finishing (FIN_SCALE: the hub's parameter page)."""
    from models.experimental.hy4_preview.fused.projections import layout as L
    from models.experimental.hy4_preview.fused.projections import program as P

    assert tuple(weights.shape) == (HIDDEN, COLUMNS)
    tiles = COLUMNS // L.TILE
    return [
        P.Unit(f"h{n}", weights[:, L.TILE * n : L.TILE * (n + UNIT_CT)], UNIT_CT, fin=L.FIN_SCALE, out_tile=n)
        for n in range(0, tiles, UNIT_CT)
    ]


def hidden_program(device, weights: torch.Tensor, fmt="bfp8", terms=1, **kw):
    """The stand-alone program of one chip's share: input buffer h [8, 6144] (192 row tiles), parameter page the
    rows' scalars, output buffer [8, 192]. ``set_x(h)``, ``set_params(scale=r)``, ``()``, ``read()``."""
    from models.experimental.hy4_preview.fused.projections import layout as L
    from models.experimental.hy4_preview.fused.projections import program as P

    return P.ProjProgram(
        device, hidden_units(weights), x_tiles=HIDDEN // L.TILE, out_tiles=COLUMNS // L.TILE, fmt=fmt, terms=terms, **kw
    )
