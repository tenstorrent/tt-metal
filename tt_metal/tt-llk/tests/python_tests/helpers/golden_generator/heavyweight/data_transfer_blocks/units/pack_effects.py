# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Packer side-effects applied between Dest and the L1 write.

The packer does more than convert format. Three knobs change the values that
reach L1, in this order:

    Dest -> early convert -> ReLU -> round -> edge mask -> late convert -> L1

The conversion is in two stages and the effects sit between them, so ReLU and
the mask meet an already narrowed datum rather than Dest's.

See `README.md`, "units/pack_effects.py".
"""

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, Sequence, Union

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import PackerReluType, StochasticRounding
from helpers.tile_constants import MAX_FACE_R_DIM

# Datums per row of the edge-mask geometry, each mask is 16 bits wide.
EDGE_MASK_WIDTH = 16

# Number of selectable edge masks the hardware holds.
EDGE_MASK_COUNT = 4


class EdgeMaskMode(IntEnum):
    """What a masked datum becomes.

    An ``IntEnum``, so a raw 0 or 1 still compares and packs correctly.
    """

    # Masked datums are zeroed.
    ZERO = 0
    # Masked datums saturate negative, so they lose a following max-reduce.
    NEG_SATURATE = 1


@dataclass(frozen=True)
class PackEdgeMask:
    """Edge masking at tile edges, as the packer's configuration registers hold it.

    Args:
        masks: up to ``EDGE_MASK_COUNT`` masks of ``EDGE_MASK_WIDTH`` bits, the
            raw register values. Bit *j* covers datum *j* of a 16-datum row.
            Whether a set bit keeps or masks is per-architecture, so the caller
            says which. No safe default: 0xFFFF passes a row through on
            Wormhole/Blackhole and masks it on Quasar.
        select: which mask each 16-datum row uses. The hardware selector is
            2 bits **per row**, never per datum, so a row cannot mix masks.
        mode: :class:`EdgeMaskMode`, zero or negative-saturate.
    """

    masks: Sequence[int]
    select: Union[int, Sequence[int]] = 0
    mode: EdgeMaskMode = EdgeMaskMode.ZERO
    # Rows the selector pattern covers before it repeats, i.e. one tile's
    # worth. The packer reuses EDGE_MASK_SELECT_FACE0..3 for every tile, so a
    # multi-tile buffer applies the same pattern again rather than running off
    # the end of the list. ``None`` means the pattern is the whole list.
    select_period: Optional[int] = None

    def __post_init__(self):
        if not 1 <= len(self.masks) <= EDGE_MASK_COUNT:
            raise ValueError(
                f"expected 1..{EDGE_MASK_COUNT} masks, got {len(self.masks)}"
            )
        if any(not 0 <= m < (1 << EDGE_MASK_WIDTH) for m in self.masks):
            raise ValueError(f"each mask must fit {EDGE_MASK_WIDTH} bits")
        selectors = [self.select] if isinstance(self.select, int) else self.select
        if any(not 0 <= s < len(self.masks) for s in selectors):
            raise ValueError(
                f"each selector must index one of the {len(self.masks)} masks"
            )
        # Raises for anything outside the enum, and normalises a raw int to the
        # member, so the stored value matches the annotation. object.__setattr__
        # because the dataclass is frozen.
        object.__setattr__(self, "mode", EdgeMaskMode(self.mode))

    @classmethod
    def from_face_select_words(
        cls,
        masks: Sequence[int],
        face_select_words: Sequence[int],
        mode: EdgeMaskMode = EdgeMaskMode.ZERO,
    ) -> "PackEdgeMask":
        """Build from Quasar's ``EDGE_MASK_SELECT_FACE0..3`` register words.

        Each word holds a 2-bit selector per row, row 0 in the low bits, which
        is the row-major order this class indexes.
        """
        select = [
            (word >> (2 * row)) & 0x3
            for word in face_select_words
            for row in range(MAX_FACE_R_DIM)
        ]
        # One word per face, so the pattern covers exactly one tile and repeats
        # for the next, which is what the packer does with these registers.
        return cls(
            masks=masks,
            select=select,
            mode=mode,
            select_period=len(face_select_words) * MAX_FACE_R_DIM,
        )

    def keep(self, count: int, *, masked_when_set: bool = False) -> torch.Tensor:
        """Bool tensor, True where datum *i* survives the mask.

        `masked_when_set` is the architecture's polarity: True on Quasar, False on
        Wormhole/Blackhole.
        """
        if count % EDGE_MASK_WIDTH:
            raise ValueError(
                f"{count} datums is not a whole number of {EDGE_MASK_WIDTH}-datum rows"
            )
        rows = count // EDGE_MASK_WIDTH
        if isinstance(self.select, int):
            selectors = [self.select] * rows
        else:
            selectors = list(self.select)
            if self.select_period is None:
                # A hand-built list is taken literally: too short is a mistake,
                # not an invitation to repeat it.
                if len(selectors) < rows:
                    raise ValueError(
                        f"select has {len(selectors)} entries for {rows} rows"
                    )
            elif self.select_period <= 0 or rows % self.select_period:
                raise ValueError(
                    f"select covers {self.select_period} rows, which does not "
                    f"tile {rows} rows evenly"
                )
            else:
                selectors = [selectors[row % self.select_period] for row in range(rows)]
        words = torch.tensor([self.masks[s] for s in selectors[:rows]])
        columns = torch.arange(EDGE_MASK_WIDTH)
        bit_set = ((words[:, None] >> columns) & 1).bool().reshape(-1)
        return ~bit_set if masked_when_set else bit_set

    def apply(
        self, values: torch.Tensor, *, masked_when_set: bool = False
    ) -> torch.Tensor:
        """Replace masked datums with zero, or with negative saturation.

        `values` must be **face-linear flat**: face after face, each face's
        rows contiguous, which is what `helpers.unpack` returns and what every
        other block here passes around. The selectors are built face-major and
        this flattens with ``reshape(-1)``, so a caller handing over a logical
        32x32 tile instead gets masked on the wrong datums, with no error.
        """
        flat = values.reshape(-1)
        keep = self.keep(flat.numel(), masked_when_set=masked_when_set)
        if self.mode == EdgeMaskMode.NEG_SATURATE:
            if not flat.is_floating_point():
                # -inf has no integer encoding, and what the hardware writes
                # for an integer Dest is not modelled here. Nothing programs
                # this mode yet, so say so rather than guess at INT_MIN.
                raise ValueError(
                    f"{EdgeMaskMode.NEG_SATURATE.name} is not modelled for an "
                    f"integer Dest ({flat.dtype}); only {EdgeMaskMode.ZERO.name} is"
                )
            replacement = torch.full_like(flat, float("-inf"))
        else:
            replacement = torch.zeros_like(flat)
        return torch.where(keep, flat, replacement).reshape(values.shape)


#: Formats whose ReLU threshold field is read as fp16 rather than bf16.
#: The 8-bit and sub-8-bit block formats (Fp8, Bfp4a, Bfp2a) belong here too
#: once the harness supports them.
FP16_THRESHOLD_FORMATS = frozenset({DataFormat.Float16, DataFormat.Bfp8})


def _encode_threshold_bits(threshold: float, dest_format: DataFormat) -> int:
    """The 16-bit threshold field as the packer's config register stores it.

    16 bits whatever the pack format, and the branches narrow differently: the
    Float16 family reads it as fp16 and rounds, everything else as bf16 and
    truncates.
    """
    if dest_format in FP16_THRESHOLD_FORMATS:
        return torch.tensor(threshold, dtype=torch.float16).view(torch.uint16).item()
    fp32_bits = struct.unpack(">I", struct.pack(">f", threshold))[0]
    return (fp32_bits >> 16) & 0xFFFF


def _decode_threshold_bits(bits: int, dest_format: DataFormat) -> float:
    """The value those 16 bits represent, the inverse of the encode above."""
    if dest_format in FP16_THRESHOLD_FORMATS:
        return torch.tensor(bits, dtype=torch.uint16).view(torch.float16).item()
    return struct.unpack(">f", struct.pack(">I", (bits & 0xFFFF) << 16))[0]


def _encode_threshold(threshold: float, dest_format: DataFormat) -> float:
    """The threshold as the configuration register actually holds it.

    A ReLU compares against the register, not the float the test asked for, so
    a plain bf16 cast shifts the threshold a full step. Duplicates
    ``PackGolden`` on purpose. See `README.md`, "Why the threshold is encoded
    twice".
    """
    return _decode_threshold_bits(
        _encode_threshold_bits(threshold, dest_format), dest_format
    )


def apply_relu(
    values: torch.Tensor,
    relu_type: PackerReluType,
    threshold: float = 0.0,
    threshold_format: DataFormat = DataFormat.Float16_b,
) -> torch.Tensor:
    """Apply the packer's ReLU to `values`.

    Takes the type and threshold directly rather than the packed 32-bit
    ``relu_config`` word, narrowing to what the register holds first.

    `threshold_format` is what the threshold register's 16 bits are read as,
    which is not always Dest's format: with a 32-bit Dest on Wormhole and
    Blackhole the gasket converts first and the packer reads the **L1**
    format, so that is what ``Pack.dest_to_l1`` passes.
    """
    if relu_type is PackerReluType.NoRelu:
        return values
    if relu_type is PackerReluType.ZeroRelu:
        return torch.relu(values)

    limit = _encode_threshold(threshold, threshold_format)
    if relu_type is PackerReluType.MinThresholdRelu:
        # Below the threshold is flushed, and above it passes through untouched.
        return torch.where(values <= limit, torch.zeros_like(values), values)
    if relu_type is PackerReluType.MaxThresholdRelu:
        return torch.clamp(values, min=0.0, max=limit)
    raise ValueError(f"unknown relu type {relu_type}")


#: Which stage each stochastic-rounding mode randomises, and therefore why the
#: golden cannot follow it. ``No`` is absent: nothing is randomised.
STOCH_RND_EFFECTS = {
    StochasticRounding.Fpu: (
        "the FPU rounds stochastically when it writes Dest, where this golden's "
        "Dest write rounds to nearest"
    ),
    StochasticRounding.Pack: (
        "the packer rounds stochastically on the way to L1, where this golden's "
        "pack rounds to nearest"
    ),
    StochasticRounding.All: (
        "both the FPU's Dest write and the packer's L1 write round "
        "stochastically, where this golden rounds to nearest at each"
    ),
}


def is_deterministic(stoch_rnd: StochasticRounding) -> bool:
    """Whether this golden can reproduce `stoch_rnd` bit-exactly.

    Only ``No``. The rest draw from a device-seeded sequence, so this model can
    only give the round-to-nearest answer. ``Fpu`` counts too.
    """
    return stoch_rnd is StochasticRounding.No


def apply_pack_effects(
    values: torch.Tensor,
    *,
    relu_type: PackerReluType = PackerReluType.NoRelu,
    relu_threshold: float = 0.0,
    threshold_format: DataFormat = DataFormat.Float16_b,
    edge_mask: Optional[PackEdgeMask] = None,
    edge_mask_masked_when_set: bool = False,
) -> torch.Tensor:
    """ReLU then edge masking, in the order the packer applies them.

    See :func:`apply_relu` for why the threshold's format is its own
    parameter, and :meth:`PackEdgeMask.apply` for the layout the mask assumes.
    """
    values = apply_relu(values, relu_type, relu_threshold, threshold_format)
    if edge_mask is not None:
        values = edge_mask.apply(values, masked_when_set=edge_mask_masked_when_set)
    return values
