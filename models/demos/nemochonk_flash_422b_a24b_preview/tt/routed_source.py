# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Stream the same checkpoint conversion as the CPU replay through the flat expert loader."""

from functools import cached_property

from ..scripts.routed_layout import CHECKPOINT_CONVERSIONS, PAIR_BLOCKS

_SERVING_BLOCKS = {"projected": (0, 0), "half-w1": (3, 0), "full-both": PAIR_BLOCKS["full-both"]}


def trial_source(env):
    """A verified replay or explicit control owns the routed matrices itself."""
    return env.get("M5_MOE_CONVERSION", "plain") != "plain" or any(
        k in env for k in ("M5_MOE_CALIBRATION", "M5_MOE_UP_RESIDUAL", "M5_STORED_REPLAY", "M5_HELD_OUT_STORED_REPLAY")
    )


def serving_conversion(env):
    """Use projected BFP4_B on both stages. Verified replays provide their own weights."""
    trial = trial_source(env)
    mode = env.get("PREFILL_FLASH_ROUTED_CONVERSION", "plain" if trial else "projected")
    if mode == "plain":
        return None
    # Historical correction trials are available to explicit reference tests only.
    if mode != "projected":
        raise ValueError("Flash serving requires one BFP4_B matrix per projection (projected or plain)")
    if trial:
        raise ValueError("A serving conversion cannot be mixed with a trial weight source")
    return mode


class SecondTerm:
    def __init__(self, source, projection):
        self.source = source
        self.projection = projection

    def __getitem__(self, expert):
        # The primary may already be cached while the correction is missing.
        # Populate the pair from the original matrix in either access order.
        self.source.weight(expert, self.projection)
        correction = self.source.converted[1]
        return (correction.delta if self.projection == "w1" else correction.down_delta)[expert]


class RoutedSource:
    """One temporary batch per layer, released as soon as the donor creates its sources."""

    def __init__(self, layer, mode):
        if mode not in _SERVING_BLOCKS or layer["experts"].n != 512:
            raise ValueError("Expected a uniform Flash conversion for 512 routed experts")
        self.layer = layer
        self.mode = mode
        self.cache_key = CHECKPOINT_CONVERSIONS[mode]
        self.k_blocks, self.down_k_blocks = _SERVING_BLOCKS[mode]
        self.per_chip = 32 if self.k_blocks else 0
        self.delta = SecondTerm(self, "w1") if self.k_blocks else None
        self.down_delta = SecondTerm(self, "w2") if self.down_k_blocks else None

    @cached_property
    def converted(self):
        # Warm tensorbins do not require the converter or an eigendecomposition.
        from ..scripts.routed_conversion import checkpoint_experts

        experts, correction = checkpoint_experts(self.layer, self.mode)
        geometry = (
            (0, 0, 0)
            if correction is None
            else (correction.per_chip, correction.k_blocks, getattr(correction, "down_k_blocks", 0))
        )
        if geometry != (self.per_chip, self.k_blocks, self.down_k_blocks):
            raise ValueError("Converted matrices disagree with the routed weight layout")
        return experts, correction

    def weight(self, expert, projection):
        return self.converted[0].weight(expert, projection)

    def release_batch(self):
        if "converted" in vars(self):
            experts, correction = self.converted
            experts.pairs.clear()
            if correction is not None:
                correction.delta.clear()
            if self.down_k_blocks:
                correction.down_delta.clear()
