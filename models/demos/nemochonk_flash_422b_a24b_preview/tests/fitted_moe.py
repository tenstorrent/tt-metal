# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Verify and materialize one Flash MoE at a time for resident and distributed device checks."""

from contextlib import contextmanager

from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_calibration import load_calibrated
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_conversion import checkpoint_experts
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_correction import UpResiduals
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_layout import CHECKPOINT_CONVERSIONS, PAIR_BLOCKS
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import conversion_digest, release_conversion
from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import verify_packing
from models.demos.nemochonk_flash_422b_a24b_preview.tt.moe import FlashMoE
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK

# Fixed trial profile shared by the stage residency check and the isolated F1 runs.
RESIDENT_UP_RESIDUALS = {32: 8, 33: 8, 34: 8, 37: 8, 38: 12, 40: 4, 41: 8, 42: 8}


def resident_conversion(rank, mode, *, calibrated, cached, selection):
    """Validate the resident weight source before allocating either 4x4 stage."""
    if rank not in (0, 1) or selection not in (None, "0"):
        raise ValueError("Expected rank 0 or 1 without per-layer overrides")
    if mode in ("half-w1", *PAIR_BLOCKS):
        if calibrated or cached:
            raise ValueError("A uniform correction requires an uncached checkpoint without calibration")
        return mode
    if mode not in (None, "plain") or rank != 1 or not calibrated:
        raise ValueError("Choose a uniform correction on either stage or the calibrated lower-stage profile")
    return None


def up_residual_count(layer, selection, *, fitted, cached):
    """Resolve the trial once per layer, before any of its prompt offsets are read."""
    if selection == "0":
        return 0
    if not fitted or cached:
        raise ValueError("Up residuals require calibration and an unset PREFILL_TTNN_CACHE")
    if selection == "resident":
        return RESIDENT_UP_RESIDUALS.get(layer, 0)
    if not selection.isdecimal() or not 1 <= int(selection) <= 32:
        raise ValueError("Expected resident or 1..32 corrected local experts")
    return int(selection)


@contextmanager
def converted_moe(
    layer, ref, folder, manifests, count, *, conversion=None, expected_calibration=None, expected_weights=None
):
    """Keep the checkpoint, production cache and all non-routed options unchanged."""
    i = layer.layer
    previous = layer.feed_forward
    if previous.balance_experts or previous.options.routed_bf8 or previous._routed_w:
        raise ValueError("Expected an unused BFP4_B block in the default expert order")
    if conversion is not None:
        if folder is not None or count or expected_calibration is not None:
            raise ValueError("Checkpoint-only trials cannot use calibration or per-layer overrides")
        converted, correction = checkpoint_experts(ref.w[i], conversion)
        count = correction.per_chip if correction is not None else 0
        source = f"conversion={CHECKPOINT_CONVERSIONS[conversion]}"
    else:
        converted, digest = load_calibrated(ref, i, folder, *manifests)
        if expected_calibration is not None and digest != expected_calibration:
            raise ValueError(f"Changed calibration for layer {i}")
        correction = UpResiduals(converted, count) if count else None
        source = f"calibration={digest}"
    try:
        verify_packing(converted)
        candidate = FlashMoE(
            previous.mesh,
            i,
            {**ref.w[i], "experts": converted},
            combine_landing=previous.options.combine_landing,
            pin_two_experts=previous.options.pin_two_experts,
            up_residuals=correction,
        )
        delta = correction.delta if correction is not None else {}
        assert len(delta) == 16 * count and candidate.cache is None
        if expected_weights is not None and conversion_digest(converted, correction) != expected_weights:
            raise ValueError(f"Converted W1, W2 or residual tensors changed at layer {i}")
        layer.feed_forward = candidate
        print(f"Flash mixed L{i} {source} count={count}", flush=True)
        yield correction
    finally:
        # The device owns the packed layer now. Holding all converted matrices in
        # host memory across 18 MoE layers would cost roughly 400 GB per rank.
        release_conversion(converted, correction)


def prepare_trial(runtime, folder, replay, *additional, conversion=None):
    """Materialize the complete F1 profile before isolation, trace capture or D2D."""
    original, trial, weights = replay
    if conversion is not None:
        if (
            conversion not in CHECKPOINT_CONVERSIONS
            or trial.get("routed_conversion") != CHECKPOINT_CONVERSIONS[conversion]
            or any(k in trial for k in ("calibration_sha256", "up_residual_experts", "owner_order"))
            or folder is not None
        ):
            raise ValueError("The runtime and CPU replay must use the same uniform conversion")
    elif "routed_conversion" in trial:
        raise ValueError("A checkpoint-only replay requires its conversion")
    extras = trial.get("up_residual_experts", {})
    for layer in runtime.model.layers:
        if layer.ffn != "moe":
            continue
        i = layer.layer
        with converted_moe(
            layer,
            runtime.ref,
            folder,
            (original, *additional),
            extras.get(str(i), 0),
            conversion=conversion,
            expected_calibration=trial["calibration_sha256"][str(i)] if conversion is None else None,
            expected_weights=weights[i],
        ):
            moe = layer.feed_forward
            moe._weights(moe._block(CHUNK, 1))
            assert len(moe._routed_w) == 1
        label = conversion or "fitted"
        print(f"Flash {label} L{i} routed_sha256={weights[i]}", flush=True)
