# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""packer_l1_acc and throttle_level are unsupported by the distributed layernorm / rmsnorm ops (#64189, #69137).

The pre/post all-gather factories never forward these two settings to the kernels, so a config that differs only
in one of them builds an identical program. It must therefore reuse the cached program instead of creating a
second program cache entry, and must produce bit-identical output. Settings the factories do consume (here
fp32_dest_acc_en and math_fidelity) must still key the cache.

The cache assertions also run on a mock device (set TT_METAL_MOCK_CLUSTER_DESC_PATH to a Wormhole or Blackhole
cluster descriptor), so no hardware is needed for them. The output checks need a real device.

The one case that cannot run on every backend is the 2D pre-all-gather op (rms_norm, "2d", stage "pre"): its reader
merges the per-core stats with a multicast semaphore atomic, which ttsim does not implement. That case is never
launched. It runs under a NO_DISPATCH graph capture, which builds the op without enqueueing it, and compares what the
capture records of the device op's attributes, the inputs of the default program hash. Two configs whose recorded
attributes are equal share one program cache key, and a consumed setting must make them differ. Its outputs are not
checked here.

The ops run on a single device: the stats tensor produced by the pre-all-gather op is passed straight to
the post-all-gather op, which is the one-device case of the all-gather in between.

Each test exercises exactly one op (stage "pre" or "post"). For "post" the stats are computed once, up front,
with a fixed config, so only the post op's program cache entry can change between the two calls.
"""

import json
import os
from typing import Callable, NamedTuple

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc

pytestmark = pytest.mark.use_module_device

# A mock device (TT_METAL_MOCK_CLUSTER_DESC_PATH) builds and caches programs but does not execute them, so no real
# outputs exist. The program cache assertions hold on a mock device; value checks only run on real hardware.
MOCK_DEVICE = bool(os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"))

H, W = 64, 256
EPS = 1e-5
TILE = 32

# (norm, variant): variant selects the program factory (default / 2D grid / Welford).
CASES = [
    ("layer_norm", "default"),
    ("layer_norm", "welford"),
    ("rms_norm", "default"),
    ("rms_norm", "2d"),
]
CASE_IDS = [f"{norm}-{variant}" for norm, variant in CASES]


@pytest.fixture
def isolate_program_cache(device):
    """Start each test with an empty program cache and clean up after."""
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    yield
    device.disable_and_clear_program_cache()


# (field, value that is the default, value that differs): fields the factories ignore.
IGNORED_FIELDS = [
    ("packer_l1_acc", False, True),
    ("throttle_level", ttnn.ThrottleLevel.NO_THROTTLE, ttnn.ThrottleLevel.LEVEL_1),
]
IGNORED_FIELD_IDS = [field for field, _, _ in IGNORED_FIELDS]


def _config(device, fp32_dest_acc_en=False, math_fidelity=ttnn.MathFidelity.HiFi4, **ignored_fields):
    return ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=math_fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_dest_acc_en,
        **ignored_fields,
    )


def _assert_same_output(first, second, message):
    # A mock device computes no results and the captured 2D pre-all-gather case launches nothing (output is None).
    if not MOCK_DEVICE and first is not None:
        assert torch.equal(first, second), message


class _Runner(NamedTuple):
    """run(compute_kernel_config) executes only the op under test and returns a torch tensor (None if nothing is
    launched); check(output) validates that output against torch; cache_entries() counts the program cache keys the
    runs so far have used."""

    run: Callable
    check: Callable
    cache_entries: Callable[[], int]


def _make_capture_runner(pre_op, tt_input, pre_kwargs):
    """Runner for the 2D pre-all-gather op, which must not be launched on ttsim (see the module docstring).

    Each run builds the op under a NO_DISPATCH graph capture. The capture holds one device-op node whose arguments are
    the op attributes after the op wrapper has cleared the fields it ignores, i.e. what the default program hash is
    computed from, so the number of distinct recorded attribute sets is the number of program cache keys used."""
    keys = set()

    def run(compute_kernel_config):
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
        try:
            pre_op(tt_input, dtype=ttnn.bfloat16, compute_kernel_config=compute_kernel_config, **pre_kwargs)
        finally:
            captured = ttnn.graph.end_graph_capture()
        device_ops = [
            node
            for node in captured
            if node.get("node_type") == "function_start" and "program_factory_type" in node.get("params", {})
        ]
        assert len(device_ops) == 1, f"expected one device op in the capture, got {len(device_ops)}"
        factory = device_ops[0]["params"]["program_factory_type"]
        assert "2D" in factory, f"use_2d_core_grid=True must build the 2D program factory, got {factory}"
        keys.add(json.dumps(device_ops[0]["arguments"]))

    return _Runner(run=run, check=lambda output: None, cache_entries=lambda: len(keys))


def _reference(torch_input, torch_weight, is_rms):
    x = torch_input.float()
    w = torch_weight.float().reshape(-1)
    if is_rms:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w
    return torch.nn.functional.layer_norm(x, (W,), w, None, EPS)


def _make_runner(device, norm, variant, stage):
    """Returns a _Runner for the op under test (Welford stats: sanity check only)."""
    assert stage in ("pre", "post")
    torch.manual_seed(0)
    torch_input = torch.randn((1, 1, H, W), dtype=torch.bfloat16)
    torch_weight = torch.rand((1, 1, 1, W), dtype=torch.bfloat16) + 0.5
    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    tt_weight = ttnn.from_torch(
        torch_weight.reshape(1, 1, W // TILE, TILE),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
    )
    is_rms = norm == "rms_norm"
    pre_op = ttnn.rms_norm_pre_all_gather if is_rms else ttnn.layer_norm_pre_all_gather
    post_op = ttnn.rms_norm_post_all_gather if is_rms else ttnn.layer_norm_post_all_gather

    pre_kwargs, post_kwargs = {}, {}
    if variant == "welford":
        grid = device.compute_with_storage_grid_size()
        core_range_set = ttnn.CoreRangeSet(
            {ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))}
        )
        pre_kwargs["recip_tensor"] = ttnn.create_layer_norm_reciprocals(device, core_range_set, W)
        program_config = ttnn.LayerNormDefaultProgramConfig(use_welford=True)
        pre_kwargs["program_config"] = program_config
        post_kwargs["program_config"] = program_config
    elif variant == "2d":
        pre_kwargs["use_2d_core_grid"] = True
        post_kwargs["use_2d_core_grid"] = True

    def meaningful_stats(stats):
        """Only column 0 of each stats tile is meaningful (the rest is padding). For the classic stats that is
        sum(x^2) in tile 0 and, for layernorm, sum(x) in tile 1. Compare just those columns so undefined padding
        cannot matter."""
        stats = ttnn.to_torch(stats)
        columns = [0] if is_rms else [0, TILE]
        return stats[..., columns]

    if stage == "pre" and variant == "2d":
        return _make_capture_runner(pre_op, tt_input, pre_kwargs)

    if stage == "pre":

        def run(compute_kernel_config):
            stats = pre_op(tt_input, dtype=ttnn.bfloat16, compute_kernel_config=compute_kernel_config, **pre_kwargs)
            return meaningful_stats(stats)

        def check(output):
            if MOCK_DEVICE:
                return
            output = output.float()
            assert torch.isfinite(output).all()
            if variant == "welford":
                # Welford stats are laid out differently (mean/variance): sanity check only.
                assert output.abs().sum() > 0
                return
            x = torch_input.float()
            torch.testing.assert_close(output[..., 0], x.pow(2).sum(-1), rtol=5e-2, atol=1e-1)
            if not is_rms:
                torch.testing.assert_close(output[..., 1], x.sum(-1), rtol=5e-2, atol=1.0)

        return _Runner(run, check, device.num_program_cache_entries)

    # Fixed config, computed once, so the post op is the only thing the two calls differ on. The stats come from the
    # default (1D) pre-all-gather op even for the 2D variant: the 2D pre op merges its partial stats with a multicast
    # semaphore atomic, which ttsim does not implement, and the 2D post op accepts stats from either layout.
    stats_kwargs = {key: value for key, value in pre_kwargs.items() if key != "use_2d_core_grid"}
    tt_stats = pre_op(tt_input, dtype=ttnn.bfloat16, compute_kernel_config=_config(device), **stats_kwargs)

    def run(compute_kernel_config):
        out = post_op(
            tt_input,
            tt_stats,
            epsilon=EPS,
            weight=tt_weight,
            compute_kernel_config=compute_kernel_config,
            **post_kwargs,
        )
        return ttnn.to_torch(out)

    def check(output):
        if MOCK_DEVICE:
            return
        assert_with_pcc(_reference(torch_input, torch_weight, is_rms), output.float(), 0.99)

    return _Runner(run, check, device.num_program_cache_entries)


@pytest.mark.parametrize("fp32_dest_acc_en", [False, True], ids=["fp32_dest_off", "fp32_dest_on"])
@pytest.mark.parametrize("field, default_value, other_value", IGNORED_FIELDS, ids=IGNORED_FIELD_IDS)
@pytest.mark.parametrize("stage", ["pre", "post"])
@pytest.mark.parametrize("norm, variant", CASES, ids=CASE_IDS)
def test_ignored_field_does_not_change_program_cache(
    device, isolate_program_cache, norm, variant, stage, field, default_value, other_value, fp32_dest_acc_en
):
    """Default value then a different value of an ignored field: one cache entry, identical output."""
    runner = _make_runner(device, norm, variant, stage)

    out_default = runner.run(_config(device, fp32_dest_acc_en=fp32_dest_acc_en, **{field: default_value}))
    runner.check(out_default)
    entries = runner.cache_entries()
    assert entries > 0

    out_other = runner.run(_config(device, fp32_dest_acc_en=fp32_dest_acc_en, **{field: other_value}))
    assert runner.cache_entries() == entries, f"{field} must not create a new program cache entry"
    _assert_same_output(out_default, out_other, f"{field} must not change the output")


@pytest.mark.parametrize("field, default_value, other_value", IGNORED_FIELDS, ids=IGNORED_FIELD_IDS)
@pytest.mark.parametrize("stage", ["pre", "post"])
@pytest.mark.parametrize("norm, variant", CASES, ids=CASE_IDS)
def test_ignored_field_non_default_first_does_not_change_program_cache(
    device, isolate_program_cache, norm, variant, stage, field, default_value, other_value
):
    """Reverse order: the cached program was first built from a config with a non-default ignored field."""
    runner = _make_runner(device, norm, variant, stage)

    out_other = runner.run(_config(device, **{field: other_value}))
    runner.check(out_other)
    entries = runner.cache_entries()
    assert entries > 0

    out_default = runner.run(_config(device, **{field: default_value}))
    assert runner.cache_entries() == entries, f"{field} must not create a new program cache entry"
    _assert_same_output(out_other, out_default, f"{field} must not change the output")


@pytest.mark.parametrize(
    "other_config",
    [{"fp32_dest_acc_en": True}, {"math_fidelity": ttnn.MathFidelity.LoFi}],
    ids=["fp32_dest_acc_en", "math_fidelity"],
)
@pytest.mark.parametrize("stage", ["pre", "post"])
@pytest.mark.parametrize("norm, variant", CASES, ids=CASE_IDS)
def test_consumed_compute_config_fields_still_key_the_cache(
    device, isolate_program_cache, norm, variant, stage, other_config
):
    """Control: the hash must still distinguish settings the factories use, so the tests above are not vacuous
    and the helper that clears the ignored fields does not clear more than those. For "post" only the post op runs
    inside the measured calls, so this exercises the post op's own hash."""
    runner = _make_runner(device, norm, variant, stage)

    runner.run(_config(device))
    entries = runner.cache_entries()

    runner.run(_config(device, **other_config))
    assert runner.cache_entries() > entries, f"{other_config} must still create a new cache entry"
