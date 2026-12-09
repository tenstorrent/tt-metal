# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of aten_batch_norm: a compact subset of the golden suite's 27 hand-pinned LOOSE_CASES
(eval/golden_tests/aten_batch_norm/feature_spec.py; INPUTS is empty there), run every round through the suite's
``aten_batch_norm_op`` fixture and checked with the golden suite's own reference and tolerances.

Every value of every SUPPORTED axis appears in at least one case (values combined freely, never their product):

| axis        | value          | case(s)                                                  |
|-------------|----------------|----------------------------------------------------------|
| mode        | eval           | resnet50_*_b16, unet_aligned, r2plus1d_bn3d, bnneck_bn1d |
| mode        | train          | train_resnet50_layer1, train_mixed, mlp_train_batch4     |
| mode        | train_no_stats | cyclegan_instance_norm, mlp_train_aligned                |
| dtype       | bfloat16       | resnet50_*_b16, train_resnet50_layer1, bnneck_bn1d       |
| dtype       | float32        | weight_only, pointnet_bn1d, mlp_train_batch4             |
| param_dtype | bfloat16       | resnet50_*_b16, seq_train_bn1d                           |
| param_dtype | float32        | weight_only, bias_only, train_mixed                      |
| param_dtype | none           | cyclegan_instance_norm                                   |
| layout      | TILE           | every case                                               |
| affine      | weight_bias    | resnet50_*_b16                                           |
| affine      | weight         | weight_only                                              |
| affine      | bias           | bias_only                                                |
| affine      | none           | inception_affine_none, cyclegan_instance_norm            |
| channel_dim | outer          | resnet50_*_b16, r2plus1d_bn3d (rank 5)                   |
| channel_dim | last           | bnneck_bn1d, mlp_train_batch4, mlp_train_aligned         |
| channel_dim | second_last    | pointnet_bn1d, seq_train_bn1d                            |
| alignment   | tile_aligned   | unet_aligned, cyclegan_instance_norm, mlp_train_aligned  |
| alignment   | non_aligned    | resnet50_*_b16, weight_only, bnneck_bn1d                 |

Smallest golden call: mlp_train_batch4 (4, 100). Largest: the ResNet-50 batch-16 perf shapes, by elements
(16, 64, 112, 112) and (16, 256, 56, 56) (12.8 M), by tiles (16, 2048, 7, 7) (32768 tiles); all four perf shapes of the
op's protected path are here, and the training perf region (16, 64, 56, 56). No INVALID cell is used (a float32 x with
bfloat16 parameters, or param_dtype "none" with any parameter): those are refusals, tested in test_acceptance.py.
"""

import pytest
from aten_batch_norm_pm_support import Case, acceptance_module, call, check, prepare

from eval.feature_matrix import apply_input_taggers
from eval.golden_tests.aten_batch_norm.feature_spec import CASES, LOOSE_CASES
from ttnn.operations.aten_batch_norm import INPUT_TAGGERS, SUPPORTED

# The suite's single call point and route selection (test_acceptance.py's fixture).
aten_batch_norm_op = acceptance_module().aten_batch_norm_op

GOLDEN_CUT = [
    "resnet50_stem_b16",  # largest by elements (with layer1); perf
    "resnet50_layer1_b16",  # perf
    "resnet50_layer3_b16",  # perf
    "resnet50_layer4_b16",  # largest by tiles: 49 of a tile's 1024 elements valid; perf
    "unet_aligned",
    "r2plus1d_bn3d",
    "weight_only",
    "bias_only",
    "inception_affine_none",
    "train_resnet50_layer1",  # the training perf region
    "cyclegan_instance_norm",
    "train_mixed",
    "bnneck_bn1d",
    "pointnet_bn1d",
    "mlp_train_batch4",  # smallest
    "seq_train_bn1d",
    "mlp_train_aligned",
]

_BY_INPUTS = {spec["inputs"]: spec for spec in LOOSE_CASES}


def _spec(name):
    return _BY_INPUTS[CASES[name]]


def _case(name):
    spec = _spec(name)
    extras = spec.get("extras", {})
    return Case(
        spec["inputs"][0],
        spec["mode"],
        spec["dtype"],
        spec["param_dtype"],
        spec["affine"],
        momentum=float(extras.get("momentum", 0.1)),
        eps=float(extras.get("eps", 1e-5)),
        values=extras.get("values", "randn"),
    )


def test_cut_covers_every_supported_value():
    seen = {axis: set() for axis in SUPPORTED}
    for name in GOLDEN_CUT:
        spec = _spec(name)
        pinned = {k: spec[k] for k in ("mode", "dtype", "param_dtype", "layout", "affine")}
        axes = {**pinned, **apply_input_taggers(INPUT_TAGGERS, spec["inputs"], pinned)}
        for axis in SUPPORTED:
            seen[axis].add(axes[axis])
    missing = {axis: [v for v in values if v not in seen[axis]] for axis, values in SUPPORTED.items()}
    assert not any(missing.values()), f"SUPPORTED values no cut case exercises: {missing}"


@pytest.mark.parametrize("name", GOLDEN_CUT)
def test_golden_cut(name, aten_batch_norm_op, device):
    op = aten_batch_norm_op
    prep = prepare(_case(name), device)
    outs, _ = call(op, device, prep)
    assert op.last_dispatches == (1 if op.mode == "source" else 0)
    check(prep, outs)
