# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Layers 1-3 of resnet50 end to end on Quasar: the largest slice of the model that fits a two-node grid.

The full model (test_resnet50_e2e.py) needs the full grid: layer 4 does not fit two nodes. This test runs the
real model through layer 3 (stem, max pool and every layer 1-3 conv on the device) and checks the layer 3 output
against the torch golden. On a one-node grid the model runs out of L1 right after the stem, so the test skips there.

Mechanism: TT_METAL_QSR_RESNET_STOP_AFTER_LAYER3=1 makes the model return the layer3 output and skip
layer4/avgpool/fc. RESNET_PCC_LOG=1 additionally prints per-op [GOLDENPCC] lines (stem, maxpool,
every layer1-3 module .add) so the FIRST diverging op is visible if the PCC assert fails.

Run (ttsim or emulator, slow dispatch):
  pytest -q models/demos/vision/classification/resnet50/quasar/tests/test_resnet50_layers_1_3.py
"""

import os

import pytest
from loguru import logger

import ttnn
from models.demos.vision.classification.resnet50.quasar.tests.common.resnet50_test_infra import create_test_infra
from models.demos.vision.classification.resnet50.quasar.tt import ttnn_functional_resnet50 as _rn
from models.demos.vision.classification.resnet50.quasar.tt.ttnn_functional_resnet50 import _pcc

PCC = 0.98


@pytest.mark.timeout(14400)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize("use_pretrained_weight", [True, False], ids=["pretrained", "random"])
def test_resnet50_layers_1_3(device, use_pretrained_weight, model_location_generator):
    if (device.compute_with_storage_grid_size().x, device.compute_with_storage_grid_size().y) == (8, 7):
        pytest.skip("Test is not supported on n300 (8,7) grid")
    grid = device.compute_with_storage_grid_size()
    stem_out_bytes_per_node = 112 * 112 * 64 * 2 // (grid.x * grid.y)  # batch 1, bfloat16
    if stem_out_bytes_per_node > 1_500_000:
        pytest.skip(
            f"stem output of {stem_out_bytes_per_node} B per node on {grid.x * grid.y} node(s): the model runs out of "
            "L1 right after the stem; run on a larger grid."
        )

    saved = {k: os.environ.get(k) for k in ("TT_METAL_QSR_RESNET_STOP_AFTER_LAYER3", "RESNET_PCC_LOG")}
    os.environ["TT_METAL_QSR_RESNET_STOP_AFTER_LAYER3"] = "1"  # return the layer3 output; skip layer4/avgpool/fc
    os.environ["RESNET_PCC_LOG"] = "1"  # print per-op [GOLDENPCC] so the first diverging op is visible on failure
    try:
        test_infra = create_test_infra(
            device,
            batch_size=1,
            act_dtype=ttnn.bfloat16,
            weight_dtype=ttnn.bfloat16,
            math_fidelity=ttnn.MathFidelity.LoFi,
            use_pretrained_weight=use_pretrained_weight,
            model_location_generator=model_location_generator,
        )
        tt_inputs_host, input_mem_config = test_infra.setup_input(device)
        test_infra.input_tensor = tt_inputs_host.to(device, input_mem_config)
        dev_l3 = test_infra.run()  # with the gate set, run() returns the layer3 output [1,1,NHW,1024]

        # Golden = the torch layer3 output the infra already captured via its RESNET_PCC_LOG forward hooks
        # (block .add hook on layer3's last module). This is the exact reference the model's own [GOLDENPCC]
        # line for op "layer3_module6.add" used, so we assert on the same comparison.
        golden = _rn._GOLDEN.get("layer3_module6.add")
        assert golden is not None, (
            "layer3 golden not captured -- RESNET_PCC_LOG must be '1' BEFORE create_test_infra so the infra "
            "registers the torch forward hooks (set_golden_intermediates)."
        )
        dev = ttnn.to_torch(dev_l3).float()
        pcc, finite_frac = _pcc(dev, golden)
        logger.info(f"[layers_1_3] layer3 output pcc={pcc:.6f} finite_frac={finite_frac:.6f} dev={tuple(dev.shape)}")
        assert finite_frac > 0.999, f"layer3 output has non-finite values (finite_frac={finite_frac})"
        assert (
            pcc >= PCC
        ), f"layer3 output PCC {pcc:.6f} < {PCC} (see the per-op [GOLDENPCC] logs for the first divergence)"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
