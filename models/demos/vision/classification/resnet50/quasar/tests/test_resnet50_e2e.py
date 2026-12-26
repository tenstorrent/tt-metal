# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Full resnet50 end to end on Quasar (stem -> maxpool -> layers 1-4 -> avgpool -> fc), every op on the device,
final 1000-class logits against the torch golden.

Needs the full grid: layer 4 does not fit a two-node grid (test_resnet50_layers_1_3.py is the slice that does).

Shard layouts are the ones Blackhole uses: layers 1-2 and the layer 3 convs HEIGHT_SHARDED, the
layer3_module1 downsample (@28) and all of layer 4 BLOCK_SHARDED.

Run (ttsim, slow dispatch):
  pytest -q models/demos/vision/classification/resnet50/quasar/tests/test_resnet50_e2e.py
"""

import os

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.vision.classification.resnet50.quasar.tests.common.resnet50_test_infra import create_test_infra
from models.demos.vision.classification.resnet50.quasar.tt import ttnn_functional_resnet50 as _rn
from models.demos.vision.classification.resnet50.quasar.tt.ttnn_functional_resnet50 import _pcc

PCC = 0.98


@pytest.mark.timeout(14400)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 24576}], indirect=True)
@pytest.mark.parametrize("use_pretrained_weight", [True, False], ids=["pretrained", "random"])
def test_resnet50_e2e(device, use_pretrained_weight, model_location_generator):
    if (device.compute_with_storage_grid_size().x, device.compute_with_storage_grid_size().y) == (8, 7):
        pytest.skip("Test is not supported on n300 (8,7) grid")

    saved = {k: os.environ.get(k) for k in ("RESNET_PCC_LOG", "TT_METAL_QSR_RESNET_FREE_CONV_WEIGHTS")}
    # No TT_METAL_QSR_RESNET_STOP_AFTER_LAYER3 -> the model runs the FULL network including layer4/avgpool/fc.
    os.environ["RESNET_PCC_LOG"] = "1"  # per-op [GOLDENPCC] so the FIRST diverging op is visible on failure
    os.environ["TT_METAL_QSR_RESNET_FREE_CONV_WEIGHTS"] = "1"  # eager run: all conv weights exceed one DRAM bank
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
        dev_out = test_infra.run()  # full network -> [1, 1, 1, 1000]-ish logits on device

        dev = ttnn.to_torch(dev_out).float().reshape(1, -1)[:, :1000]
        golden = test_infra.torch_output_tensor.float().reshape(1, -1)[:, :1000]
        pcc, finite_frac = _pcc(dev, golden)
        # top-1 agreement is the true classification check (PCC can be soft on 1000-way logits under bf16/LoFi).
        dev_top1 = int(torch.argmax(dev, dim=1).item())
        golden_top1 = int(torch.argmax(golden, dim=1).item())
        logger.info(
            f"[e2e] final logits pcc={pcc:.6f} finite_frac={finite_frac:.6f} "
            f"dev_top1={dev_top1} golden_top1={golden_top1}"
        )
        assert finite_frac > 0.999, f"final logits have non-finite values (finite_frac={finite_frac})"
        assert pcc >= PCC, f"final logits PCC {pcc:.6f} < {PCC} (see per-op [GOLDENPCC] logs for the first divergence)"
        if use_pretrained_weight:
            assert dev_top1 == golden_top1, f"top-1 mismatch: device={dev_top1} golden={golden_top1}"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
