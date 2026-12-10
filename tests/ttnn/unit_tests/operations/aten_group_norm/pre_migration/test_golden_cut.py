# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of aten_group_norm: the golden suite's cells, checked as the golden suite checks them.

The golden suite (eval/golden_tests/aten_group_norm) is not in this checkout; its cells are the ones op_requirements.md
lists per refinement (feature_spec.py's comments), its reference is ``helpers.pytorch_aten_group_norm`` (float64
``native_group_norm``, rounded once to x's dtype) and its tolerances the pipeline defaults: gn_common.py holds both.
Inputs carry NaN in their tile padding, as the goldens' do.

Every value of every SUPPORTED axis appears at least once (values combined across cells, not their product):
dtype {bfloat16, float32}, layout {TILE}, memory_format {contiguous, channels_last}, affine {weight_bias, weight,
bias, none}, return_stats {True, False}, rank {2, 3, 4+}, alignment {tile_aligned, w_non_aligned, h_non_aligned}.
Smallest golden input: rank 2 (1, 3); largest: the SDXL VAE call (1, 128, 1024, 1024) (streamed NCHW plan).
"""

import importlib.util
import os
import sys

import pytest


def _load(name, file_name):
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), file_name)
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


gn = _load("aten_group_norm_pre_migration_gn_common", "gn_common.py")
Case = gn.Case

# The acceptance suite's route fixture (source / native selection and the native generic_op guard), as written there.
aten_group_norm_op = _load("aten_group_norm_pre_migration_route", "test_acceptance.py").aten_group_norm_op

pytestmark = pytest.mark.use_module_device({"trace_region_size": gn.TRACE_REGION_SIZE})

CL = "channels_last"

GOLDEN_CELLS = {
    # Ranks 2 / 3 (lanes program): torch's own group_norm samples and the R4 cells.
    "rank2_1x3_smallest": Case((1, 3), 1),
    "rank2_40x64_g16_weight": Case((40, 64), 16, affine="weight"),
    "rank3_1x6x3_g2_eps0.5_bias": Case((1, 6, 3), 2, eps=0.5, affine="bias"),
    "rank3_5x5x5_g1_eps0.5_out_only": Case((5, 5, 5), 1, eps=0.5, return_stats=False),
    "rank3_2x64x1000_g8_none": Case((2, 64, 1000), 8, affine="none"),
    # NCHW, padded (R4, R5).
    "nchw_2x6x5x3_g2": Case((2, 6, 5, 3), 2),
    "nchw_2x6x5x3_g2_f32": Case((2, 6, 5, 3), 2, dtype="f32"),
    "nchw_2x1280x16x16_g32": Case((2, 1280, 16, 16), 32),
    "nchw_1x64x50x64_g8": Case((1, 64, 50, 64), 8),
    # NCHW, tile-aligned (R3, R5).
    "nchw_2x320x32x32_g32": Case((2, 320, 32, 32), 32),
    "nchw_2x320x32x32_g32_f32": Case((2, 320, 32, 32), 32, dtype="f32"),
    "nchw_2x64x32x64_g1_out_only": Case((2, 64, 32, 64), 1, affine="none", return_stats=False),
    "nchw_1x32x64x32_g32_weight": Case((1, 32, 64, 32), 32, affine="weight"),
    "nchw5_1x64x4x32x32_g8": Case((1, 64, 4, 32, 32), 8),
    # SDXL perf cells (NCHW, bfloat16, weight + bias, statistics): UNet eps 1e-5, VAE eps 1e-6.
    "sdxl_unet_2x320x128x128": Case((2, 320, 128, 128), 32),
    "sdxl_unet_2x1280x32x32": Case((2, 1280, 32, 32), 32),
    "sdxl_vae_1x512x128x128": Case((1, 512, 128, 128), 32, eps=1e-6),
    "sdxl_vae_1x256x512x512": Case((1, 256, 512, 512), 32, eps=1e-6),
    "sdxl_vae_1x128x1024x1024_largest": Case((1, 128, 1024, 1024), 32, eps=1e-6),
    # channels_last, tile-aligned (the engine; R1, R2, R5) and padded (lanes COLS; R4).
    "cl_2x320x32x32_g32_out_only": Case((2, 320, 32, 32), 32, memory_format=CL, affine="none", return_stats=False),
    "cl_2x64x32x32_g1_out_only": Case((2, 64, 32, 32), 1, memory_format=CL, affine="none", return_stats=False),
    "cl_1x64x16x16_g64_out_only": Case((1, 64, 16, 16), 64, memory_format=CL, affine="none", return_stats=False),
    "cl_2x320x32x32_g32": Case((2, 320, 32, 32), 32, memory_format=CL),
    "cl_1x512x32x32_g32_weight": Case((1, 512, 32, 32), 32, memory_format=CL, affine="weight"),
    "cl_2x96x16x16_g3_bias": Case((2, 96, 16, 16), 3, memory_format=CL, affine="bias"),
    "cl_2x48x9x9_g4": Case((2, 48, 9, 9), 4, memory_format=CL),
    "cl_2x64x16x16_g8_f32": Case((2, 64, 16, 16), 8, memory_format=CL, dtype="f32"),
}


@pytest.mark.parametrize("case", [pytest.param(c, id=name) for name, c in GOLDEN_CELLS.items()])
def test_golden_cell(device, aten_group_norm_op, case, record_property):
    inp = gn.build(case, device, seed=17)
    result = aten_group_norm_op(*inp.args, **inp.kwargs)
    gn.check_one_dispatch(aten_group_norm_op)
    found = gn.verify(case, inp, result)
    for key, value in found.items():
        record_property(key, value)
