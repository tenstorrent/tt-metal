# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Shared ``device_params`` for the Flux2 tests.

The pipeline and performance tests open the mesh with the ``FLUX2_*`` dicts: the pipeline's own device params plus
``REQ_EXACT``. The component tests parametrize the repo-global ``device_params`` fixture (indirect) with one of the
dicts here, built on the fabric/topology base dicts in ``models/tt_dit/utils/test.py`` plus the knobs Flux2 needs: an
L1_SMALL region for the VAE conv2d and a trace region for the transformer denoising loop.
"""

import ttnn

from ....pipelines.flux2.pipeline_flux2 import Flux2Pipeline
from ....utils.test import REQ_EXACT, create_fabric_router_config, line_params_req_exact_devices, ring_params_8k

# The Flux2 VAE uses conv2d, which needs L1_SMALL buffers on every mesh.
L1_SMALL_SIZE = 65536
# The transformer traces the denoising loop.
TRACE_REGION_SIZE = 31_000_000

# Base fabric/topology params + L1_SMALL for the VAE conv2d. line_params_flux2 already carries
# require_exact (via line_params_req_exact_devices).
line_params_flux2 = {**line_params_req_exact_devices, "l1_small_size": L1_SMALL_SIZE}
ring_params_8k_flux2 = {**ring_params_8k, "l1_small_size": L1_SMALL_SIZE}
ring_params_8k_flux2_req_exact = {**ring_params_8k_flux2, **REQ_EXACT}

# Transformer: base + trace region.
line_params_flux2_transformer = {**line_params_flux2, "trace_region_size": TRACE_REGION_SIZE}

# VAE single-device row: L1_SMALL only, no fabric and no require_exact.
# Don't set require_exact so it runs on every machine rather than only on a literal one-chip host, which doesn't exist.

# No fabric because FABRIC_1D on a 1-device submesh of a multi-chip box doesn't work: fabric gets initialized
# on 1 device, but router sync still waits on a router
# on another chip (that isn't configured), so the handshake stays at STARTED and times
# out in fabric_firmware_initializer.cpp.

# Even if the bug above were fixed, CCLManager.all_gather returns early when shape[mesh_axis] == 1, _all_gather_hw
# when both factors are 1, vae_all_gather when the cluster axis is 1 -- so no CCL op is ever
# issued and fabric is redundant.
single_device_params_flux2 = {"l1_small_size": L1_SMALL_SIZE}

# Prompt encoder: fabric + req-exact, no L1_SMALL (it has no conv2d). Same shape as
# line_params_req_exact_devices; aliased here so all Flux2 device params have one home.
prompt_encoder_params_flux2 = line_params_req_exact_devices

FLUX2_1X8 = Flux2Pipeline.get_device_params((1, 8), **REQ_EXACT)
FLUX2_2X2 = Flux2Pipeline.get_device_params((2, 2), **REQ_EXACT)
FLUX2_2X4 = Flux2Pipeline.get_device_params((2, 4), **REQ_EXACT)
FLUX2_4X8 = Flux2Pipeline.get_device_params((4, 8), **REQ_EXACT)
# The Galaxy performance rows send 8 KB packets, on a line or a ring.
ROUTER_8K = create_fabric_router_config()
FLUX2_4X8_LINE_8K = Flux2Pipeline.get_device_params((4, 8), fabric_router_config=ROUTER_8K, **REQ_EXACT)
FLUX2_4X8_RING_8K = Flux2Pipeline.get_device_params(
    (4, 8), fabric_config=ttnn.FabricConfig.FABRIC_1D_RING, fabric_router_config=ROUTER_8K, **REQ_EXACT
)
# test_pipeline_sizes_and_editing traces every default size, with and without a reference image (42.2 MB on BH 2x2).
FLUX2_2X2_SIZES = Flux2Pipeline.get_device_params((2, 2), trace_region_size=50_000_000, **REQ_EXACT)
FLUX2_2X4_SIZES = Flux2Pipeline.get_device_params((2, 4), trace_region_size=50_000_000, **REQ_EXACT)
FLUX2_4X8_SIZES = Flux2Pipeline.get_device_params((4, 8), trace_region_size=50_000_000, **REQ_EXACT)
