# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""all_to_all_dispatch / all_to_all_combine against torch on this Blackhole Galaxy (8, 4), with Flash-Next's MoE
shapes (hidden 2560, 512 experts, top-10, along mesh axis 0 as Qwen38MoE runs them).

The runners are the upstream op tests' (tests/nightly/t3000/ccl): generated tokens, expert mapping and selection,
the op's outputs checked against them. The upstream Galaxy tests that call them (tests/nightly/tg/ccl/*_6U.py) ask
for 4 links between neighbours (Wormhole 6U Galaxy) and fail on this Galaxy (2 Ethernet channels) before any kernel
runs; these cases use the links the model gets (num_links unset) and the model's fabric (parametrize_galaxy).

The cases cover both branches of each reader changed for decode:
- dispatch reader: 4 tokens per device (a slot decode step: 40 (token, k) pairs < 512 mapping rows, so only the
  selected experts' rows are read) and 64 (640 pairs: the whole table); inputs and mapping in DRAM or L1; eager
  and traced.
- combine fast-scan reader: the mapping in DRAM (read one DRAM bank at a time) or L1 (page by page), dense and
  locally reduced output, random and sequential expert placement; the default (non-fast) scan as a reference.
"""

import pytest

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import GALAXY_MESH, parametrize_galaxy
from tests.nightly.t3000.ccl.test_all_to_all_combine import run_all_to_all_combine_test
from tests.nightly.t3000.ccl.test_all_to_all_dispatch import run_all_to_all_dispatch_test

HIDDEN = 2560
EXPERTS = 512
TOP_K = 10
AXIS = 0  # MoEConfig.ep_axis: the 8 chips of a column exchange tokens
TOKENS = [pytest.param(4, id="decode-4-per-device"), pytest.param(64, id="64-per-device")]
DRAM, L1 = ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG


@parametrize_galaxy(trace_region_size=8 << 20)
@pytest.mark.parametrize("tokens_per_device", TOKENS)
@pytest.mark.parametrize(
    "input_memory_config, trace_mode",
    [
        pytest.param(DRAM, False, id="dram"),
        pytest.param(L1, False, id="l1"),
        pytest.param(DRAM, True, id="dram-traced"),
    ],
)
def test_dispatch_flash_next_shapes(mesh_device, tokens_per_device, input_memory_config, trace_mode):
    run_all_to_all_dispatch_test(
        mesh_device,
        GALAXY_MESH,
        batch=tokens_per_device * GALAXY_MESH[AXIS],
        experts=EXPERTS,
        select_experts_k=TOP_K,
        hidden_size=HIDDEN,
        seq_len=1,
        num_iters=2,
        warmup_iters=1 if trace_mode else 0,
        trace_mode=trace_mode,
        num_links=None,
        scheme="random",
        input_memory_config=input_memory_config,
        output_memory_config=DRAM,
        cluster_axis=AXIS,
    )


@parametrize_galaxy()
@pytest.mark.parametrize("tokens_per_device", TOKENS)
@pytest.mark.parametrize("local_reduce", [False, True], ids=["dense", "local-reduce"])
@pytest.mark.parametrize(
    "fast_metadata_scan, input_memory_config, scheme",
    [
        pytest.param(True, DRAM, "random", id="fast-scan-dram-random"),
        pytest.param(True, DRAM, "sequential", id="fast-scan-dram-sequential"),
        pytest.param(True, L1, "random", id="fast-scan-l1-random"),
        pytest.param(False, DRAM, "random", id="default-scan-dram-random"),
    ],
)
def test_combine_flash_next_shapes(
    mesh_device, tokens_per_device, local_reduce, fast_metadata_scan, input_memory_config, scheme
):
    run_all_to_all_combine_test(
        mesh_device,
        GALAXY_MESH,
        AXIS,
        batch=tokens_per_device * GALAXY_MESH[AXIS],
        seq=1,
        local_reduce=local_reduce,
        experts=EXPERTS,
        select_experts_k=TOP_K,
        hidden_size=HIDDEN,
        num_iters=2,
        num_links=None,
        scheme=scheme,
        input_memory_config=input_memory_config,
        output_memory_config=DRAM,
        fast_metadata_scan=fast_metadata_scan,
    )
