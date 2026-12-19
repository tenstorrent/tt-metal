# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""FLUX 3 Klein prompt upsampler (Qwen3.5-9B) alone on Wormhole: the BF16 weights do not fit one 12 GB chip, so it
runs tensor parallel on a (1, 4) or (1, 8) submesh."""

import time

import pytest
from loguru import logger

import ttnn

from ....pipelines.flux3_klein.upsampler_flux3_klein import DEVICE_PARAMS, Flux3KleinUpsampler
from ....utils.test import ring_params

PROMPTS = [
    "A man in a red jacket walks a golden retriever along a snowy forest path at sunrise, photorealistic",
    "A cat on a windowsill",
]


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, **ring_params}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("tp", [4, 8], ids=["tp4", "tp8"])
def test_upsampler_wh(*, mesh_device: ttnn.MeshDevice, tp: int) -> None:
    mesh_device = mesh_device.create_submesh(ttnn.MeshShape(1, tp))
    t0 = time.time()
    upsampler = Flux3KleinUpsampler(mesh_device)
    logger.info(f"upsampler loaded in {time.time() - t0:.1f} s")
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    used = sum(int(b["size"]) for b in view.block_table if b["allocated"] == "yes")
    logger.info(f"RESULT upsampler DRAM per chip: {used * view.num_banks / 2**30:.2f} GiB")
    merged = []
    for a, s in sorted((int(b["address"]), int(b["size"])) for b in view.block_table if b["allocated"] == "yes"):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], a + s)
        else:
            merged.append([a, a + s])
    logger.info(f"DRAM used ranges per bank (MiB): {[(a / 2**20, e / 2**20) for a, e in merged]}")
    for prompt in PROMPTS:
        for run in range(2):
            t0 = time.time()
            caption = upsampler(prompt)
            elapsed = time.time() - t0
            tokens = len(upsampler.tokenizer.encode(caption))
            logger.info(f"RESULT upsample run {run}: {elapsed:.2f} s, {tokens} tokens ({tokens / elapsed:.1f} tok/s)")
            logger.info(f"{prompt!r} -> {caption}")
            assert caption and caption != prompt
    upsampler.close()
