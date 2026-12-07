# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Resident L1 each piece of a lane runner (BatchedDFlashRunner share=) allocates: every constructor wrapped, the
lowest occupied L1 address logged before / after (scratch probe)."""

import functools

import torch
from loguru import logger

from models.demos.gpt_oss.demo.dflash_demo import parametrize_dflash_mesh


@parametrize_dflash_mesh()
def test_l1_probe(mesh_device, device_params):
    import models.demos.gpt_oss.demo.text_demo as text_demo
    import models.demos.gpt_oss.tt.dflash.batched as B
    import models.demos.gpt_oss.tt.dflash.block_attention as BA
    import models.demos.gpt_oss.tt.dflash.grouped_moe as G
    from models.demos.gpt_oss.config import MeshConfig, ModeConfig
    from models.ttt_compat.tt.generator import Generator

    W = 40
    mesh_config = MeshConfig(mesh_device.shape, decode=ModeConfig(tp=mesh_device.shape[1], ep=1))
    model_args, model, _, kv_cache, tokenizer, processor, _ = text_demo.prepare_gpt_oss_generator_args(
        num_devices=mesh_device.get_num_devices(), data_parallel=1, mesh_device=mesh_device, global_batch_size=32,
        optimizations=None, max_seq_len=W * 64, page_params={"page_block_size": 64, "page_max_num_blocks_per_dp": 32 * (W + 1)},
        paged_attention=True, mesh_config=mesh_config, state_dict=None,
    )  # fmt: skip
    generator = Generator(model, model_args, mesh_device, processor=processor, tokenizer=tokenizer)
    low = lambda: mesh_device.lowest_occupied_compute_l1_address() or 0
    table = torch.arange(32 * (W + 1), dtype=torch.int32).reshape(32, W + 1)
    main = B.BatchedDFlashRunner(generator, model[0], table, kv_cache, users=32, window=1024, ring=24, cache_users=33)
    logger.info(f"PROBE after main runner: {low()}")

    depth = [0]

    def wrap(cls, name):
        orig = cls.__init__

        @functools.wraps(orig)
        def init(self, *a, **k):
            before = low()
            depth[0] += 1
            try:
                orig(self, *a, **k)
            finally:
                depth[0] -= 1
            logger.info(f"PROBE {'  ' * depth[0]}{name}: {before - low()} bytes")

        cls.__init__ = init

    for cls, name in ((B.BatchedDraft, "BatchedDraft"), (B.BatchedVerify, "BatchedVerify"), (G.GroupedMoE, "GroupedMoE"),
                      (B._UserBlockAttention, "_UserBlockAttention"), (BA.BlockAttention, "BlockAttention"),
                      (B.BatchedKVWrite, "BatchedKVWrite"), (B._ResNorm, "_ResNorm")):  # fmt: skip
        wrap(cls, name)
    for L in (4, 16):
        before = low()
        lane = B.BatchedDFlashRunner(generator, model[0], table[:L].clone(), kv_cache, users=L, window=1024, block=8,
                                     share=main)  # fmt: skip
        logger.info(f"PROBE lane {L} total: {before - low()} bytes")
        lane._set_inputs([100] * L, [1] * L)
        before = low()
        lane.alloc_round_out()
        logger.info(f"PROBE lane {L} first round: {before - low()} bytes")
