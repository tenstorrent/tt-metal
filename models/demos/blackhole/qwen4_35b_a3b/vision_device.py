# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""V3 (D-363): the image tower on the device, behind the host tower's ``encode`` interface (``QWEN4_VISION_TOWER``: DEFAULT = this device tower, D-419; ``host`` = the host tower V2; the tower's defaults = the validated configuration C1: windowed SDPA chunk 128, HiFi4 linears, flash attention, fp32 residual stream, each overridable by its own env).

qwen38_flash_next's ``VisionTower`` (the SAME 27-block tower: hidden 1152, 16 x 72 heads, GELU-tanh MLP, 2x2 merger; existing ttnn ops only: linear, layer_norm, nlp_create_qkv_heads, rotary_embedding_llama, windowed SDPA, nlp_concat_heads)
with this checkpoint's config (merger out 2048 = 4 dies x 512 columns).  Placement: every die runs the whole tower on the same replicated input (no collectives: no L1_SMALL semaphores, the ring is not touched); only the merger's fc2 is column-sharded, the host
reads the four column shards back and concatenates them.  Weights (~1 GB bf16 per die) and the programs of every row bucket are loaded at build, BEFORE any decode capture (D-177); an image runs eagerly padded to a bucket (the padding patches
attend only among themselves), its activations are transient.  Output = the host tower's contract: bf16 ``[N_patches / 4, 2048]`` in image order (``vision.build`` and the engine are unchanged).

    enc = DeviceVisionEncoder.load(mesh, snapshot_dir)          # weights + prewarm of LADDER
    feats = enc.encode(pixel_values, image_grid_thw)            # bf16 [N / 4, 2048], N <= LADDER[-1]
"""

from __future__ import annotations

import logging
import os
import time

import torch

from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
from models.demos.blackhole.qwen4_35b_a3b.vision_encoder import CONFIG, PREFIX
from models.demos.blackhole.qwen38_flash_next.ttnn import vision as tower_module
from models.demos.blackhole.qwen38_flash_next.ttnn.vision import VisionTower
from models.demos.blackhole.qwen38_flash_next.ttnn.vision_residency import bucket_rows

# stdlib logging, like the adapter (a child of the "vllm" tree: the EngineCore process shows its INFO lines); loguru would NOT %-format the V0 evidence line below (audit F7)
logger = logging.getLogger("vllm.qwen4.vision_device")

# Padded-row buckets: the served cap is longest_edge 4,194,304 px = 16,384 patches = 4,096 merged tokens (launch.MM_PROCESSOR_KWARGS); a larger image is refused (ValueError -> 4xx), it has no program.
LADDER = (512, 1024, 2048, 4096, 8192, 16384)

# QWEN4_VISION_FIDELITY (D-389; D-413: default HiFi4 = the opt-in setting, C1 with the fp32 residual below), the math fidelity of the tower's LINEARS (qkv, proj, fc1, fc2, merger, patch embed): HiFi2 = the qwen38 tower's own config (the pre-D-413 default), HiFi4 = its EXACT_COMPUTE (same fp32 dest acc / packer_l1_acc, 4 math passes).  Dump cell run_dump_1208_1520Z: HiFi4 cut the PCC deficit vs HF fp32 of 7 of 8 images (I 4.89e-3 -> 0.73e-3) at the same wall time.
_LINEAR_FIDELITY = {"HiFi2": tower_module.LINEAR_COMPUTE, "HiFi4": tower_module.EXACT_COMPUTE}
_STOCK_CHUNK = (
    tower_module.sdpa_chunk_size
)  # the import-time chunk function: an explicit QWEN4_VISION_SDPA_CHUNK=0 restores it


def _chunk_cap(cap: int):
    """``sdpa_chunk_size`` OVERRIDDEN by ``cap`` (halved until it divides the rows).  L1 lever, ON by default at 128 (D-419; ``launch --vlm`` exports it too; fallback 64, 0 = the stock chunks): the stock chunk is 64 below 2048 rows and 256 from 2048 rows, and a 256 / 256 windowed SDPA
    (hd 96) has static CBs ending at 1,239,040 B, above the decode model's persistent L1 floor 873,216 B/bank (audit F1, the same failure as D-337): TT_THROW at the prewarm of bucket 2048.  Mock CB ends: 128 / 128 550,912 B, 64 / 64 305,152 B.
    An override, not a cap: it also raises the 512 / 1024 buckets from the stock 64 to ``cap``."""

    def chunk(rows: int) -> int:
        c = cap
        while rows % c:
            c //= 2
        return c

    return chunk


class DeviceVisionEncoder:
    def __init__(self, mesh, state, *, ladder=LADDER, config=CONFIG, tower=None):
        self.ladder = tuple(sorted(ladder))
        self.config = config
        self.mesh = mesh
        self.tower = tower or VisionTower(mesh, state, config)
        cap = int(os.environ.get("QWEN4_VISION_SDPA_CHUNK", "128"))
        # D-419: default 128 (the launch exports it too, but the TIS catalog entry sets no tower env, and the stock 256 / 256 would clash at the prewarm of bucket 2048); 0 = the stock chunks; the module-level chunk function is read at every call
        tower_module.sdpa_chunk_size = _chunk_cap(cap) if cap else _STOCK_CHUNK
        fid = os.environ.get(
            "QWEN4_VISION_FIDELITY", "HiFi4"
        )  # D-413: HiFi4 by default (an explicit HiFi2 restores the old config); the module global `_linear` reads at every call
        if fid not in _LINEAR_FIDELITY:
            raise ValueError(f"QWEN4_VISION_FIDELITY is 'HiFi4' (default) or 'HiFi2', got {fid!r}")
        tower_module.LINEAR_COMPUTE = _LINEAR_FIDELITY[fid]
        self.fidelity = fid
        # D-408 levers; D-413 defaults = cell C1 (flash attention, fp32 residual stream; the D-408 chip cell: flat PCC vs HF fp32 >= 0.994 on 8 of 8 images); module globals the tower reads at every call
        att = os.environ.get("QWEN4_VISION_ATTENTION", "flash")
        if att not in ("flash", "math"):
            raise ValueError(f"QWEN4_VISION_ATTENTION is 'flash' (default) or 'math', got {att!r}")
        res = os.environ.get("QWEN4_VISION_RESIDUAL", "fp32")
        if res not in ("bf16", "fp32"):
            raise ValueError(f"QWEN4_VISION_RESIDUAL is 'fp32' (default) or 'bf16', got {res!r}")
        math_rows = int(os.environ.get("QWEN4_VISION_MATH_ROWS", "256"))
        if math_rows <= 0 or math_rows % 32:
            raise ValueError(f"QWEN4_VISION_MATH_ROWS must be a positive multiple of 32, got {math_rows}")
        tower_module.ATTENTION, tower_module.RESIDUAL, tower_module.MATH_ROWS = att, res, math_rows
        tower_module.MATH_MAX_ROWS = int(os.environ.get("QWEN4_VISION_MATH_MAX_ROWS", "2048"))
        self.attention, self.residual = att, res

    @classmethod
    def load(cls, mesh, root, *, ladder=LADDER, prewarm: bool = True, config=CONFIG) -> "DeviceVisionEncoder":
        """From a checkpoint dir (``config.json`` + the shards that hold ``model.visual.*``): upload the weights, then compile every bucket."""
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import persist_guard as pg

        ck = Qwen4Checkpoint(root)
        names = ck.names_with_prefix(PREFIX)
        t0, d0, l0 = time.perf_counter(), pg.dram_bytes(mesh), pg.l1_small_bytes(mesh)
        enc = cls(mesh, {n[len(PREFIX) :]: ck.tensor(n) for n in names}, ladder=ladder, config=config)
        enc.tower.load()
        t1, d1 = time.perf_counter(), pg.dram_bytes(mesh)
        if prewarm:
            enc.prewarm()
        d2, l2 = pg.dram_bytes(mesh), pg.l1_small_bytes(mesh)
        logger.info(
            "[qwen4] vision tower loaded: device tower (V3), %s, ladder %s, weights +%d B/bank (%.1f s), programs +%d B/bank (%.1f s), L1_SMALL +%d B/bank, linears %s, attention %s, residual %s",
            root,
            list(enc.ladder),
            d1 - d0,
            t1 - t0,
            d2 - d1,
            time.perf_counter() - t1,
            l2 - l0,
            enc.fidelity,
            enc.attention,
            enc.residual,
        )
        return enc

    def prewarm(self) -> dict:
        """Compile the program set of every bucket (both window forms: a full image and one four patches short) while the allocator is still free to grow."""
        timing: dict = {}
        for rows in self.ladder:
            for k, v in self.tower.prewarm_rows(rows).items():
                timing[k] = timing.get(k, 0.0) + v
        return timing

    def encode(self, pixel_values: torch.Tensor, image_grid_thw) -> torch.Tensor:
        """``pixel_values`` ``[N_patches, patch_dim]`` + ``image_grid_thw`` ``[n_images, 3]`` (the processor's outputs) -> bf16 ``[N_patches / 4, 2048]`` in image order, as ``VisionEncoder.encode``."""
        grid = torch.as_tensor(image_grid_thw, dtype=torch.int64).reshape(-1, 3)
        rows = bucket_rows(int(pixel_values.shape[0]), self.ladder)  # ValueError above the ladder: a client error
        out = self.tower.run_image(pixel_values, grid, rows=rows)
        try:
            return self.tower.features_to_torch(out).to(torch.bfloat16)
        finally:
            tower_module.ttnn.deallocate(out.features)
