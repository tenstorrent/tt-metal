# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Shared pieces of the OpenVDN tests: accuracy bars and checks, reference-model setup, the 4x8 parallel config and
the frame-aligned packing the device takes.

The torch reference is the released code, OpenVDN/vdn-minimax-h3 @e262cb57 (top-level package `src`), on PYTHONPATH
with triton and the pinned diffusers: see the OpenVDN entry in tests/pipeline_reorg/models_unit_tests.yaml."""

from __future__ import annotations

import math

import torch
from loguru import logger
from src.models.sequence_layout import SequenceLayout

import ttnn
from models.tt_dit.models.transformers.openvdn.hybrid_attention_openvdn import HybridLayout
from models.tt_dit.parallel.config import DiTParallelConfig, ParallelFactor
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.tests.models.minimax_h3.common import fabric_topology
from models.tt_dit.utils import tensor

FP32_PCC, FP32_RMSE = 0.99999, 0.005
BF16_PCC, BF16_RMSE = 0.9999, 0.01
# LOWERED, for the softmax-only (global) rows of the hybrid attention: each text/audio query attends densely over the
# whole sequence with bf16 q/k/v; the floor is that bf16 dense softmax (HiFi4 H3 projections do not move it), and the
# stock H3 attention, dense for every row, is further from the reference on the same inputs.
GLOBAL_ROWS_RMSE = 0.02
# LOWERED, for a layout every window covers whole (10 frames or fewer): the output is then the dense softmax alone,
# every row over the whole sequence at H3's own SDPA setting, with no linear readout to dilute its error. Measured
# PCC 0.99969, RMSE/std 2.6 %; the stock dense H3 attention measures PCC 0.9997 on its own test
# (`test_minimax_h3_attention`). The bug this case guards against (the readout added anyway) scores PCC 0.09.
DENSE_PCC, DENSE_RMSE = 0.9995, 0.03

CHUNK, RADIUS = 5, 1  # the released checkpoints: c1 window, anchor frames dense both ways
# ...and their linear branch: the exact delta-rule solve, the short conv on k and v.
LINEAR_BRANCH = dict(delta_rule="vdn_solve", short_conv=("k", "v"))
TP_AXIS, SP_AXIS = 0, 1


def metrics(out: torch.Tensor, expected: torch.Tensor) -> tuple[float, float]:
    """PCC and RMSE / std of the reference."""
    a = expected.detach().flatten().double()
    b = out.detach().flatten().double()
    cov = torch.cov(torch.stack([a, b]))
    pcc = (cov[0, 1] / (cov[0, 0].sqrt() * cov[1, 1].sqrt())).item()
    rmse = (torch.nn.functional.mse_loss(a, b).sqrt() / cov[0, 0].sqrt()).item()
    return pcc, rmse


def check(name: str, out: torch.Tensor, expected: torch.Tensor, *, pcc: float, rmse: float) -> None:
    pcc_found, rmse_found = metrics(out, expected)
    logger.info(f"{name}: PCC {pcc_found:.7f} (>= {pcc}), RMSE/std {rmse_found:.2e} (<= {rmse})")
    passed = not math.isnan(pcc_found) and pcc_found >= pcc and rmse_found <= rmse
    assert passed, f"{name}: PCC {pcc_found:.7f} < {pcc} or RMSE/std {rmse_found:.2e} > {rmse}"


def bf16(x: torch.Tensor) -> torch.Tensor:
    return x.bfloat16().float()


def round_params(module: torch.nn.Module) -> torch.nn.Module:
    """Weights as the checkpoint stores them (bf16), evaluated in fp32."""
    for p in module.parameters():
        p.data = bf16(p.data)
    return module


def hybrid_attention(orig_attn: torch.nn.Module, hidden_size: int) -> torch.nn.Module:
    """The reference `HybridAttention` around a diffusers `MiniMaxH3Attention`, as the released checkpoints run it."""
    from src.models.hybrid_attention import HybridAttention  # imports the pinned diffusers

    return HybridAttention(
        orig_attn,
        hidden_size,
        radius=RADIUS,
        chunk=CHUNK,
        anchor_frames="both",
        enable_text_state=True,
        **LINEAR_BRANCH,
    )


def randomize_hybrid(model: torch.nn.Module, gen: torch.Generator) -> None:
    """A live softmax gate (it initialises to a constant 0.99) and a non-trivial branch norm."""
    model.softmax_gate.up.weight.data = 0.02 * torch.randn(model.softmax_gate.up.weight.shape, generator=gen)
    norm = model.linear_attention.norm.weight
    norm.data = 1.0 + 0.5 * torch.randn(norm.shape, generator=gen)


def parallel(mesh_device: ttnn.MeshDevice) -> tuple[CCLManager, DiTParallelConfig]:
    """TP over mesh axis 0, SP over axis 1, as the pipeline runs the 4x8."""
    shape = tuple(mesh_device.shape)
    ccl_manager = CCLManager(mesh_device, num_links=2, topology=fabric_topology(mesh_device))
    parallel_config = DiTParallelConfig(
        tensor_parallel=ParallelFactor(mesh_axis=TP_AXIS, factor=shape[TP_AXIS]),
        sequence_parallel=ParallelFactor(mesh_axis=SP_AXIS, factor=shape[SP_AXIS]),
        cfg_parallel=None,
    )
    return ccl_manager, parallel_config


def layouts(
    *, num_text: int, num_audio: int, num_frames: int, grid: tuple[int, int]
) -> tuple[SequenceLayout, HybridLayout]:
    """The reference's and the device's view of a packed `[text, audio, video]` sequence."""
    common = dict(
        seq_len=num_text + num_audio + num_frames * grid[0] * grid[1],
        video_start=num_text + num_audio,
        num_frames=num_frames,
        frame_height=grid[0],
        frame_width=grid[1],
        text_start=0,
        text_len=num_text,
    )
    return SequenceLayout(tokens_per_frame=grid[0] * grid[1], **common), HybridLayout(**common)


class Packing:
    """Where the logical rows sit in the frame-aligned tensor the device takes (`HybridLayout.aligned_rows`)."""

    def __init__(self, mesh_device: ttnn.MeshDevice, layout: HybridLayout) -> None:
        self.rows, self.padded_len = layout.aligned_rows(tuple(mesh_device.shape)[SP_AXIS])

    def pack(self, x: torch.Tensor) -> torch.Tensor:
        """`[N, ...]` logical rows -> `[padded, ...]`, zeros elsewhere."""
        out = torch.zeros(self.padded_len, *x.shape[1:], dtype=x.dtype)
        out[self.rows] = x
        return out

    def unpack(self, x: torch.Tensor) -> torch.Tensor:
        return x[self.rows]

    def upload_hidden(self, x: torch.Tensor, mesh_device: ttnn.MeshDevice) -> ttnn.Tensor:
        """`[N, hidden]` -> `[1, 1, padded, hidden]`, rows fractured on SP and hidden on TP."""
        x = self.pack(x)
        return tensor.from_torch(
            x.reshape(1, 1, *x.shape), device=mesh_device, dtype=ttnn.bfloat16, mesh_axes=[None, None, SP_AXIS, TP_AXIS]
        )

    def download_hidden(self, x: ttnn.Tensor) -> torch.Tensor:
        out = tensor.to_torch(x, mesh_axes=[None, None, SP_AXIS, TP_AXIS]).float()
        return self.unpack(out.reshape(out.shape[-2], out.shape[-1]))

    def upload_rope(self, tables, mesh_device: ttnn.MeshDevice) -> list[ttnn.Tensor]:
        return [
            tensor.from_torch(
                self.pack(t).reshape(1, 1, self.padded_len, -1),
                device=mesh_device,
                dtype=ttnn.float32,
                mesh_axes=[..., SP_AXIS, None],
            )
            for t in tables
        ]

    def upload_adaln_indices(self, indices: torch.Tensor, mesh_device: ttnn.MeshDevice) -> ttnn.Tensor:
        return tensor.from_torch(
            self.pack(indices.to(torch.int32)).reshape(1, 1, 1, self.padded_len),
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.Layout.ROW_MAJOR,
            mesh_axes=[..., None, SP_AXIS],
        )
