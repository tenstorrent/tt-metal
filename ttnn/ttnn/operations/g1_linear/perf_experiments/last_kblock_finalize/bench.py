# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolated bench: g1_linear's bias-free K-walk + last-K-block finalize, operands pre-resident in L1.

Every core of the compute grid runs the same per-core block (block_m x block_n tiles, num_k_blocks K-blocks of
block_k) num_blocks times. A's CB is backed by one K-block of A (re-delivered every K-block); B's CB is backed by
all num_k_blocks K-blocks of B (distinct per K-block); the output CB is backed by the block's output shard. No NoC
traffic: the measured device kernel duration is the compute walk alone. Reference: out_c = A_c @ sum_kb B_c[kb].
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import ttnn

KDIR = Path(__file__).parent / "kernels"
CB_A, CB_B, CB_OUT, CB_P = 0, 1, 16, 24
TILE = 32

VARIANTS = {
    "floor": 0,
    "helper": 1,
    "stream": 2,
    "tailcopy": 3,
    "reload": 4,
    "reload_lite": 5,
    "reload_direct": 6,
    "reload_direct_pf": 7,
    "reload_pf": 8,
    "reload_tile": 9,
    "reload_tile_pf": 10,
}
# "<variant>_u2d": the same kernel with the fp32 partials CB tagged UnpackToDestFp32 (copy_tile unpacks the partials
# straight into DEST: exact fp32 instead of the Tf32 SrcA path). Only the copy_tile-based reloads / copies use it.
U2D_OK = ("stream", "tailcopy", "reload", "reload_pf")
for _v in U2D_OK:
    VARIANTS[_v + "_u2d"] = VARIANTS[_v]


@dataclass(frozen=True)
class Cfg:
    sb_h: int = 1
    sb_w: int = 3
    m_sb: int = 4  # in0_num_subblocks
    n_sb: int = 1  # in1_num_subblocks
    block_k: int = 32
    nkb: int = 5
    b_dtype: object = ttnn.bfloat4_b
    fidelity: object = ttnn.MathFidelity.LoFi
    fp32_dest: bool = True
    nblocks: int = 1
    dm_delay: int = 0  # reader wall-clock cycles before each K-block delivery (DM-bound emulation)
    wr_delay: int = 0  # writer wall-clock cycles per output row group (DRAM write emulation)
    act: int = 0  # 0 none, 1 relu, 2 silu, 3 gelu (exact erf) -- on the final pack
    transpose_b: bool = False  # the matmul's in1 in-tile transpose (the op's transpose_b)

    @property
    def block_m(self):
        return self.m_sb * self.sb_h

    @property
    def block_n(self):
        return self.n_sb * self.sb_w

    @property
    def p_dtype(self):
        return ttnn.float32 if self.fp32_dest else ttnn.bfloat16


def grid(device):
    g = device.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))]), g.x * g.y


def _hs(crs, h, w):
    return ttnn.create_sharded_memory_config(
        shape=(h, w),
        core_grid=crs,
        strategy=ttnn.ShardStrategy.HEIGHT,
        orientation=ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def make_inputs(device, cfg: Cfg, seed=0):
    import torch  # local: no global torch import under ttnn/

    crs, ncores = grid(device)
    torch.manual_seed(seed)
    am, ak = cfg.block_m * TILE, cfg.block_k * TILE
    bk, bn = cfg.nkb * cfg.block_k * TILE, cfg.block_n * TILE
    # A's CB holds TWO K-blocks (A0 for even K-blocks, A1 for odd), as the op's depth-2 operand CBs: the reader
    # runs one K-block ahead, so the K-block boundary has no reader handshake on the compute's critical path.
    A = torch.randn(ncores * 2 * am, ak)
    B = torch.randn(ncores * bk, bn) / (cfg.nkb * ak) ** 0.5
    a = ttnn.from_torch(
        A, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_hs(crs, 2 * am, ak)
    )
    b = ttnn.from_torch(B, dtype=cfg.b_dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=_hs(crs, bk, bn))
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([ncores * am, bn]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, _hs(crs, am, bn)
    )
    # reference from the device-quantized operands
    Aq = ttnn.to_torch(a).double().view(ncores, 2, am, ak)
    Bq = ttnn.to_torch(b).double()
    if cfg.transpose_b:  # every 32x32 tile transposed in place (tile order unchanged)
        kt, nt = Bq.shape[0] // TILE, bn // TILE
        Bq = Bq.view(kt, TILE, nt, TILE).permute(0, 3, 2, 1).reshape(kt * TILE, nt * TILE)
    Bq = Bq.view(ncores, cfg.nkb, ak, bn)
    # the output holds the LAST block; its first K-block is global K-block (nblocks - 1) * nkb (A slot parity)
    p0 = ((cfg.nblocks - 1) * cfg.nkb) % 2
    ref = torch.bmm(Aq[:, p0], Bq[:, 0::2].sum(1)) + torch.bmm(Aq[:, 1 - p0], Bq[:, 1::2].sum(1))
    ref = ref.reshape(ncores * am, bn)
    if cfg.act == 1:
        ref = torch.relu(ref)
    elif cfg.act == 2:
        ref = torch.nn.functional.silu(ref)
    elif cfg.act == 3:
        ref = torch.nn.functional.gelu(ref)
    return a, b, out, ref


def descriptor(device, cfg: Cfg, a, b, out, variant: str):
    crs, _ = grid(device)
    v = VARIANTS[variant]
    in0_block_tiles = cfg.block_m * cfg.block_k
    in1_block_tiles = cfg.block_k * cfg.block_n
    rg_tiles = cfg.sb_h * cfg.block_n
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "reader.cpp"),
        core_ranges=crs,
        compile_time_args=[CB_A, CB_B, in0_block_tiles, in1_block_tiles, cfg.nkb, cfg.nblocks, cfg.dm_delay],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "writer.cpp"),
        core_ranges=crs,
        compile_time_args=[CB_OUT, rg_tiles, cfg.m_sb, cfg.nblocks, 0 if variant == "floor" else 1, cfg.wr_delay],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KDIR / "compute.cpp"),
        core_ranges=crs,
        compile_time_args=[
            CB_A,
            CB_B,
            CB_OUT,
            CB_P,
            cfg.m_sb,
            cfg.n_sb,
            cfg.sb_h,
            cfg.sb_w,
            cfg.block_k,
            cfg.nkb,
            cfg.nblocks,
        ],
        defines=[("FIN_VARIANT", str(v)), ("FIN_ACT", str(cfg.act)), ("FIN_TRANSPOSE_B", str(int(cfg.transpose_b)))],
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=cfg.fidelity, fp32_dest_acc_en=cfg.fp32_dest, math_approx_mode=False
        ),
    )
    if variant.endswith("_u2d"):
        assert cfg.fp32_dest, "UnpackToDestFp32 needs the fp32 DEST"
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[CB_P] = ttnn.UnpackToDestMode.UnpackToDestFp32
        compute.config.unpack_to_dest_mode = modes
    p_tile = ttnn.tile_size(cfg.p_dtype)
    partials = ttnn.CBDescriptor(
        total_size=cfg.block_m * cfg.block_n * p_tile,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_P, data_format=cfg.p_dtype, page_size=p_tile)],
    )
    cbs = [
        ttnn.cb_descriptor_from_sharded_tensor(CB_A, a),
        ttnn.cb_descriptor_from_sharded_tensor(CB_B, b),
        ttnn.cb_descriptor_from_sharded_tensor(CB_OUT, out),
        partials,
    ]
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)


def run(device, cfg, a, b, out, variant):
    return ttnn.generic_op([a, b, out], descriptor(device, cfg, a, b, out, variant))


def metrics(got: torch.Tensor, ref: torch.Tensor):
    import torch  # local: no global torch import under ttnn/

    g, r = got.flatten().double(), ref.flatten().double()
    pcc = torch.corrcoef(torch.stack([g, r]))[0, 1].item()
    rms = ((g - r).pow(2).mean().sqrt() / r.pow(2).mean().sqrt()).item()
    return pcc, rms
