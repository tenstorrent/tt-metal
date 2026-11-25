# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""hy4opt (HY4_OPT_MERGE=1, default OFF): the sparse-attention column-merge scale of a PREFILL chunk (Hy4PFAttention._pf_merge_scale after the stats all-gather) as ONE JIT program (16 cores, one per token tile-row)
instead of ~25 small ttnn programs (typecast, slices, dim-0 max / sum with permutes, exp, reciprocal, one-hot select; ~420 us per layer on the 4x8 mesh, tt-opt evidence of the prefill layer subset).
Same fp32 math (the exp / reciprocal are the SFPU ones); output own16 [1,1,n,64] bf16 TILE, then the caller's permute."""
import os
import struct

import torch

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pf_merge_kernels")
f32, bf16 = ttnn.float32, ttnn.bfloat16
NC = 8  # mesh columns = sources


def _bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _cb(core_set, idx, pages, page, dt):
    return ttnn.CBDescriptor(
        total_size=pages * page,
        core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=page)],
    )


def _kernel(name, core_set, ct, rt, cfg, common):
    return ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/{name}",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=ct,
        runtime_args=rt,
        common_runtime_args=common,
        config=cfg,
    )


def enabled():
    return os.environ.get("HY4_OPT_MERGE", "0") == "1"


class MergeScale:
    def __init__(self, md, sink_logit_row, scale, n=512):
        """sink_logit_row: torch [64] fp32 (sink * scale of this layer). Built once per layer."""
        assert n % 32 == 0
        self.md, self.n, self.TR, self.scale = md, n, n // 32, float(scale)
        sl = sink_logit_row.reshape(1, 1, 64).float().expand(32, 1, 64).reshape(1, 1, 32, 64).contiguous()
        self.sl = ttnn.from_torch(
            sl, device=md, dtype=f32, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(md),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )  # [1,1,32,64] fp32 TILE: 2 tiles (heads 0..31, 32..63), every row = the sink logits
        self.oh = _onehot(md)
        self._n = 0

    def __call__(self, sg):
        """sg [8,1,n,128] bf16 TILE (gathered stats: [..,0:64] raw max, [..,64:128] sum; source-major) -> own16 [1,1,n,64] bf16 TILE"""
        md, TR = self.md, self.TR
        assert tuple(sg.shape) == (NC, 1, self.n, 128) and sg.dtype == bf16
        out = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.n, 64]), bf16, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG)
        grid = md.compute_with_storage_grid_size()
        gx = grid.x
        full, rem = divmod(TR, gx)
        rs = []
        if full:
            rs.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full - 1)))
        if rem:
            rs.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rem - 1, full)))
        cs = ttnn.CoreRangeSet(rs)
        co = [(i % gx, i // gx) for i in range(TR)]
        rt = ttnn.RuntimeArgs()
        rtw = ttnn.RuntimeArgs()
        for i, (cx, cy) in enumerate(co):
            rt[cx][cy] = [i]
            rtw[cx][cy] = [i * 2, 0]
        unp = [ttnn.UnpackToDestMode.Default] * 64
        for i in (2, 3, 4, 5, 6):  # fp32 CBs: unpack straight to dest in fp32
            unp[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, dst_full_sync_en=True)
        cfg.unpack_to_dest_mode = unp
        reader = _kernel(
            "m_reader.cpp", cs, [0, 1, 2, 3, TR] + _acc(sg) + _acc(self.sl) + _acc(self.oh), rt, ttnn.ReaderConfigDescriptor(),
            [sg.buffer_address(), self.sl.buffer_address(), self.oh.buffer_address()],
        )
        writer = _kernel(
            "w_generic.cpp", cs, [7, 2048, 1, 2, 1, 1, 0xFFFF, 0, 0] + _acc(out) + _acc(out), rtw, ttnn.WriterConfigDescriptor(),
            [out.buffer_address(), out.buffer_address()],
        )
        comp = _kernel("m_compute.cpp", cs, [0, 1, 2, 3, 4, 5, 6, 7, _bits(self.scale)], ttnn.RuntimeArgs(), cfg, [])
        cbs = [
            _cb(cs, 0, 16, 2048, bf16),
            _cb(cs, 1, 16, 2048, bf16),
            _cb(cs, 2, 2, 4096, f32),
            _cb(cs, 3, 8, 4096, f32),
            _cb(cs, 4, 1, 4096, f32),
            _cb(cs, 5, 8, 4096, f32),
            _cb(cs, 6, 1, 4096, f32),
            _cb(cs, 7, 2, 2048, bf16),
        ]
        prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
        prog.custom_program_hash = (0x4D53 << 32) | (hash((TR, _bits(self.scale))) & 0xFFFFFFFF)
        ttnn.generic_op([sg, self.sl, self.oh, out], prog)
        return out


_OH = {}


def _onehot(md):
    """[8*32, 32] fp32 TILE per device: tile s is all 1.0 when s == this device's mesh column, else 0 (device column c holds eye[c])."""
    key = id(md)
    if key not in _OH:
        eye = torch.eye(NC).reshape(NC, NC, 1, 1).expand(NC, NC, 32, 32).contiguous()  # [col c][s][32][32]
        eye = eye.reshape(NC * NC, 1, 32, 32)  # sharded over the mesh columns: device column c gets eye[c] = [8,1,32,32]
        mapper = (
            ttnn.ShardTensor2dMesh(md, dims=(None, 0), mesh_shape=tuple(md.shape))
            if int(md.shape[0]) > 1
            else ttnn.ShardTensorToMesh(md, dim=0)
        )
        _OH[key] = ttnn.from_torch(
            eye.float(), device=md, dtype=f32, layout=ttnn.TILE_LAYOUT, mesh_mapper=mapper, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
    return _OH[key]


def ts_enabled():
    return os.environ.get("HY4_OPT_TILESCALE", "0") == "1"


class TileScale:
    """HY4_OPT_TILESCALE=1 (default OFF): to_layout(out, TILE) + multiply(o_t, s_t) of Hy4AttentionPF._pf_attend as ONE program (one core per head).
    out [1,H,n,512] ROW_MAJOR bf16 (sparse SDPA partials), s [1,H,n,1] TILE bf16 (per-token merge scale) -> [1,H,n,512] TILE bf16 = out * s."""

    def __init__(self, md):
        self.md = md

    def __call__(self, out_rm, s_t):
        md = self.md
        H, n, W = int(out_rm.shape[1]), int(out_rm.shape[2]), int(out_rm.shape[3])
        assert W == 512 and n % 32 == 0 and out_rm.dtype == bf16 and out_rm.layout == ttnn.ROW_MAJOR_LAYOUT
        NR = n // 32
        dst = ttnn.allocate_tensor_on_device(ttnn.Shape([1, H, n, W]), bf16, ttnn.TILE_LAYOUT, md, ttnn.DRAM_MEMORY_CONFIG)
        gx = md.compute_with_storage_grid_size().x
        full, rem = divmod(H, gx)
        rs = []
        if full:
            rs.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full - 1)))
        if rem:
            rs.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rem - 1, full)))
        cs = ttnn.CoreRangeSet(rs)
        rt = ttnn.RuntimeArgs()
        for i in range(H):
            rt[i % gx][i // gx] = [i]
        cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=(os.environ.get("HY4_OPT_TS_FP32", "1") == "1")
        )  # fp32 dest: the product is rounded once to bf16 at pack (bit-equal to ttnn.multiply in the unit test)
        reader = _kernel(
            "t_reader.cpp", cs, [0, 1, NR, n] + _acc(out_rm) + _acc(s_t), rt, ttnn.ReaderConfigDescriptor(),
            [out_rm.buffer_address(), s_t.buffer_address()],
        )
        writer = _kernel("t_writer.cpp", cs, [3, NR] + _acc(dst), rt, ttnn.WriterConfigDescriptor(), [dst.buffer_address()])
        comp = _kernel("t_compute.cpp", cs, [0, 1, 2, 3, NR], ttnn.RuntimeArgs(), cfg, [])
        cbs = [_cb(cs, 0, 32, 2048, bf16), _cb(cs, 1, 2, 2048, bf16), _cb(cs, 2, 16, 2048, bf16), _cb(cs, 3, 32, 2048, bf16)]
        prog = ttnn.ProgramDescriptor(kernels=[reader, writer, comp], semaphores=[], cbs=cbs)
        prog.custom_program_hash = (0x5453 << 32) | (hash((H, n)) & 0xFFFFFFFF)
        ttnn.generic_op([out_rm, s_t, dst], prog)
        return dst
