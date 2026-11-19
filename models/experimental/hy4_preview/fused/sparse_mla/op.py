# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Program descriptors of the sparse-MLA piece, launched with ``ttnn.generic_op`` on one chip.

    read_rows   the row reader alone: selected packed rows -> BF16 K tiles in a tensor (reader test, read rate)
    attend      rows by id from DRAM -> partial (O, max, sum) per user and head (layout.py states the contract)
    append      one new packed row per user at a given position

Tensors (all on the chip the program runs on):
    kv    the prefill stack's packed KV storage, [slots, 1, R, 656] fp8_e4m3 ROW_MAJOR, ND-sharded in DRAM
    sel   the selection table, uint32 [1, 1, 1 + users, topk] ROW_MAJOR (layout.selection_table)
"""

from __future__ import annotations

from pathlib import Path

import ttnn
import ttnn._ttnn.program_descriptor as _pd
from models.experimental.hy4_preview.fused.sparse_mla.layout import TILE, SparseMlaConfig, sblocks

KERNEL_DIR = "models/experimental/hy4_preview/fused/sparse_mla/kernels/"
assert (Path(__file__).parent / "kernels").is_dir()

# CB ids of a reader core. cb_k has the same id and the same L1 address on the attention cores.
R_ROWS, R_K, R_SCALE, R_LAT, R_ROPE_RM, R_CTRL, R_IDX, R_HDR = range(8)


def core_set(cores) -> ttnn.CoreRangeSet:
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])


def _dm(processor, noc):
    return ttnn.DataMovementConfigDescriptor(processor=processor, noc=noc)


def _cb(cores, index, dtype, page, pages, extra=()):
    formats = [ttnn.CBFormatDescriptor(buffer_index=index, data_format=dtype, page_size=page)]
    formats += [ttnn.CBFormatDescriptor(buffer_index=i, data_format=d, page_size=page) for i, d in extra]
    return ttnn.CBDescriptor(total_size=page * pages, core_ranges=cores, format_descriptors=formats)


class SparseMla:
    def __init__(self, cfg: SparseMlaConfig, device):
        self.cfg = cfg
        self.device = device
        self.blocks = sblocks(cfg)
        grid = device.compute_with_storage_grid_size()
        for blk in self.blocks:
            for x, y in (blk.reader, *blk.attention):
                assert x < grid.x and y < grid.y, f"core ({x}, {y}) is outside the {grid.x}x{grid.y} worker grid"
        self.banks = device.dram_grid_size().x
        assert self.banks & (self.banks - 1) == 0

    # ---- shared pieces -------------------------------------------------------------------------------------
    def check_kv(self, kv):
        cfg = self.cfg
        assert kv.dtype == ttnn.fp8_e4m3 and kv.layout == ttnn.ROW_MAJOR_LAYOUT, (kv.dtype, kv.layout)
        assert tuple(kv.shape)[1:] == (1, cfg.rows_per_slot, cfg.row_bytes), tuple(kv.shape)
        spec = kv.memory_config().nd_shard_spec
        assert spec is not None and list(spec.shard_shape) == [1, 1, cfg.shard_rows, cfg.row_bytes], spec
        assert cfg.rows_per_slot % cfg.shard_rows == 0

    def _reader_named(self):
        cfg = self.cfg
        return [
            ("cb_rows", R_ROWS),
            ("cb_k", R_K),
            ("cb_scale", R_SCALE),
            ("cb_lat", R_LAT),
            ("cb_rope_rm", R_ROPE_RM),
            ("cb_ctrl", R_CTRL),
            ("cb_idx", R_IDX),
            ("cb_hdr", R_HDR),
            ("users", cfg.users),
            ("groups", cfg.groups),
            ("chunk_rows", cfg.chunk_rows),
            ("topk", cfg.topk),
            ("row_stride", cfg.row_stride),
            ("latent", cfg.latent),
            ("rope", cfg.rope),
            ("dht", cfg.dht),
            ("scale_blocks", cfg.scale_blocks),
            ("rows_per_slot", cfg.rows_per_slot),
            ("slot_stride", cfg.num_layers),
            ("banks", self.banks),
            ("shard_rows", cfg.shard_rows),
        ]

    def _reader_cbs(self, readers, k_cores):
        cfg = self.cfg
        bf16, fp32 = ttnn.bfloat16, ttnn.float32
        return [
            # two 32-row slabs of packed rows; the BF16 id is a second view of the same memory for the RoPE field
            _cb(readers, R_ROWS, ttnn.fp8_e4m3, cfg.row_stride, 2 * TILE, extra=[(R_ROPE_RM, bf16)]),
            _cb(k_cores, R_K, bf16, 2048, 2 * cfg.slabs * cfg.dht),
            _cb(readers, R_SCALE, fp32, 4096, 2 * cfg.scale_blocks),
            _cb(readers, R_LAT, bf16, 2048, cfg.vdht),
            _cb(readers, R_CTRL, bf16, 16, 4),
            _cb(readers, R_IDX, bf16, cfg.chunk_rows * 4, 1),
            _cb(readers, R_HDR, bf16, 64, 1),
        ]

    def _reader_kernels(self, readers, kv, sel, layer, fidelity=ttnn.MathFidelity.HiFi4):
        named = self._reader_named()
        rt = ttnn.RuntimeArgs()
        for b, blk in enumerate(self.blocks):
            rt[blk.reader[0]][blk.reader[1]] = [b]
        # an FP8 CB on the core requires a 32-bit DEST (program.cpp: "Fp8_e4m3 / Lf8 require fp32_dest_acc_en")
        compute = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True, math_approx_mode=False)
        modes = [_pd.UnpackToDestMode.Default] * 64
        modes[R_ROWS] = _pd.UnpackToDestMode.UnpackToDestFp32  # FP8 unpacks into a 32-bit DEST
        compute.unpack_to_dest_mode = _pd.VectorUnpackToDestMode(modes)
        return [
            ttnn.KernelDescriptor(
                kernel_source=KERNEL_DIR + "sm_reader.cpp",
                core_ranges=readers,
                compile_time_args=list(ttnn.TensorAccessorArgs(sel).get_compile_time_args()),
                named_compile_time_args=named,
                runtime_args=rt,
                common_runtime_args=[kv.buffer_address(), sel.buffer_address(), layer],
                config=_dm(ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1),
            ),
            ttnn.KernelDescriptor(
                kernel_source=KERNEL_DIR + "sm_convert.cpp",
                core_ranges=readers,
                named_compile_time_args=named,
                config=compute,
            ),
        ]

    # ---- the reader alone ------------------------------------------------------------------------------------
    def read_rows_program(self, kv, sel, out, layer: int):
        """out: [1, 1, users * topk, width] BF16 TILE in DRAM; row ``u * topk + i`` receives list entry i of
        user u (only slabs that hold a valid entry are written)."""
        cfg = self.cfg
        self.check_kv(kv)
        readers = core_set([blk.reader for blk in self.blocks])
        rt = ttnn.RuntimeArgs()
        for b, blk in enumerate(self.blocks):
            rt[blk.reader[0]][blk.reader[1]] = [b]
        kernels = self._reader_kernels(readers, kv, sel, layer)
        kernels.append(
            ttnn.KernelDescriptor(
                kernel_source=KERNEL_DIR + "sm_dump.cpp",
                core_ranges=readers,
                compile_time_args=list(ttnn.TensorAccessorArgs(sel).get_compile_time_args())
                + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
                named_compile_time_args=self._reader_named(),
                runtime_args=rt,
                common_runtime_args=[sel.buffer_address(), out.buffer_address()],
                config=_dm(ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
            )
        )
        return ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=self._reader_cbs(readers, readers))

    def read_rows(self, kv, sel, out, layer: int):
        return ttnn.generic_op([kv, sel, out], self.read_rows_program(kv, sel, out, layer))
