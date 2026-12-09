# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""rm_dram_multi_endpoint: host side of the experiment.

The op's RM descriptor (_create_rm_program_descriptor) is used UNCHANGED except that its reader / writer /
compute sources come from ./kernels (copies of the op's kernels; reader/writer add gen_dram_endpoint.hpp's
port re-route on the bank-run address) and extra defines select the endpoint mode per side.

EP_WR / EP_RD env (default off). "alt" node = the bank's NoC0-preferred node (dram_bank_to_noc_xy[0][bank]); the
only alternate node that is correct for NoC1 traffic (probe/; for NoC0 traffic there is none):
  off        accessor's node (baseline)
  alt        every core, every channel: alt node
  half_core  cores with odd logical index k = y*GX + x use alt for all channels, even cores the accessor node
  half_bank  channel c on core k uses alt when (k + c) is odd
  nearnoc    per (core row, channel): the node with fewer NoC1 hops on the write path (core_y - node_y) mod 12
  toggle     dynamic: alternate the two nodes on every bank-run transfer
  grad       writer only: graduate/gen_dram_endpoint.hpp (= toggle, the form proposed for the op)
"""

from __future__ import annotations

import importlib
import os
from pathlib import Path

_pd = importlib.import_module("ttnn.operations.gen_typecast.gen_typecast_program_descriptor")
_ORIG_RM = _pd._create_rm_program_descriptor
_ORIG_TILE = _pd._create_whole_tile_program_descriptor
HERE = Path(__file__).parent

# Physical NoC0 y of the two usable nodes per channel (UMD DRAM_CORES_NOC0 + soc descriptor worker_endpoint,
# confirmed by the probe: NoC1-preferred = port 1; NoC0-preferred = port 2 (ch 0, 4-7) / port 0 (ch 1-3)).
PORT_Y = [[0, 1, 11], [2, 10, 3], [9, 4, 8], [5, 7, 6], [0, 1, 11], [2, 10, 3], [9, 4, 8], [5, 7, 6]]
NOC1_PREF = [1] * 8
NOC0_PREF = [2, 0, 0, 0, 2, 2, 2, 2]
NOC_ROWS = 12
WORKER_Y0 = 2  # logical row r sits on physical row r + 2 (BH harvests columns, not rows; probe: (0,0)->1-2)


def _use_alt(mode, k, ly, c):
    if mode == "alt":
        return 1
    if mode == "half_core":
        return k & 1
    if mode == "half_bank":
        return (k + c) & 1
    if mode == "nearnoc":
        cy = ly + WORKER_Y0
        hop = lambda p: (cy - PORT_Y[c][p]) % NOC_ROWS
        return int(hop(NOC0_PREF[c]) < hop(NOC1_PREF[c]))
    raise ValueError(mode)


def _side_defines(tag, mode, gx, gy):
    if mode == "off":
        return []
    if mode == "toggle":
        return [(f"G6_EP_{tag}_MODE", "2")]
    if mode == "grad":  # graduate/gen_dram_endpoint.hpp (writer only)
        return [(f"G6_EP_{tag}_MODE", "4")]
    tbl = []
    for ly in range(gy):
        for lx in range(gx):
            k = ly * gx + lx
            m = 0
            for c in range(8):
                m |= _use_alt(mode, k, ly, c) << c
            tbl.append(m)
    return [(f"G6_EP_{tag}_MODE", "1"), (f"G6_EP_TBL_{tag}", "{" + ",".join(f"{v}u" for v in tbl) + "}")]


def _poison(output_tensor):
    """Fill launch 1's output buffer with random bytes: DRAM is not cleared between processes, so a lost write
    would otherwise read back the previous run's (correct) result and fake-pass the bit-exact check."""
    import torch
    import ttnn

    shape = tuple(output_tensor.shape)
    if output_tensor.dtype in (ttnn.uint8, ttnn.uint16, ttnn.uint32, ttnn.int32):
        val = torch.randint(0, 256, shape, dtype=torch.int32).to(torch.uint8)
    else:
        val = torch.randn(shape) * 1000
    host = ttnn.from_torch(
        val,
        dtype=output_tensor.dtype,
        layout=output_tensor.layout,
    )
    ttnn.copy_host_to_device_tensor(host, output_tensor)
    print("EP_POISONED output", shape, flush=True)


def install(wr=None, rd=None):
    wr = wr or os.environ.get("EP_WR", "off")
    rd = rd or os.environ.get("EP_RD", "off")

    def wrap(orig):
        def patched(input_tensor, output_tensor):
            g = input_tensor.device().compute_with_storage_grid_size()
            extra = [("G6_EP_GRID_X", str(g.x))] + _side_defines("WR", wr, g.x, g.y) + _side_defines("RD", rd, g.x, g.y)
            orig_dir, orig_def = _pd.KERNEL_DIR, _pd._defines
            _pd.KERNEL_DIR = HERE / "kernels"
            _pd._defines = lambda: orig_def() + extra
            _poison(output_tensor)
            import ttnn

            orig_rc, orig_wc = ttnn.ReaderConfigDescriptor, ttnn.WriterConfigDescriptor
            if os.environ.get("EP_RD_NOC1", "0") == "1":
                # Reader twin: the reader also issues on NoC1 (the only NoC with two correct nodes per bank). Both data
                # movers share NoC1 -> dynamic NoC mode (separate command buffers per RISC).
                dyn = ttnn.NOC_MODE.DM_DYNAMIC_NOC
                ttnn.ReaderConfigDescriptor = lambda: ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1, noc_mode=dyn
                )
                ttnn.WriterConfigDescriptor = lambda: ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1, noc_mode=dyn
                )
            try:
                return orig(input_tensor, output_tensor)
            finally:
                _pd.KERNEL_DIR, _pd._defines = orig_dir, orig_def
                ttnn.ReaderConfigDescriptor, ttnn.WriterConfigDescriptor = orig_rc, orig_wc

        return patched

    _pd._create_rm_program_descriptor = wrap(_ORIG_RM)
    _pd._create_whole_tile_program_descriptor = wrap(_ORIG_TILE)
    print(f"EP_INSTALL wr={wr} rd={rd}", flush=True)
