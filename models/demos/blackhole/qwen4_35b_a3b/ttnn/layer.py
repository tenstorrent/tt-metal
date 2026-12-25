# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""B4-LAYER0: decoder layers assembled at the PER-CHIP shape on ONE chip (no CCL), from the existing pieces only.

    [HC-attn read -> mixer -> (all-reduce) -> HC-attn write] + [HC-mlp read -> MoE -> (all-reduce) -> HC-mlp write]

Pieces (all merged in the base branch, none re-implemented here):
  * HC read / write      ``ttnn/fused/gr_read`` + ``gr_write`` (one program each; the rms norm is INSIDE the read)
  * GDN mixer            ``Lin`` (DRAM-sharded pipeline matmul) in-projection -> ``ttnn/fused/gdn_step`` -> ``Lin`` out-projection
  * QSA mixer            ``ttnn/qsa_stock.QsaChipStock`` (fused path: ``qsa_block`` / ``qsa_q4`` programs), projections from the files
  * MoE                  ``ttnn/fused/moe_block`` (router + shared expert + combine) around ``experts_stock`` (moe_compute)
Weights come from the b2-wconv converter output (``<root>/<unit>/<tensor>/chip<k>.tensorbin``): the first consumer of those files.

The all-reduce between a mixer and the HC write is NOT a device op here: the PCC runs emulate chip k of the TP4 design
one after the other on this chip (own weights slice, own state) and sum the 4 partials on the host (bf16, like the
reduced tensor); the perf chain feeds the un-reduced partial to the write and adds the measured all-reduce analytically.

Device processes must NOT import ``convert.store`` (it forces TT_METAL_MOCK_CLUSTER_DESC_PATH): the loader below reads
the manifest and the tensorbin files itself.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_direct, gdn_p3, gdn_wy, host_feed
from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp
from models.demos.blackhole.qwen4_35b_a3b.ttnn import moe_front_flag, page_cache, qsa_flag
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn import reset_fast
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import ar_pack
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_rows_scan
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gr_read as grr
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gr_write import gr_write
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_stock import DTYPES, dm

WEIGHTS_DEV = Path("/home/ttuser/ssinghal/qwen4_weights_dev/b4_layer0")
ROWS = 32
HIDDEN = 2048
DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


# ------------------------------------------------------------------------------------------------ converter files
class Unit:
    """One converter unit directory (``<root>/layerNN``): host tensors of chip ``k`` (replicated tensors: any chip)."""

    def __init__(self, unit: int | str, root: Path = WEIGHTS_DEV):
        self.dir = Path(root) / (f"layer{unit:02d}" if isinstance(unit, int) else unit)

    def entry(self, name: str) -> dict:
        return json.loads((self.dir / name / "manifest.json").read_text())

    def host(self, name: str, chip: int = 0):
        """The HOST ttnn tensor of the file (no device needed)."""
        e = self.entry(name)
        path = self.dir / name / e["files"][str(chip)]["file"]
        host = ttnn.load_tensor(str(path))
        page_cache.note(
            path
        )  # QWEN4_DROP_WEIGHT_CACHE: dropped from the page cache by the model build once the host tensor is gone
        return host

    def torch(self, name: str, chip: int = 0) -> torch.Tensor:
        """Dequantized torch view of the file (what the device holds)."""
        return ttnn.to_torch(self.host(name, chip))


def to_device_weight(mesh, host, k: int, n: int, *, via_torch: bool = False):
    """A converter weight file ``[K, N]`` on the chip in the DRAM-sharded bank layout of ``decode_matmul`` (the manifest's
    ``dram_sharded_weight``). ``via_torch`` = dequantize and re-pack (fallback if ``to_device`` rejects the layout)."""
    mc = dm.dram_sharded_weight_memory_config(mesh, k, n)
    if via_torch:
        raise NotImplementedError  # filled in only if to_device fails (see RESULT.md)
    return ttnn.to_device(ttnn.reshape(host, (1, 1, k, n)), mesh, memory_config=mc)


class Lin:
    """Stock DRAM-sharded decode linear, M = 32, weight from a converter file, multi-core pipeline (b2-hcdense configs)."""

    def __init__(
        self, mesh, host_w, dtype_name: str, nc: int, readers: int, ibw: int | None = None, fidelity: str | None = None
    ):
        k, n = int(host_w.shape[-2]), int(host_w.shape[-1])
        self.k, self.n, self.mesh = k, n, mesh
        self.w = to_device_weight(mesh, host_w, k, n)
        self.act_mc, pc = dm.dram_sharded_matmul_configs(mesh, k, n, num_cores=nc)
        self.pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=ibw or pc.in0_block_w,
            per_core_M=1,
            per_core_N=pc.per_core_N,
            fused_activation=None,
            num_workers_per_dram_bank=readers,
            use_multicore_pipeline=True,
        )
        fid = fidelity or dm.dense_math_fidelity_name(DTYPES[dtype_name])
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=getattr(ttnn.MathFidelity, fid),
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )

    def shard(self, x):
        return ttnn.to_memory_config(x, self.act_mc)

    def __call__(self, xs):
        """``xs`` already in ``act_mc`` -> ``[1,1,32,N]`` bf16 L1 width-sharded."""
        return ttnn.linear(
            xs,
            self.w,
            program_config=self.pc,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            dtype=ttnn.bfloat16,
            compute_kernel_config=self.ckc,
        )


# ------------------------------------------------------------------------------------------------ hyper-connection
class Hc:
    """HC read / write of one sub-block (``attn`` or ``mlp``) of a unit, replicated residual ``[1,4,32,2048]`` bf16."""

    def __init__(self, mesh, unit: Unit, which: str, layout: grr.Layout, wdtype: str = "bf16"):
        host_w = {
            "norm_scale": unit.torch(f"{which}_norm_scale").float().reshape(1, 1, 1, -1),
            "down_inject": unit.torch(f"{which}_down_inject").float(),
            "up": unit.torch(f"{which}_up").float(),
        }
        self.state = grr.prepare(mesh, host_w, wdtype)
        self.layout, self.mesh = layout, mesh
        self.gate_rows = None  # live rows (a prefix of the tile) of the gate's SFPU ops, None = the whole tile (QWEN4_HC_GATE_ROWS, ``ConverterLayer.set_hc_live_rows``)

    def read(self, residual, block_memory=None, absorb=None, rnew_memory=None, inplace=False):
        """-> (block [1,1,32,2048] bf16 TILE, coef [1,1,1,128] bf16 RM); with ``absorb=(reduced, coef_prev)`` also the new residual (3-tuple)."""
        return grr.gr_read(
            residual,
            self.state,
            layout=self.layout,
            block_memory=block_memory,
            absorb=absorb,
            rnew_memory=rnew_memory,
            inplace=inplace,
            gate_rows=self.gate_rows,
        )

    def write(self, block_output, residual, coef, memory_config=None):
        return gr_write(block_output, residual, coef, memory_config=memory_config)


# ------------------------------------------------------------------------------------------------ GDN mixer (one TP4 shard)
class GdnShard:
    """One chip-slice (head shard ``chip`` of 4) of the GDN mixer: in-projection -> ``gdn_step`` -> out-projection.

    State per shard: fp32 recurrent ``[rows, 8, 128, 128]`` (updated in place) and the 4-slot conv ring (L1), exactly as the
    oracle's ``initial_state`` (zeros) unless ``init`` carries something else. ``rows`` = the live users B (default the 32-row tile): the state,
    the ring slots and ``gdn_step`` run on lanes 0..B-1 only; the output tile stays 32 rows and its dead rows are zero (the kernel never
    writes them), so the out-projection of a dead row is exactly 0. The ring list rotates host-side every step
    (``phase = step % 4``); a trace is valid for one phase.

    Flags (one change per process, see tests/perf/layer): ``proj_direct`` = gdn_step reads the in-projection's sharded output
    as is (no to_memory_config); ``out_direct`` = gdn_step writes straight into the out-projection's activation shard;
    ``aux`` = placement of ring / taps (L1 is the b2-gdn final config)."""

    packed_taps = None  # E1 (QWEN4_GDN_TAPS_PACKED): set in __init__; the class default keeps shards built without __init__ (host test fakes) on the plain taps

    def __init__(
        self,
        mesh,
        unit: Unit,
        chip: int,
        *,
        proj_direct: bool = False,
        out_direct: bool = False,
        aux=L1,
        out_mem=L1,
        init_state: torch.Tensor | None = None,
        in_chip: int | None = None,
        out_chip: int | None = None,
        rows: int = ROWS,
        direct: int = 0,
        out_direct_buf=None,
    ):
        """``in_chip`` / ``out_chip``: take the in-/out-projection files of ANOTHER chip (mutation sanity: swapped slices).
        ``direct`` = ``gdn_direct`` bitmask for ``mixer`` only (HC: the block arrives in the in-projection's activation shard, PROJ, OUT); ``out_direct_buf`` =
        the ONE zero-initialised out-projection-shard buffer the GDN layers of a model share (allocated here if None).
        """
        if not 1 <= rows <= ROWS:
            raise ValueError(f"GdnShard rows (live users) must be 1..{ROWS}, got {rows}")
        self.mesh, self.chip, self.rows = mesh, chip, rows
        self.proj_direct, self.out_direct = proj_direct, out_direct
        rep = ttnn.ReplicateTensorToMesh(mesh)
        up = lambda t, dtype, mem=DRAM: ttnn.from_torch(  # noqa: E731
            t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=mem, mesh_mapper=rep
        )
        self.w_in = Lin(mesh, unit.host("gdn_in", chip if in_chip is None else in_chip), "bf8", nc=32, readers=2)
        self.w_out = Lin(mesh, unit.host("gdn_out", chip if out_chip is None else out_chip), "bf8", nc=16, readers=2)
        taps = unit.torch("gdn_conv_taps", chip).bfloat16().reshape(4, D.QKV_WIDTH)
        self.taps = [up(taps[i].reshape(1, 1, 1, -1), ttnn.bfloat16, aux) for i in range(4)]
        self.packed_taps = (
            gs.pack_taps(self.taps) if gs.taps_packed_enabled() else None
        )  # E1 (QWEN4_GDN_TAPS_PACKED=1, default off): once at load, never inside a trace capture; the original taps stay (prefill, other paths)
        dt = up(unit.torch("gdn_dt_bias", chip).float().reshape(1, 1, 1, -1), ttnn.float32)
        na = up(unit.torch("gdn_neg_exp_A", chip).float().reshape(1, 1, 1, -1), ttnn.float32)
        self.constants = gs.constant_tiles(mesh, dt, na)
        self.norm = up(unit.torch("gdn_norm", chip).bfloat16().reshape(1, 1, 1, -1), ttnn.bfloat16)
        self.ring = [up(torch.zeros(1, 1, rows, D.QKV_WIDTH), ttnn.bfloat16, aux) for _ in range(4)]
        state = torch.zeros(rows, D.HEADS, D.HEAD_DIM, D.HEAD_DIM) if init_state is None else init_state
        self.state = gdn_p3.alloc_state(mesh, rows, init_state) if gdn_p3.enabled() else up(state, ttnn.float32)
        self.out_mc = self.w_out.act_mc if out_direct else out_mem
        if rows == ROWS:
            self.out = fp.allocate((1, 1, ROWS, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, self.out_mc)
        else:  # dead rows rows..31 are never written by gdn_step: zero them once (an uninitialised tile row could hold NaN / Inf)
            self.out = ttnn.from_torch(
                torch.zeros(1, 1, ROWS, D.VALUE_WIDTH), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                memory_config=self.out_mc,
            )  # fmt: skip
        self.direct = direct
        if (
            direct & gdn_direct.OUT
        ):  # shared by every layer (scratch: written by gdn_step, consumed by the out-projection at once); dead rows stay zero
            self.out_d = out_direct_buf
            if self.out_d is None:
                self.out_d = up(torch.zeros(1, 1, ROWS, D.VALUE_WIDTH), ttnn.bfloat16, self.w_out.act_mc)

    def reset(self, init_state: torch.Tensor | None = None):
        if (
            init_state is None and reset_fast.device()
        ):  # QWEN4_RESET=device: the zero state and ring written on the device into the same buffers
            reset_fast.zero_(self.state)
            for slot in self.ring:
                reset_fast.zero_(slot)
            self._zero_chunk()
            return
        rows = self.rows
        state = torch.zeros(rows, D.HEADS, D.HEAD_DIM, D.HEAD_DIM) if init_state is None else init_state
        if gdn_p3.enabled():
            gdn_p3.write_state(self.state, rows, init_state)
        else:
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(state, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT), self.state
            )
        zero = ttnn.from_torch(torch.zeros(1, 1, rows, D.QKV_WIDTH), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        for slot in self.ring:
            ttnn.copy_host_to_device_tensor(zero, slot)
        self._zero_chunk()

    def _zero_chunk(self):
        """``QWEN4_WIDE_GDN=chunk`` (``enable_chunk``): a fresh sequence starts from a zero conv history in the stacked ring (the pending records need no reset: the commit table's lane word 0 means no replay)."""
        t = getattr(self, "ring_stack", None)
        if t is None:
            return
        if reset_fast.device():
            reset_fast.zero_(t)
            return
        zero = ttnn.from_torch(torch.zeros(tuple(t.shape)), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(zero, t)

    def state_host(self) -> torch.Tensor:
        """The recurrent state on the host, lane-major ``[rows, 8, 128, 128]`` fp32 (either layout)."""
        return (
            gdn_p3.read_state(self.state)
            if gdn_p3.enabled()
            else download(self.state, (self.rows, D.HEADS, D.HEAD_DIM, D.HEAD_DIM))
        )

    def project(self, block, block_is_act: bool = False, proj_direct: bool | None = None):
        """in-projection: ``block`` [1,1,32,2048] bf16 TILE -> the fused row [1,1,32,3136] (q|k|v|z|a|b) bf16, L1.  A block that is already in the
        activation shard (``Hc.read(block_memory=act_mc)``, QWEN4_GDN_DIRECT HC) is used as is."""
        block_is_act = block_is_act or block.memory_config() == self.w_in.act_mc
        xs = block if block_is_act else self.w_in.shard(block)
        y = self.w_in(xs)
        if not block_is_act:
            ttnn.deallocate(xs)
        if self.proj_direct if proj_direct is None else proj_direct:
            return y
        proj = ttnn.to_memory_config(y, L1)
        ttnn.deallocate(y)
        return proj

    def step(self, proj, phase: int, out=None, state_in=None, state_out=None, **kw):
        """``gdn_step`` on the carried ring / state (``phase`` = decode position mod 4 selects the ring rotation); the gated
        output lands in ``self.out`` (or ``out``); consumes ``proj``.  ``state_in`` / ``state_out`` (L-A, ``QWEN4_GDN_SNAPOUT``): read the state from
        ``state_in`` (default ``self.state``) and write the new one to ``state_out`` (default: in place over ``state_in``).  ``kw``: ``_run``'s L-B arguments.
        """
        r = self.ring
        self._run(
            proj,
            [r[(phase + 1) % 4], r[(phase + 2) % 4], r[(phase + 3) % 4]],
            r[phase % 4],
            out,
            state_in,
            state_out,
            **kw,
        )

    def _run(
        self,
        proj,
        hist,
        write,
        out=None,
        state_in=None,
        state_out=None,
        in_row_base=None,
        out_row_base=None,
        keep=False,
    ):
        """``gdn_step``: reads the three conv history rows ``hist`` (oldest first), writes the current row to ``write``; consumes ``proj`` (``keep``: a second
        call reads it too).  ``in_row_base`` / ``out_row_base`` (L-B, ``QWEN4_GDN_ROWBASE``): lane L reads projection row L + in_row_base and writes out row L + out_row_base.
        """
        # B < 32 live users: the kernel derives its lane count from the projection's LOGICAL rows. ttnn.reshape with an explicit
        # padded shape (32 rows kept) is a zero-copy view of the same tiles (reshape.cpp: volume-mismatch TILE view branch)
        w = proj.shape[-1]
        rows_kw = {}
        if self.rows == ROWS:
            rows_view = proj
        elif (
            proj.memory_config().is_sharded()
        ):  # a sharded projection (QWEN4_GDN_DIRECT PROJ): no reshape view, the lane count goes in explicitly
            rows_view, rows_kw = proj, dict(rows=self.rows)
        else:
            rows_view = ttnn.reshape(proj, ttnn.Shape([1, 1, self.rows, w]), ttnn.Shape([1, 1, ROWS, w]))
        if (
            state_out is not None
        ):  # L-A (QWEN4_GDN_SNAPOUT): the new state goes to another tensor; the default call is unchanged
            rows_kw["recurrent_out"] = state_out
        if self.packed_taps is not None:  # E1 (QWEN4_GDN_TAPS_PACKED)
            rows_kw["packed_taps"] = self.packed_taps
        if in_row_base is not None:  # L-B (QWEN4_GDN_ROWBASE)
            rows_kw["in_row_base"] = in_row_base
        if out_row_base is not None:
            rows_kw["out_row_base"] = out_row_base
        gs.run(rows_view, hist, write, self.taps, self.constants, self.norm, self.state if state_in is None else state_in, self.out if out is None else out, **rows_kw)  # fmt: skip
        if not keep:
            ttnn.deallocate(proj)

    def out_project(self, src=None, out_direct: bool | None = None, pack=None):
        """out-projection of ``self.out`` (or ``src``) -> the shard's PARTIAL [1,1,32,2048] bf16, L1 interleaved.
        ``pack`` = B live users (``QWEN4_AR_PACK``): the trailing copy is ``ar_pack.pack_copy`` and the result the packed payload [1,1,32,64 B].
        """
        out_direct = self.out_direct if out_direct is None else out_direct
        gated = self.out if src is None else src
        gated = gated if out_direct else ttnn.to_memory_config(gated, self.w_out.act_mc)
        o = self.w_out(gated)
        if not out_direct:
            ttnn.deallocate(gated)
        partial = ar_pack.pack_copy(o, pack, L1) if pack else ttnn.to_memory_config(o, L1)
        ttnn.deallocate(o)
        return partial

    def mixer(self, block, phase: int, block_is_act: bool = False, pack=None):
        """``block`` -> the shard's PARTIAL [1,1,32,2048] bf16 (L1): project -> gdn_step -> out_project (``pack``: see there)."""
        d = self.direct  # gdn_direct bitmask; 0 = the old chain exactly
        proj = self.project(block, block_is_act, proj_direct=bool(d & gdn_direct.PROJ) or self.proj_direct)
        if d & gdn_direct.OUT:
            self.step(proj, phase, out=self.out_d)
            return self.out_project(self.out_d, out_direct=True, pack=pack)
        self.step(proj, phase)
        return self.out_project(pack=pack)

    @property
    def act_mc(self):
        return self.w_in.act_mc

    # ---- WP2 (MTP k=1, naive): two rows per user = the x row (lane u) and the draft row d (lane B+u) of one 32-row tile -------------------------
    def enable_rows2(self, shift, out2):
        """``shift`` = ``mtp_rows.RowShift`` (B lanes up / down), ``out2`` = the scratch ``gdn_step`` output shared by every GDN layer. Allocates the
        S1 snapshot (state after the x row) with the state's own layout. Call before any trace capture."""
        self.shift, self.out2 = shift, out2
        self.snap = (
            gdn_p3.alloc_state(self.mesh, self.rows)
            if gdn_p3.enabled()
            else ttnn.from_torch(
                torch.zeros(self.rows, D.HEADS, D.HEAD_DIM, D.HEAD_DIM), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                device=self.mesh, memory_config=DRAM, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )
        )  # fmt: skip

    def mixer_rows2(self, block, phase: int):
        """Naive 2-row GDN (``gdn_two_rows``; WP1's serial kernel replaces the body): ``gdn_step`` on the x rows (lanes 0..B-1) at ring phase ``phase``, snapshot of
        the state (S1), ``gdn_step`` on the d rows moved to lanes 0..B-1 at ``phase + 1``; the two outputs are merged back to rows 0..B-1 | B..2B-1.
        After the call the state is S2 (the d row accepted); ``restore_rows2`` puts S1 back (rejected). The ring needs no rollback: the next
        step's phase (``phase + 1`` after a reject) never reads the slot the d row wrote."""
        proj = self.project(block)
        if gs.rowbase_enabled():
            return self._rowbase_pair(proj, lambda p, n, **kw: self.step(p, phase + n - 1, **kw))
        proj2 = self.shift.up(proj)
        if (
            gs.snapout_enabled()
        ):  # L-A: S0 -> snap (= S1), then snap -> state (= S2); no snapshot copy (state S2, snap S1 as below)
            self.step(proj, phase, state_out=self.snap)
            self.step(proj2, phase + 1, out=self.out2, state_in=self.snap, state_out=self.state)
        else:
            self.step(proj, phase)
            ttnn.copy(self.state, self.snap)
            self.step(proj2, phase + 1, out=self.out2)
        lo = self.shift.down(self.out2)
        both = ttnn.add(self.out, lo, memory_config=self.out_mc)
        ttnn.deallocate(lo)
        res = self.out_project(both)
        if self.out_direct:
            pass
        else:
            ttnn.deallocate(both)
        return res

    def _rowbase_pair(self, proj, run):
        """L-B (``QWEN4_GDN_ROWBASE``): the x-row call, the S1 snapshot (a copy, or written by call 1 under L-A), then the d-row call on the SAME projection with
        ``in_row_base = out_row_base = B``: the kernel reads the d rows as lanes 0..B-1 and writes its gated rows to rows B..2B-1 of ``self.out`` (dead rows were zeroed at
        allocation and stay zero), so ``shift.up`` / ``shift.down`` / ``add`` are not run.  ``run(proj, n, **kw)`` makes call ``n`` (1 or 2); consumes ``proj``.
        """
        b = self.rows
        if gs.snapout_enabled():
            run(proj, 1, state_out=self.snap, keep=True)
            run(proj, 2, state_in=self.snap, state_out=self.state, in_row_base=b, out_row_base=b)
        else:
            run(proj, 1, keep=True)
            ttnn.copy(self.state, self.snap)
            run(proj, 2, in_row_base=b, out_row_base=b)
        return self.out_project()

    def restore_rows2(self):
        ttnn.copy(self.snap, self.state)

    # ---- WP2b (per-user advance): the conv ring has ROLES instead of a rotation, so lanes at different positions share one program ---------------------
    def enable_v2(self, v2):
        """``v2`` = ``mtp_v2.V2Ctx``.  Roles: ``ring[0..2]`` = the conv history rows t-3, t-2, t-1 of every lane, ``ring[3]`` = scratch W1 (the x row's current row), ``w2`` =
        scratch W2 (the d row's).  S1 snapshot as in V1.  ``commit`` moves each lane's roles by 1 or 2 positions by its accept flag, in place.
        """
        self.enable_rows2(v2.shift, v2.out2)
        self.v2 = v2
        self.w2 = ttnn.from_torch(
            torch.zeros(1, 1, self.rows, D.QKV_WIDTH),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            memory_config=DRAM if os.environ.get("QWEN4_GDN_W2_L1") is None else self.ring[0].memory_config(),
        )  # fmt: skip  (DRAM: 30 more L1 ring buffers clash with the CB region of some kernels)

    def mixer_v2(self, block):
        """Two rows per user (x row lane u, d row lane B + u): the V1 2-row GDN on the role-keyed ring.  After the call the state is S2 and the roles are
        un-committed (``commit`` after the accept flags are known)."""
        if gdn_wy.enabled():  # K1 (QWEN4_GDN_WY): one launch for both rows
            return self.mixer_wy(block, 2)
        a, b, c, w1 = self.ring
        proj = self.project(block)
        if gs.rowbase_enabled():
            hist, write = ([a, b, c], [b, c, w1]), (w1, self.w2)
            return self._rowbase_pair(proj, lambda p, n, **kw: self._run(p, hist[n - 1], write[n - 1], **kw))
        proj2 = self.shift.up(proj)
        if (
            gs.snapout_enabled()
        ):  # L-A: S0 -> snap (= S1), then snap -> state (= S2); no snapshot copy; afterwards state = S2, snap = S1 exactly as below
            self._run(proj, [a, b, c], w1, state_out=self.snap)
            self._run(proj2, [b, c, w1], self.w2, out=self.out2, state_in=self.snap, state_out=self.state)
        else:
            self._run(proj, [a, b, c], w1)
            ttnn.copy(self.state, self.snap)
            self._run(proj2, [b, c, w1], self.w2, out=self.out2)
        lo = self.shift.down(self.out2)
        both = ttnn.add(self.out, lo, memory_config=self.out_mc)
        ttnn.deallocate(lo)
        res = self.out_project(both)
        if not self.out_direct:
            ttnn.deallocate(both)
        return res

    def mixer_wy(self, block, r: int):
        """K1 (``QWEN4_GDN_WY=1``, ``ttnn/gdn_wy.py``): ``r = k + 1`` rows per user in ONE ``gdn_step`` launch. The projection already has row s * B + u = user u, slot s
        (the V2 / Vk layout); the kernel writes the gated rows to lane s * B + u of ``self.out`` (no shift / add), updates the state in place to S_r and fills the snapshots
        S_1 .. S_{r-1} the commit rolls back to. Roles: history [A, B, C], writes W1 .. W_r (``self.ring[3]``, then ``self.w2`` or ``self.wk``).
        ``QWEN4_GDN_ROWS_SCAN=1`` selects the separate Qwen4 scan builder below; with it unset this legacy path is unchanged.
        """
        if gdn_rows_scan.enabled():
            return self.mixer_rows_scan(block, r)
        if gs.rowbase_enabled():
            raise ValueError("QWEN4_GDN_WY replaces QWEN4_GDN_ROWBASE (the kernel moves the rows itself): unset one")
        gdn_wy.require(gs, self.rows, r)
        a, b, c, w1 = self.ring
        extra = [self.w2] if r == 2 and not hasattr(self, "wk") else self.wk
        snaps = getattr(self, "snaps", [self.snap])
        if len(extra) != r - 1 or len(snaps) != r - 1:
            raise ValueError(
                f"mixer_wy at r = {r} needs {r - 1} extra write roles and snapshots, this shard has {len(extra)} / {len(snaps)}"
            )
        proj = self.project(block)
        view = ttnn.reshape(
            proj, ttnn.Shape([1, 1, self.rows * r, proj.shape[-1]]), ttnn.Shape([1, 1, ROWS, proj.shape[-1]])
        )
        kw = dict(rows=self.rows, rpu=r, wextra=extra, snaps=snaps)
        if self.packed_taps is not None:  # E1 (QWEN4_GDN_TAPS_PACKED)
            kw["packed_taps"] = self.packed_taps
        gs.run(view, [a, b, c], w1, self.taps, self.constants, self.norm, self.state, self.out, **kw)
        ttnn.deallocate(proj)
        return self.out_project()

    def mixer_rows_scan(self, block, r: int):
        """Default-off TP4 scan: one fused body, direct P3 snapshots/final state, raw W1..WR and gated rows.

        Unlike ``mixer_vk``'s serial path this performs no RowShift, state copy or gated-row add. ``commit_vk`` remains
        the sole advance/rollback implementation and consumes the same role and snapshot objects after this returns.
        """
        if gdn_wy.enabled():
            raise ValueError(f"{gdn_rows_scan.ENV} and {gdn_wy.ENV} are mutually exclusive: select exactly one scan")
        if gs.rowbase_enabled():
            raise ValueError(f"{gdn_rows_scan.ENV} replaces {gs.ROWBASE_ENV}: unset one")
        if not gdn_p3.enabled():
            raise ValueError(f"{gdn_rows_scan.ENV} requires the P3 head-major state ({gdn_p3.ENV}=1)")
        gdn_rows_scan.check_rows(self.rows, r)
        seq = self._seq(r - 1)
        snaps = getattr(self, "snaps", [self.snap])
        if len(seq) != r + 3 or len(snaps) != r - 1:
            raise ValueError(
                f"{gdn_rows_scan.ENV}: r={r} needs {r} write roles and {r - 1} snapshots, got {len(seq) - 3} / {len(snaps)}"
            )
        proj = self.project(block)
        view = ttnn.reshape(
            proj, ttnn.Shape([1, 1, self.rows * r, proj.shape[-1]]), ttnn.Shape([1, 1, ROWS, proj.shape[-1]])
        )
        gdn_rows_scan.run(
            view,
            seq[:3],
            seq[3:],
            self.taps,
            self.constants,
            self.norm,
            self.state,
            snaps,
            self.out,
            lanes=self.rows,
            rows=r,
        )
        ttnn.deallocate(proj)
        return self.out_project()

    # ---- WP6 (MTP k >= 2): k + 1 rows per user, roles seq = [A, B, C, W1 .. W(k+1)], snapshots S1 .. Sk (``ttnn/mtp_k.py`` documents the semantics) -----------------
    def enable_vk(self, vk):
        """``vk`` = ``mtp_vk.VkCtx``.  Allocates the scratch roles W2 .. W(k+1) (DRAM, like W2 of V2) and the snapshots S2 .. Sk (S1 = ``enable_rows2``'s ``snap``)."""
        self.enable_rows2(vk.rs, vk.out2)
        self.vk, self.k = vk, vk.k
        z = lambda: ttnn.from_torch(  # noqa: E731
            torch.zeros(1, 1, self.rows, D.QKV_WIDTH), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh, memory_config=DRAM
        )  # fmt: skip
        self.wk = [z() for _ in range(vk.k)]  # W2 .. W(k+1)
        self.snaps = [self.snap] + [
            gdn_p3.alloc_state(self.mesh, self.rows)
            if gdn_p3.enabled()
            else ttnn.from_torch(
                torch.zeros(self.rows, D.HEADS, D.HEAD_DIM, D.HEAD_DIM),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh,
                memory_config=DRAM,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            )  # fmt: skip
            for _ in range(vk.k - 1)
        ]  # S1 .. Sk

    def _seq(self, k=None):
        """The role pages of a round of ``k + 1`` rows: ``[A, B, C, W1 .. W(k+1)]``; ``k`` < the built ``self.k`` = a narrower round of the K-H wide model (a prefix of the same pages)."""
        a, b, c, w1 = self.ring
        return [a, b, c, w1] + (self.wk if k is None else self.wk[:k])

    def mixer_vk(self, block, k=None):
        """k + 1 rows per user (row j of user u in lane j B + u): step j reads ``seq[j .. j+2]``, writes ``seq[j+3]``; the state after row j is copied to S_{j+1} (j < k); the d rows
        of group j are moved to lanes 0..B-1 (``up_j``) and the outputs merged back (``down_j``).  After the call the state is S_{k+1}, the roles are un-committed.
        """
        k = self.k if k is None else k
        if gdn_rows_scan.enabled():  # default-off TP4 scan: direct state/snapshots/roles, commit_vk unchanged
            return self.mixer_rows_scan(block, k + 1)
        if gdn_wy.enabled():  # K1 (QWEN4_GDN_WY): one launch for all k + 1 rows
            return self.mixer_wy(block, k + 1)
        seq = self._seq(k)
        rs = self.vk.rs
        proj = self.project(block)
        projs = [rs.up(j, proj) for j in range(1, k + 1)]  # rows of group j -> lanes 0..B-1
        self._run(proj, seq[0:3], seq[3])
        both = self.out
        for j in range(1, k + 1):
            ttnn.copy(self.state, self.snaps[j - 1])  # S_j: the state after row j - 1
            self._run(projs[j - 1], seq[j : j + 3], seq[j + 3], out=self.out2)
            lo = rs.down(j, self.out2)
            nxt = ttnn.add(both, lo, memory_config=self.out_mc)
            ttnn.deallocate(lo)
            if both is not self.out:
                ttnn.deallocate(both)
            both = nxt
        res = self.out_project(both)
        if both is not self.out and not self.out_direct:
            ttnn.deallocate(both)
        return res

    def commit_vk(self, k=None):
        """Interim where-chain (``mtp_k.chain_ring`` / ``chain_state`` are its host model): ring A' B' C' in place, in this order, then the state.  Masks: ``vk.ge[m]`` = (adv >= m) [1,1,B,1],
        ``vk.eq[m]`` = (adv == m) [1,B,1,1] (derived on device from the per-lane advance index before the layers, ``VkCtx.derive_masks``).
        """
        k = self.k if k is None else k
        seq, vk = self._seq(k), self.vk
        for dst, base in (
            (seq[0], 1),
            (seq[1], 2),
            (seq[2], 3),
        ):  # A' <- seq[1 + (adv - 1)], B' <- seq[2 + (adv - 1)], C' <- seq[3 + (adv - 1)]
            ttnn.where(vk.ge[2], seq[base + 1], seq[base], output_tensor=dst)
            for m in range(3, k + 2):
                ttnn.where(vk.ge[m], seq[base + m - 1], dst, output_tensor=dst)
        for m in range(1, k + 1):
            ttnn.where(vk.eq[m], self.snaps[m - 1], self.state, output_tensor=self.state)

    # ---- K-A (D-722): the chunked round (``QWEN4_WIDE_GDN=chunk``, ``ttnn/dfl/chunk_plan.py``): ONE ``gdn_step`` launch per layer for all W rows, V2 pending records, K-B1's PENDING commit -----------------
    def enable_chunk(self, vk):
        """``vk`` = ``mtp_wide.WideCtx``.  Allocates, BEFORE any trace capture (D-177 / D-315), what the chunked round and ``GdnCommitWide`` (PENDING mode) share: ``ring_stack`` (bf16 tile ``[1, 1, 32 (W + 3), 2048]``, DRAM, roles
        A B C W1 .. W_W) and ``rec`` (the pending records, fp32 row-major ``[B 8 MAX_W, 1, 1, 272]``, DRAM).  No per-page roles / snapshot slab (``enable_vk``'s ``wk`` / ``snaps``): ``snaps`` is None (V2 moves no state).
        ``ring[0 .. 3]`` stay the operands of the census stub's conv (the old tap path); the real kernel reads / writes ``ring_stack`` instead (KA_DESIGN.md section 13).
        """
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import chunk_plan as CP

        CP.check_shape(self.rows, vk.W)
        self.vk, self.k, self.W = vk, vk.k, vk.W
        rep = ttnn.ReplicateTensorToMesh(self.mesh)
        z = lambda shape, dtype, layout: ttnn.from_torch(  # noqa: E731
            torch.zeros(*shape), dtype=dtype, layout=layout, device=self.mesh, memory_config=DRAM, mesh_mapper=rep
        )
        self.ring_stack = z(CP.ring_stack_shape(vk.W), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.rec = z(CP.rec_shape(self.rows), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
        self.snaps = None
        self.committer = None  # ... and the committer itself (``clear_lane``: the prefill hand-off zeroes the admitted lane's replay count)
        self.table = None  # the commit table of ``GdnCommitWide`` (the real round's replay counts): ``MtpWideModel`` sets it right after it builds the committer
        self.half = getattr(
            vk, "half", None
        )  # K-V (D-796, QWEN4_GDN_TILE_LANES): the shared half-tile layout (``mtp_wide.HalfTile``: P, P^T, the 64-row out) of a multi-tile round, else None

    def mixer_chunk(self, block, w):
        """``w`` rows per user in ONE launch: in-projection -> the chunked ``gdn_step`` (``gs.chunk_round(w)``) -> out-projection.  ``gs.KERNEL_REAL`` (G-A1): the REAL round, the trunk's carrier rows ``j B + u`` are the
        kernel's rows (no permutation), the conv history is the stacked ring (``ring_stack``: roles A B C read, the round's inputs W1 .. Ww written) and the previous round's pending records are replayed by the commit table.
        False: the census stub (R = w rows per lane at tile row ``lane w + j``, the old tap path; timing only).
        """
        proj = self.project(block)
        view = ttnn.reshape(
            proj, ttnn.Shape([1, 1, self.rows * w, proj.shape[-1]]), ttnn.Shape([1, 1, ROWS, proj.shape[-1]])
        )
        kw = dict(rec=self.rec)
        if (
            self.packed_taps is not None
        ):  # E1 (QWEN4_GDN_TAPS_PACKED): the chunked round needs it (chunk_plan.check_build)
            kw["packed_taps"] = self.packed_taps
        with gs.chunk_round(w):
            if (
                gs.KERNEL_REAL
            ):  # G-A1: conv history + the round's conv inputs in the stacked ring, the replay count of every lane from the commit table
                if self.table is None:
                    raise RuntimeError(
                        "the real chunked round needs the commit table of GdnCommitWide (QWEN4_GDN_COMMIT_WIDE=1)"
                    )
                gs.run(
                    view, None, None, self.taps, self.constants, self.norm, self.state, self.out,
                    ring_stack=self.ring_stack, table=self.table, **kw,
                )  # fmt: skip
            else:
                a, b, c, w1 = self.ring
                gs.run(view, [a, b, c], w1, self.taps, self.constants, self.norm, self.state, self.out, **kw)
        ttnn.deallocate(proj)
        return self.out_project()

    def mixer_chunk_tiles(self, blocks, w):
        """K-V (D-796, B = 8 W = 8: 64 rows = 2 carrier tiles): the chunked round on the HALF-TILE layout of ``chunk_plan.half_perm_matrix`` (``QWEN4_GDN_TILE_LANES`` = TL lanes per tile, row ``j TL + u % TL`` of tile ``u // TL``).
        ``blocks`` = the carrier tiles ``[1, 1, 32, 2048]`` (compact rows ``32 t ..``) -> per tile: in-projection (M = 32, the stock ``Lin``) -> concat to the 64-row carrier projection -> ``P @`` (0/1, exact) -> ONE launch ->
        ``P^T @`` back to carrier order -> split -> out-projection per tile.  -> the carrier-tile PARTIALS.  The kernel, the state, the stacked ring, the records and the commit table are the 32-row round's (lane layouts unchanged).
        """
        h = self.half
        if h is None:
            raise RuntimeError(
                "mixer_chunk_tiles: the layer was built without the half-tile layout (QWEN4_GDN_TILE_LANES)"
            )
        if not gs.KERNEL_REAL or self.table is None:
            raise RuntimeError(
                "the half-tile round is the REAL chunked round (QWEN4_GDN_CHUNK_REAL=1, the commit table of GdnCommitWide: QWEN4_GDN_COMMIT_WIDE=1)"
            )
        projs = [self.project(b) for b in blocks]
        cat = ttnn.concat(projs, dim=2, memory_config=L1)
        for p_ in projs:
            ttnn.deallocate(p_)
        perm = ttnn.matmul(h.P, cat, memory_config=L1, dtype=ttnn.bfloat16, compute_kernel_config=h.ckc)
        ttnn.deallocate(cat)
        kw = dict(rec=self.rec)
        if self.packed_taps is not None:
            kw["packed_taps"] = self.packed_taps
        with gs.chunk_round(w, tile_lanes_=h.tl):
            gs.run(
                perm, None, None, self.taps, self.constants, self.norm, self.state, h.out,
                ring_stack=self.ring_stack, table=self.table, **kw,
            )  # fmt: skip
        ttnn.deallocate(perm)
        back = ttnn.matmul(h.PT, h.out, memory_config=L1, dtype=ttnn.bfloat16, compute_kernel_config=h.ckc)
        outs = []
        for t in range(len(blocks)):
            g = ttnn.slice(back, (0, 0, ROWS * t, 0), (1, 1, ROWS * (t + 1), int(back.shape[-1])))
            outs.append(self.out_project(g))
            ttnn.deallocate(g)
        ttnn.deallocate(back)
        return outs

    def commit(self):
        """Per lane: advanced 1 (mask ``m_adv2`` = 0): roles (t-3, t-2, t-1) <- (B, C, W1), state S1; advanced 2: (C, W1, W2), state S2 (stays)."""
        a, b, c, w1 = self.ring
        m2, m1s = self.v2.m_ring2, self.v2.m_state1
        ttnn.where(m2, c, b, output_tensor=a)
        ttnn.where(m2, w1, c, output_tensor=b)
        ttnn.where(m2, self.w2, w1, output_tensor=c)
        ttnn.where(m1s, self.snap, self.state, output_tensor=self.state)


# ------------------------------------------------------------------------------------------------ MoE (one TP4 / EP4 shard)
# B5-RINGLITE: ``moe_compute`` reads page ``linearized mesh coordinate`` of the expert mapping tensor and keeps the experts whose entry == that
# coordinate, so on a mesh of N devices the tensor is ``[N, experts]`` (one page per device) with the owner's coordinate (any other value
# elsewhere); the 1x1 form ``[1, experts]`` with 0 = local only works for device 0.  ``ttnn/mesh_slices.py`` sets this to a ``geo -> tensor`` function.
EXPERT_MAPPING = None
# B5-RINGLITE: QSA ``row0`` (= 16 * (chip // 2)) differs between the pairs of a 1x4 mesh but is baked into the chain's ops: see ``QsaShard``.  Set by
# ``ttnn/mesh_slices.py`` when the mesh holds slices of both pairs; False = the 1x1 slice model / a pair mesh (slices 0, 1: same row0).
QSA_CANONICAL_ROWS = False


class FileExperts(es.StockExperts):
    """``StockExperts`` whose packed bfp4 weights are the converter files (``to_device`` of the host tensors, no repack).

    Everything else is ``StockExperts.__init__`` verbatim (that init takes torch weights only; this copy swaps the two
    ``from_torch`` weight uploads for ``to_device``).  The converter packs with ring 8: asserted against the live chip.
    """

    def __init__(
        self,
        mesh,
        geo,
        unit: Unit,
        chip: int,
        *,
        math_fidelity=ttnn.MathFidelity.HiFi4,
        ohsd: int = 8,
        stream_only: bool = False,
    ):
        """``stream_only`` (K2 ``QWEN4_MOE_STREAM_ONLY``): the moe_compute weights are NOT uploaded (the stream path holds the only copy of the routed experts: no
        second 4.2 GB / chip); ``block_fused`` / ``block`` of this object must not run."""
        from ttnn.experimental.moe_compute_utils import (
            auto_output_width_shard_dim,
            get_weight_core_shard_maps,
            get_weight_mem_configs,
        )

        self.tail, self.route, self.sharded_out, self.ohsd = "lean", "pinned", True, ohsd
        self.mesh, self.geo, self.wdtype = mesh, geo, ttnn.bfloat4_b
        self.math_fidelity, self.fp32_dest_acc_en = math_fidelity, True
        rep = ttnn.ReplicateTensorToMesh(mesh)
        self._rep = rep
        h, n, e = geo.hidden, geo.inter, geo.local_experts
        self.w0 = self.w1 = self.w2 = None
        w01_map, w2_map, dram_crs = get_weight_core_shard_maps(mesh, h, n)
        self.ring = len(w01_map)
        meta = unit.entry("experts_w0_w1")["meta"]
        assert self.ring == meta["ring"] == 8, f"live ring {self.ring} != converter ring {meta['ring']}"
        w01_cfg, w2_cfg, _, _ = get_weight_mem_configs(1, e, h, n, w01_map, w2_map, dram_crs, has_bias=False)
        if stream_only:
            self.tt_w01 = self.tt_w2 = None
        else:
            self.tt_w01 = ttnn.to_device(unit.host("experts_w0_w1", chip), mesh, memory_config=w01_cfg)
            self.tt_w2 = ttnn.to_device(unit.host("experts_w2", chip), mesh, memory_config=w2_cfg)
        mapping = torch.ones(1, geo.global_experts, dtype=torch.int32)
        mapping[0, geo.local_lo : geo.local_lo + e] = 0
        if (
            EXPERT_MAPPING is not None
        ):  # a multi-device mesh (b5-ringlite): one mapping page per device, see ``EXPERT_MAPPING``
            mapping = EXPERT_MAPPING(geo)
        self.mapping = ttnn.from_torch(
            mapping, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM, mesh_mapper=rep
        )
        drain = ttnn.experimental.get_moe_tilize_drain_core(mesh, ohsd, auto_output_width_shard_dim(h), h)
        self.routing_l1 = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)}),
                [geo.tokens, geo.top_k],
                ttnn.ShardOrientation.ROW_MAJOR,
            ),
        )
        t, k = geo.tokens, geo.top_k
        self.x = self._up(torch.zeros(1, t, h), ttnn.bfloat16)
        self.idx = self._up(torch.zeros(1, 1, t, k, dtype=torch.int32), ttnn.uint16)
        self.scores = self._up(torch.zeros(t, 1, 1, k), ttnn.bfloat16)
        self.out_mem = DRAM
        shards = k * t // 32
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(shards - 1, 0))])
        self.out_mem = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(grid, [32, h], ttnn.ShardOrientation.ROW_MAJOR),
        )
        self.tile_mem = self.out_mem
        self.out = ttnn.from_torch(
            torch.zeros(k, t, h),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=self.out_mem,
            mesh_mapper=rep,
        )
        self.last = None
        self._reduce_ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )


def block_weights_from_files(cfg, unit: Unit, chip: int) -> mb.BlockWeights:
    """``MoeBlock``'s HF-layout ``BlockWeights`` from the converter's router / shared-expert files (dequantized; the rows of
    the shared expert that belong to OTHER chips are zero, ``MoeBlock`` slices exactly this chip's 128)."""
    big_s = cfg.shared_expert_intermediate_size
    sh = big_s // 4
    a, b = chip * sh, (chip + 1) * sh
    gu = unit.torch("shared_gate_up", chip).float()  # [H, 2 * sh] = gate_c | up_c
    gate, up = torch.zeros(big_s, cfg.hidden_size), torch.zeros(big_s, cfg.hidden_size)
    gate[a:b], up[a:b] = gu[:, :sh].t(), gu[:, sh:].t()
    down = torch.zeros(cfg.hidden_size, big_s)
    down[:, a:b] = unit.torch("shared_down", chip).float().t()
    sg = unit.torch("shared_scalar_gate", chip).float()[:, :1].t()  # column 0 live
    bf = lambda t: t.contiguous().to(torch.bfloat16)  # noqa: E731
    return mb.BlockWeights(bf(unit.torch("router", chip).float().t()), bf(gate), bf(up), bf(down), bf(sg))


def stream_weights_from_files(unit: Unit, chip: int, geo) -> tuple:
    """The chip's routed experts for the K2 stream path as (w0, w1 ``[E, H, I]``, w2 ``[E, I, H]``) bf16: the converter's moe_compute-packed bfp4 files, unpacked
    (``convert.check.unpack_experts``: lossless, the values are bfp4-representable) so that ``StreamExperts`` re-lays them out for the DRAM stream.  Host work per
    layer at build time (a converter recipe emitting the stream layout directly would remove it)."""
    from models.demos.blackhole.qwen4_35b_a3b.convert.check import unpack_experts

    ring = unit.entry("experts_w0_w1")["meta"]["ring"]
    w0, w1, w2 = unpack_experts(
        unit.torch("experts_w0_w1", chip), unit.torch("experts_w2", chip), geo.hidden, geo.inter, ring
    )
    return w0.to(torch.bfloat16), w1.to(torch.bfloat16), w2.to(torch.bfloat16)


def stream_weights_source(unit: Unit, chip: int, geo):
    """The chip's stream weights as a ``StreamWeights`` (``experts_stream/cache.py``): the bfp4 tensorbin build cache keyed by the converter files' identity (manifest
    sha256 + ckpt id + recipe), the layout / unpack code and the geometry; ``stream_weights_from_files`` runs only on a miss.
    """
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import cache

    src = {}
    for name in ("experts_w0_w1", "experts_w2"):
        e = unit.entry(name)
        f = e["files"][str(chip)]
        src[name] = dict(
            sha256=f["sha256"], bytes=f["bytes"], shape=e["shape"], dtype=e["dtype"], ckpt_id=e["ckpt_id"],
            config_sha256=e["config_sha256"], recipe=e["recipe"], recipe_version=e["recipe_version"], flags=e["flags"],
        )  # fmt: skip
    return cache.StreamWeights(
        unit.dir.name, chip, geo, src, lambda: stream_weights_from_files(unit, chip, geo),
        cache_dir=cache.default_dir(unit.dir.parent), code=(stream_weights_from_files,),
    )  # fmt: skip


class MoeShard:
    """One chip-slice of the MoE sub-block: router (replicated) + the chip's 64 experts + its 128-column shared expert."""

    def __init__(
        self,
        mesh,
        unit: Unit,
        cfg,
        chip: int,
        *,
        experts_fidelity="HiFi4",
        experts_chip: int | None = None,
        live: int | None = None,
        stream_rows: int | None = None,
    ):
        """``stream_rows`` (``QWEN4_MOE_STREAM``): the live rows (k + 1) B of the stream experts (default: the env override). ``experts_chip``: take the routed-expert files of ANOTHER chip (mutation sanity: swapped slices). ``live``: the model's live users B
        (``QWEN4_R1_FOLD``: the R1 reader builds its act tiles from the B live rows)."""
        self.chip = chip
        self.geo = es.Geo.from_config(
            cfg, ep=4, chip=chip if experts_chip is None else experts_chip
        )  # (the expert id range follows the expert files: slice-0 timing investigation)
        self.bw = block_weights_from_files(cfg, unit, chip)
        opts = moe_front_flag.block_opts(live, stream_rows)
        self.se = FileExperts(
            mesh, self.geo, unit, chip if experts_chip is None else experts_chip,
            math_fidelity=getattr(ttnn.MathFidelity, moe_front_flag.experts_fidelity(experts_fidelity)),
            stream_only=opts.stream and opts.stream_only,
        )  # fmt: skip
        self.blk = mb.MoeBlock(
            mesh,
            self.se,
            self.bw,
            chip,
            opts,
            routed_weights=stream_weights_source(unit, chip, self.geo) if opts.stream else None,
        )
        moe_front_flag.report_effective(self.blk)

    def partial(self, x, keep_routing=False):
        """x [1,1,32,2048] bf16 TILE (the HC-mlp read output) -> the chip's PARTIAL [1,1,32,2048] bf16 DRAM."""
        return self.blk.block(x, keep_routing=keep_routing)

    def partial_tiles(self, xs):
        """K-V (D-796): the HC-mlp read outputs of the 32-row tiles of a 64 / 128-row round -> the per-tile PARTIALS (``MoeBlock.block_tiles``: one front + one K-M row-group call per tile on ONE weight copy)."""
        return self.blk.block_tiles(xs)


# ------------------------------------------------------------------------------------------------ QSA mixer (one TP4 shard)
def canonical_row_perm(row0: int, lanes: int) -> torch.Tensor:
    """0/1 [32, 32] with ``(P @ x)[i] = x[order[i]]``: the pair's ``lanes`` tile rows ``row0 ..`` to rows ``0 .. lanes - 1`` (the other rows after them); ``P^T = P^-1``."""
    order = list(range(row0, row0 + lanes)) + [r for r in range(ROWS) if not row0 <= r < row0 + lanes]
    perm = torch.zeros(ROWS, ROWS)
    perm[torch.arange(ROWS), torch.tensor(order)] = 1
    return perm


class FileDense(qs.Dense):
    """``qsa_stock.Dense`` call path (to-shard, linear, to-DRAM) on a converter-file weight instead of a torch tensor."""

    def __init__(self, mesh, host_w, dtype_name: str, readers: int, nc: int, ibw: int | None = None):
        lin = Lin(mesh, host_w, dtype_name, nc, readers, ibw)
        self.k, self.n, self.w, self.act_mc, self.pc, self.ckc = lin.k, lin.n, lin.w, lin.act_mc, lin.pc, lin.ckc


def _shift_kw(shift, start: int, n: int) -> dict:
    """``rope_shift`` keyword of the table builders for the lanes ``start .. start + n`` of the tile (``shift`` None = the text path: empty)."""
    return {} if shift is None else {"rope_shift": shift[start : start + n]}


def _no_shift(shift, what: str) -> None:
    if shift is not None:
        raise NotImplementedError(
            f"{what}: per-user rope shifts (image requests) are fed by the V2 lane path (set_lane_pos) only"
        )


class QsaShard:
    """One chip-slice of the QSA mixer: chip = (pair p, kv head h) = (chip // 2, chip % 2) serves the 16 users of rows 16p..16p+15 with
    kv head h and its 8 q heads (the 4-head indexer is replicated); every other row of its partial is exactly zero, so the sum of the 4
    chip partials (= the all-reduce) is the full 32-user, 16-head mixer output.  ``ws`` = the shard's ``QsaWeights`` (norm gammas,
    config and the projection weight (dequantized converter file); the out-projection is the converter file itself (``Dense`` -> ``FileDense``).
    B live users (``live`` rows 0..B-1 of the tile): pair p serves the live ones among its rows (``live_lanes``: 16 / 16 at B=32, B / 0 at B <= 16);
    its other lanes are dead (exactly 0 out). The chain is flat in the lane count up to 16 live lanes, so the packing needs no balance.
    MTP k=1 (``rows_per_user=2``, b2-qsa WP3): lane = (user, row); ``users`` is then the users PER PAIR (8 = 16 lanes), user u of pair p owns the adjacent tile rows
    ``16 p + 2 u`` (row 0, position n) and ``16 p + 2 u + 1`` (row 1, position n + 1), ``live_total`` = B users (pair 0 first) or ``live_users`` per pair
    (balanced), per-lane positions via ``set_lane_pos`` (or ``set_pos(n, ...)`` = every user at n, n + 1). Rollback = the caller simply does not advance a
    user's position. Chain cost (layer 3, 8K, FAST set): 268.5 us at 8 users x 2 lanes (16 lanes/pair), 243.9 at 4 x 2, 241.1 at 2 x 2; the plain chain 262.6 at
    16 lanes, 240.5 at 8, 237.7 at 4: lanes, not users, set the sdpa time (dead lanes are free), so balance the users over the two pairs.
    MTP k = 2 / 3 (D-69, ``QWEN4_QSA_ROWS34=1``, ``rows_per_user`` 3 / 4): same layout with k + 1 adjacent rows per user, ``lane_row`` = ``block * pair + rpu * u + r`` (``block`` =
    ``users * rpu``), ``set_lane_pos`` takes k + 1 positions per live user (n .. n + k), ``users`` per pair = 16 // rpu (5 / 4) so a pair's lanes are <= 16 and B <= ``max_users``
    (10 / 8); the index pass is one index_tail4 program per row (+13.4 us per layer per extra row), everything else is per lane and unchanged.
    """

    paged = (
        None  # ``paged_kv.PagedKV`` (a class default: host-test fakes built with ``__new__`` never ran ``__init__``)
    )

    @staticmethod
    def check_equal_live(users: int, live_total: int | None, live_users: int | None) -> None:
        """The 1x4 mesh runs ONE program on every chip, so every pair needs the SAME live-lane count (WP4): ``live_users`` states it directly (both pairs of a mesh build get the
        same options); ``live_total`` packs pair 0 first (B <= 16: pair 1 idle), which the mesh cannot run; neither = every lane live.
        """
        if live_users is None and live_total is not None:
            per_pair = [QsaShard.live_lanes(p, users, live_total) for p in (0, 1)]
            if per_pair[0] != per_pair[1]:
                raise NotImplementedError(
                    f"QSA_CANONICAL_ROWS (1x4 mesh) needs equal live lanes on every pair (pass live_users); B={live_total} gives {per_pair} of {users}"
                )

    @staticmethod
    def chain_users(pair: int, users: int, live_total: int | None, live_users: int | None, ksplit: bool) -> int:
        """Pool users of the chain.  F-QSA (a): the K-split chain has NO dead lanes (K is picked by the live lane count and every virtual row belongs to a live lane), so
        with the flag on its pool / lanes are the live ones of this pair (B / 2 per chip = the BConfig.qsa_lanes_per_pair the K table is keyed by); a pair without live
        users, and the flag off, keep the full ``users``."""
        if not ksplit:
            return users
        n_live = (
            live_users
            if live_users is not None
            else (users if live_total is None else QsaShard.live_lanes(pair, users, live_total))
        )
        return n_live if 0 < n_live < users else users

    @staticmethod
    def lane_row(users: int, rpu: int, pair: int, user: int, row: int, canonical: bool = False) -> int:
        """Tile row of (``user`` of ``pair``, ``row``) in the lanes layout: ``block * pair + rpu * user + row`` with ``block = users * rpu`` (``users`` = the constructor's users per
        pair); ``canonical`` (1x4 mesh, row0 = 0 chain on every device) drops the pair term."""
        return rpu * user + row + (0 if canonical else users * rpu * pair)

    @staticmethod
    def max_users(rpu: int) -> int:
        """Most real users B of a lanes round (two pairs of <= 16 lanes, rows 16 p ..): B <= 2 * (16 // rpu) = 16 / 10 / 8 at rows_per_user 2 / 3 / 4 (MTP k = 1 / 2 / 3)."""
        return 2 * (ROWS // 2 // rpu)

    @staticmethod
    def live_lanes(pair: int, users: int, live_total: int) -> int:
        """Live lanes of ``pair`` (rows ``users * pair ..``) when rows 0..``live_total``-1 hold the live users."""
        return max(0, min(users, live_total - users * pair))

    def __init__(self, mesh, ws, unit: Unit | None, chip: int, *, ctx=8320, users=16, chunk=96, pad=2112, kv_mode="row", files_chip: int | None = None, live_total: int | None = None, rows_per_user: int = 1, live_users: int | None = None, paged=None, pidx=None,):  # fmt: skip
        """``files_chip``: take the projection files of ANOTHER chip (mutation sanity: swapped slices). ``live_total``: B (default all rows).
        ``rows_per_user``: 1 plain, 2 MTP k=1 (``users`` = users per pair, so ``users * rows_per_user`` = the 16 lanes of a pair).
        ``live_users``: live USERS of THIS pair (their lanes are the first ``live_users * rows_per_user`` tile rows of the pair's block), overrides ``live_total``
        (a balanced split, e.g. B / 2 per pair, needs it: ``live_total`` packs pair 0 first).
        ``paged``: a ``paged_kv.PagedKV`` (paged KV pool, 1x4 mesh feeds only): the chain's pool is the pair's flat page pool and the per-device feeds use the row map of each device's pair.
        """
        fc = chip if files_chip is None else files_chip
        self.paged = paged
        self.pidx = pidx  # ``paged_idx.PagedIdx`` (QWEN4_PAGED_IDX) or None = the static index slab
        self.rpu = rows_per_user
        self.block = (
            users * rows_per_user
        )  # tile rows of one pair's block of the full tile (16): the row0 / lane-position offsets of pair p
        users = self.chain_users(chip // 2, users, live_total, live_users, qsa_flag.live_lanes_on())
        lanes = self.lanes = users * rows_per_user  # chain lanes (tile rows of this pair's chain)
        self.chip, self.pair, self.head, self.row0 = chip, chip // 2, chip % 2, self.block * (chip // 2)
        if (
            rows_per_user > 2 and not (QSA_CANONICAL_ROWS and lanes <= ROWS) and self.row0 + lanes > ROWS
        ):  # D-69 (QWEN4_QSA_ROWS34): the pair's lanes must fit the 32-row tile (users x rpu <= 16 per pair); K-V (D-796): the 1x4 mesh's canonical chain runs row0 = 0, so a pair owning a whole 32-lane tile (B = 8 K = 7: 4 users x 8) is fine
            raise ValueError(
                f"pair {self.pair}: lanes {self.row0}..{self.row0 + lanes - 1} outside the {ROWS}-row tile"
            )
        self.global_row0 = (
            self.row0
        )  # first tile row of this pair's lanes in the full tile (row0 is 0 after the canonical-rows permutation)
        self.perm_in = self.perm_out = None
        if QSA_CANONICAL_ROWS:
            # row0 is baked into the chain's ops / kernel args, which a mesh runs SPMD: every device runs the row0 = 0 chain on a ROW-PERMUTED block
            # (this pair's users to rows 0..U-1), and its partial is permuted back.  P is a 0/1 permutation: the HiFi4 / fp32-acc matmul is exact.
            # K-V (D-796, 64-row round): a pair whose block lies past tile row 32 (pair 1 of B = 8 K = 7: rows 32..63) gets its lanes from the multi-tile composite (``enable_lanes_tiles``, permute=False);
            # the per-tile P is then never applied, so it is the identity (row0 would index outside the 32-row tile)
            perm = canonical_row_perm(0 if lanes == ROWS else self.row0, lanes)
            up = lambda t: ttnn.from_torch(  # noqa: E731
                t.reshape(1, 1, ROWS, ROWS).bfloat16().contiguous(),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=DRAM,
            )
            self.perm_in, self.perm_out = up(perm), up(perm.t())  # (P @ x)[i] = x[order[i]];  P^T = P^-1
            self._perm_ckc = ttnn.init_device_compute_kernel_config(
                mesh.arch(),
                math_fidelity=ttnn.MathFidelity.HiFi4,
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            )
            self.row0 = 0
        self.live = users if live_total is None else self.live_lanes(self.pair, users, live_total)
        if live_users is not None:
            if not 0 <= live_users <= users:
                raise ValueError(f"live_users {live_users} outside 0..{users}")
            self.live = live_users
        if QSA_CANONICAL_ROWS:
            self.check_equal_live(users, live_total, live_users)
        if paged is not None and (not QSA_CANONICAL_ROWS or users != paged.pool_users or ctx != paged.ctx):
            raise ValueError(
                f"paged KV needs the canonical-rows (1x4 mesh) chain and the pool geometry of PagedKV: users {users} vs {paged.pool_users}, ctx {ctx} vs {paged.ctx}"
            )
        self.shape = qs.QsaShape.from_dims(
            ws.dims, users=users, ctx=ctx, pad_to=pad, rowmap=None if paged is None else paged.rowmaps[0]
        )  # the chain's allocation is pair-independent: pair 0's map
        self.margins = []
        self.chain = qs.QsaChipStock(
            mesh, ws, self.shape, self.row0, wdtype="bf8", sdpa_chunk=chunk, fused=True, mask_out=False, kv_mode=kv_mode,
            rows_per_user=rows_per_user, pidx=pidx, **qsa_flag.chain_options(),
        )  # fmt: skip
        if unit is not None:
            # qsa_out (file layout [in, out] = the chain's) is consumed from the converter file.  qsa_qkvgi is NOT usable as is: its columns are
            # [q|gate|k|v|index_q|index_k] with q/gate head-major, the chain slices [index_q|index_k|q+gate per head|k|v]; the chain therefore
            # builds its own proj weight from the DEQUANTIZED file (``ws``): 256/128-column blocks only move, so re-quantizing to bfp8 is exact.
            ttnn.deallocate(self.chain.out.w)
            self.chain.out = FileDense(mesh, unit.host("qsa_out", fc), "bf8", 2, 32)

    def load_history(self, keys, values, blocks):
        self.chain.load_history(keys, values, blocks)

    margin_probe = os.environ.get("QWEN4_QSA_MARGIN_PROBE") == "1"

    def margin_summary(self) -> dict:
        """``ksplit.margin_report`` over every probed step of this layer (see ``QsaChipStock.probe_margin``)."""
        from models.demos.blackhole.qwen4_35b_a3b.ttnn import ksplit as ksp

        rows = torch.cat([m.flatten() for step in self.margins for m in step])
        return ksp.margin_report(rows, self.chain.sink_x)

    # ---- WP2 (MTP k=1, naive): QSA lanes == users in the existing kernels, so the d rows are a SECOND pass of the same chain ------------------
    def enable_rows2(self, shift, inp2: dict):
        """``shift`` = ``mtp_rows.RowShift``; ``inp2`` = the dict of the pass-2 step inputs (position + 1), shared by the layers of this chip."""
        self.shift, self.chain.inp2 = shift, inp2

    rope_shift = None  # image requests (D-329): None = the text path; else a list of 32 per-tile-row shifts S in ``lane_pos`` layout (``mtp_v2.lane_shifts``), set by ``set_rope_shift``

    def set_rope_shift(self, lane_shift) -> None:
        """RoPE rows of the lane tables are read at ``P - S`` (and the block start ``- S``); None (or all zero) = the text path, byte for byte.  Only the per-lane V2 feed (``set_lane_pos``) carries it."""
        self.rope_shift = None if lane_shift is None or not any(lane_shift) else [int(v) for v in lane_shift]

    def set_pos2(self, pos: int, cos, sin):
        """Pass-2 inputs: the d rows (moved to lanes 0..B-1) sit at position ``pos + 1``."""
        self._no_paged("set_pos2")
        _no_shift(getattr(self, "rope_shift", None), "set_pos2")
        saved, self.chain.inp = self.chain.inp, self.chain.inp2
        try:
            self.chain.set_inputs(qs.StepInputs(self.shape, self.row0, cos, sin, self.live).host(pos + 1))
        finally:
            self.chain.inp = saved

    def mixer_rows2(self, block):
        """block [1,1,32,2048] (x rows 0..B-1, d rows B..2B-1) -> PARTIAL [1,1,32,2048]: pass 1 on the x rows (the d rows are dead lanes: exact 0),
        pass 2 on the d rows moved to lanes 0..B-1 (its KV / index rows land after pass 1's, so d attends x), the result moved back to rows B..2B-1.
        """
        out1 = self.mixer(block)
        b2 = self.shift.up(block)
        saved, self.chain.inp = self.chain.inp, self.chain.inp2
        try:
            out2 = self.mixer(b2)
        finally:
            self.chain.inp = saved
        ttnn.deallocate(b2)
        lo = self.shift.down(out2)
        ttnn.deallocate(out2)
        out = ttnn.add(out1, lo, memory_config=DRAM)
        ttnn.deallocate(out1)
        ttnn.deallocate(lo)
        return out

    # ---- WP2b: the lanes chain (``rows_per_user=2``) behind compact <-> (user, row) permutations ---------------------------------------------------------
    def enable_lanes(self, p_in, p_out, ckc):
        """``p_in`` / ``p_out`` = 0/1 [32, 32] tiles (``mtp_v2.V2Ctx.lane_perms``): ``p_in @ x`` puts the compact rows (x row u, d row B + u) on this pair's lanes
        (tile row ``16 p + 2 u' + r``), ``p_out`` is the transpose (every other row of the result is exactly 0)."""
        self.lane_perm = (p_in, p_out, ckc)

    def enable_lanes_tiles(self, p_in_tiles, p_out_tiles, ckc):
        """K-V (D-796): the lane permutations of a multi-tile round as 32 x 32 blocks: ``p_in_tiles[t]`` = columns of compact tile t of the [32, rows] composite (compact -> this pair's 32 canonical lanes), ``p_out_tiles[t]`` = rows of compact
        tile t of its transpose."""
        self.lane_perm_tiles = (p_in_tiles, p_out_tiles, ckc)

    def mixer_lanes_tiles(self, blocks):
        """``mixer_lanes`` over the compact tiles ``blocks``: lanes = sum_t p_in_t @ block_t (one 1.0 product per element: exact), the chain on its 32 lanes, the partial of compact tile t = p_out_t @ out."""
        p_in, p_out, ckc = self.lane_perm_tiles
        mc = blocks[0].memory_config()
        lanes = None
        for pi, blk in zip(p_in, blocks):
            part = ttnn.matmul(pi, blk, memory_config=mc, dtype=ttnn.bfloat16, compute_kernel_config=ckc)
            if lanes is None:
                lanes = part
            else:
                nxt = ttnn.add(lanes, part, memory_config=mc)
                ttnn.deallocate(lanes)
                ttnn.deallocate(part)
                lanes = nxt
        out = self.mixer(lanes, permute=self.perm_in is None)
        ttnn.deallocate(lanes)
        res = [
            ttnn.matmul(po, out, memory_config=out.memory_config(), dtype=ttnn.bfloat16, compute_kernel_config=ckc)
            for po in p_out
        ]
        ttnn.deallocate(out)
        return res

    def mixer_lanes(self, block):
        """Canonical rows (1x4 mesh, WP4): ``p_in`` / ``p_out`` are the per-device COMPOSITES compact <-> canonical lane rows (``mtp_v2.lane_perm_matrix(canonical=True)``), so the chain
        runs on them directly (no second permutation pair)."""
        p_in, p_out, ckc = self.lane_perm
        mc = block.memory_config()
        lanes = ttnn.matmul(p_in, block, memory_config=mc, dtype=ttnn.bfloat16, compute_kernel_config=ckc)
        out = self.mixer(lanes, permute=self.perm_in is None)
        ttnn.deallocate(lanes)
        res = ttnn.matmul(p_out, out, memory_config=out.memory_config(), dtype=ttnn.bfloat16, compute_kernel_config=ckc)
        ttnn.deallocate(out)
        return res

    def set_pos(self, pos: int, cos, sin):
        """Refresh the position-dependent device inputs in place (outside a trace). Every user at ``pos`` (MTP: row 0 at ``pos``, row 1 at ``pos + 1``)."""
        self._no_paged("set_pos")
        _no_shift(getattr(self, "rope_shift", None), "set_pos")
        self.chain.set_inputs(qs.StepInputs(self.shape, self.row0, cos, sin, self.live, self.rpu).host(pos))

    def _no_paged(self, what):
        """The single-feed paths build one ``StepInputs`` for every lane from ONE row map (and the all-lanes-live ``host``): paged KV is fed per device (``set_lane_pos`` with ``pd`` / ``pairs``) only."""
        if self.paged is not None:
            raise NotImplementedError(
                f"{what}: paged KV is fed per device pair (set_lane_pos with pd / pairs), not through the single feed"
            )

    def set_lane_pos(self, lane_pos, cos, sin, pd=None, pairs=None, hosts=None):
        """Per-lane positions (MTP k=1 and diverging users): ``lane_pos[row]`` = position of tile row ``row`` of the FULL tile (>= ``16 * pair + live lanes``
        entries; this pair's live lanes are rows ``16 p + 2 u + r`` of user u row r; entries of other pairs are ignored, so all chips may get the same list).
        ``cos`` / ``sin``: the rope tables [positions, 64]. In place, outside a trace, same device tensors as ``set_pos``.
        1x4 mesh (``pd`` = ``mesh_slices.PerDevice``, ``pairs`` = the QSA pair of every device): the two pairs hold different positions, so device d gets the inputs of ITS pair
        (``host_lanes`` on the canonical row0 = 0 chain), fed as one host multi-device tensor per input.  ``hosts`` = ``lane_pos_hosts`` of the same arguments, built earlier
        by a worker thread (``QWEN4_V2_FEED_THREAD``): the same bytes, only the ttnn feed runs here.
        """
        n = self.live * self.rpu
        lane_pos = [int(x) for x in lane_pos]
        if pd is None:
            self._no_paged("set_lane_pos without pd / pairs")
            lp = lane_pos[self.global_row0 : self.global_row0 + n]
            si = qs.StepInputs(self.shape, self.row0, cos, sin, self.live, self.rpu)
            self.chain.set_inputs(
                self._lane_tables(si, cos)(lp, **_shift_kw(getattr(self, "rope_shift", None), self.global_row0, n))
            )  # WP7a: after the first feed only the tables the chain reads
            self._tables_created = True
            return
        if self.perm_in is None:
            raise ValueError("per-device lane positions need the canonical-rows chain (row0 = 0 on every device)")
        if hosts is None:
            hosts = self._lane_hosts(lane_pos, cos, sin, pairs)
        self._feed_devices(hosts, pd)
        self._tables_created = True

    def _lane_hosts(self, lane_pos, cos, sin, pairs):
        """The host half of the per-device ``set_lane_pos`` (numpy / torch only, no ttnn call): the ``StepInputs`` dict of every device (devices of one pair share the dict)."""
        n = self.live * self.rpu
        by_pair = {
            p: self._lane_tables(self._pair_si(p, cos, sin), cos)(
                lane_pos[self.block * p : self.block * p + n],
                **_shift_kw(getattr(self, "rope_shift", None), self.block * p, n),
            )
            for p in set(pairs)
        }
        return [by_pair[p] for p in pairs]

    def _pair_si(self, pair, cos, sin):
        """``StepInputs`` of DP pair ``pair``: paged KV gives every pair its OWN row map (pages, liveness); the static slab has one for all."""
        shape = self.shape if self.paged is None else dataclasses.replace(self.shape, rowmap=self.paged.rowmaps[pair])
        return qs.StepInputs(shape, self.row0, cos, sin, self.live, self.rpu)

    def lane_pos_hosts(self, lane_pos, cos, sin, pairs):
        """``_lane_hosts`` for a worker thread: None until the first feed created the device tensors, or off the canonical-rows chain (``set_lane_pos`` then builds inline)."""
        if self.perm_in is None or not self._tables_created:
            return None
        return self._lane_hosts([int(x) for x in lane_pos], cos, sin, pairs)

    _tables_created = False  # the first per-device feed creates every step-input tensor (the reference ``host_lanes``); later rounds feed only what the chain reads
    _fast_tables = None  # {(id of the cos table, id of the row map): LaneTables | None}

    _pidx_tables = None  # {(id of the cos table, id of the row map): LaneTables of the paged-index inputs}

    def _with_pidx(self, si, key):
        """IDX: the reference ``host_lanes`` + the paged-index inputs (``it_tile`` / ``valid_rows`` / ``bound``), which the reference tables have no counterpart for.  The one place that builds them for a chain that does NOT use the vectorised
        builder: the first feed (every step-input tensor is created there, before any capture) and the fallback (K-split geometry ``LaneTables`` does not cover: dead pool lanes, pad != 2112; a configuration ``used_inputs`` does not analyse).
        Before this helper the fallback returned the bare ``host_lanes``: the three device tensors then kept the values of the FIRST feed for the rest of the run (stale writer tile, stale scorer rows: no error; the wiring audit's A-1).
        """
        if self._pidx_tables is None or key not in self._pidx_tables:
            self._pidx_tables = {**(self._pidx_tables or {}), key: host_feed.LaneTables(si, host_feed.PIDX_NAMES)}
        extra = self._pidx_tables[key]

        def with_pidx(lane_pos, **kw):
            d = si.host_lanes(lane_pos, **kw)
            d.update(extra(lane_pos, **kw))
            return d

        return with_pidx

    def _lane_tables(self, si, cos):
        """WP7a: ``LaneTables`` (vectorised, 8 of the 21 tables, bit-exact) once every tensor exists, else the reference ``StepInputs.host_lanes``.  ``QWEN4_FEED_FULL=1`` forces the reference.  A chain with a paged index (``chain.pidx``) never gets the bare reference: ``_with_pidx``."""
        pidx = (
            getattr(getattr(self, "chain", None), "pidx", None) is not None
        )  # (host tests drive this on partial fakes without a chain)
        key = (id(cos), id(si.s.rm))  # one LaneTables per row map (a paged pair has its own)
        if not self._tables_created or os.environ.get("QWEN4_FEED_FULL") == "1":
            return self._with_pidx(si, key) if pidx else si.host_lanes
        if self._fast_tables is None or key not in self._fast_tables:
            names = host_feed.used_inputs(self.chain)
            ks = getattr(
                self.chain, "ks", None
            )  # K-split chain: the virtual-row selection tables are built straight from the templates (stage C / K4)
            fast = None
            if names is not None:
                try:
                    fast = host_feed.LaneTables(si, names, ks=ks)
                except (
                    ValueError
                ):  # K-split geometry the vectorised builder does not cover (dead pool lanes, pad != 2112): the reference path + ``ksplit_host``
                    fast = None
            self._fast_tables = {**(self._fast_tables or {}), key: fast}
        return self._fast_tables[key] or (self._with_pidx(si, key) if pidx else si.host_lanes)

    def _feed_devices(self, hosts, pd):
        """``hosts[d]`` = ``StepInputs`` dict of device d (name -> (torch, dtype, layout)): in place (created on the first call, like ``QsaChipStock.set_inputs``)."""
        inp = self.chain.inp
        if (
            getattr(self.chain, "pidx", None) is not None
        ):  # IDX: a feed without the paged-index inputs would leave the device tensors at the values of an earlier feed (no error anywhere else): refuse loudly
            miss = sorted(host_feed.PIDX_NAMES - set(hosts[0]))
            if miss:
                raise RuntimeError(
                    f"QWEN4_PAGED_IDX: the per-step feed lacks {miss}: the paged-index writer tile / scorer rows would stay at the values of an earlier feed (a stale-page write / read); "
                    "the host tables of a chain with a paged index must come from QsaShard._lane_tables (_with_pidx)"
                )
        split: dict = {}  # one ``ksplit_host`` per distinct host dict (the 1x4 mesh feeds 2 pairs to 4 devices)
        for h in hosts:
            if id(h) not in split:
                split[id(h)] = self.chain.ksplit_host(h)
        hosts = [
            split[id(h)] for h in hosts
        ]  # K-split chain: selection tables of the virtual rows (identity otherwise)
        for name in hosts[0]:
            items = [h[name] for h in hosts]
            dt, lay = items[0][1], items[0][2]
            if name in inp:
                pd.feed(pd.hosts([t for t, _, _ in items], dt, lay), inp[name])
            else:
                inp[name] = pd.upload([t for t, _, _ in items], dt, lay, DRAM)

    # ---- WP6 (MTP k >= 2): draft pass i = another invocation of the lanes chain on its OWN step-input dict (positions + i), the same KV / index / ring tensors ----
    # (signatures = b5-model's side branch ssinghal/qwen4-model-wp6q).  QWEN4_QSA_DRAFT_SCRATCH unset / 0: the naive pass (the known clobber: row j of pass i overwrites
    # the KV row, ring slot and compressed index block of row j + i of pass 1).  =1 (D-69 fix S): the pass reads the true history + its OWN scratch entries and writes a per-user
    # scratch KV row and no index state (``StepInputs.host_lanes_draft``, ``QsaChipStock.draft``).
    def enable_passes(self, n: int):
        """``n`` extra passes (draft passes 2 .. n + 1 of the MTP layer): ``n`` fresh step-input dicts, never aliased to the trunk's (``share_qsa_inputs``)."""
        if qsa_flag.draft_scratch_on() and (self.rpu < 2 or not self.chain.idx_tail or n * self.rpu > qs.SCRATCH_ROWS):
            raise ValueError(
                f"scratch draft passes need rows_per_user >= 2, the idx_tail chain and passes x rows_per_user <= {qs.SCRATCH_ROWS}: {n} x {self.rpu}"
            )
        self.pass_inp = [{} for _ in range(n)]

    @contextlib.contextmanager
    def _pass(self, i: int):
        saved = self.chain.inp, self.chain.draft
        self.chain.inp, self.chain.draft = self.pass_inp[i - 1], i if qsa_flag.draft_scratch_on() else 0
        try:
            yield
        finally:
            self.chain.inp, self.chain.draft = saved

    def set_lane_pos_pass(self, i: int, lane_pos, cos, sin):
        """Pass ``i`` (1-based extra pass): ``lane_pos`` = the PASS-1 lane positions of ``set_lane_pos``, the lanes run at position + ``i``; written into the pass dict (every tensor of it)."""
        n = self.live * self.rpu
        self._no_paged("set_lane_pos_pass")
        _no_shift(getattr(self, "rope_shift", None), "set_lane_pos_pass")
        lp = [int(x) for x in lane_pos[self.global_row0 : self.global_row0 + n]]
        if self.perm_in is not None:
            raise NotImplementedError(
                "draft passes on the canonical-rows (1x4 mesh) chain: per-device feeds are not wired yet"
            )
        si = qs.StepInputs(self.shape, self.row0, cos, sin, self.live, self.rpu)
        host = si.host_lanes_draft(lp, i) if qsa_flag.draft_scratch_on() else si.host_lanes([x + i for x in lp])
        with self._pass(i):
            self.chain.set_inputs(host)

    def mixer_lanes_pass(self, i: int, block):
        with self._pass(i):
            return self.mixer_lanes(block)

    def mixer(self, block, permute: bool = True, pack=None):
        """block [1,1,32,2048] bf16 TILE (the HC-attn read output) -> this chip's PARTIAL [1,1,32,2048] bf16 DRAM.
        ``permute=False``: the block already sits on the canonical rows (``mixer_lanes``' composite permutation).
        ``pack`` = B live users (``QWEN4_AR_PACK``): the out projection's trailing copy is the packed payload [1,1,32,64 B]; only without the
        canonical-rows permutation (the permutation matmul follows the copy: packing there would ADD a program)."""
        permute = permute and self.perm_in is not None
        pack = pack if not permute else None
        if permute:
            block = ttnn.matmul(
                self.perm_in,
                block,
                memory_config=block.memory_config(),
                dtype=ttnn.bfloat16,
                compute_kernel_config=self._perm_ckc,
            )
        self.chain.hidden = block
        self._probe_calls = getattr(self, "_probe_calls", -1) + 1
        probing = (
            self.margin_probe and self._probe_calls % int(os.environ.get("QWEN4_QSA_MARGIN_EVERY", "1")) == 0
        )  # QWEN4_QSA_MARGIN_PROBE=1 (plain chain, never in a trace): the K-split merge precondition on real data (every N-th call: the probe reads the pool back)
        if probing:
            self.chain.tap = (*self.chain.tap, "sparse")
        every = ksp.tripwire_every() if self.chain.ks else 0
        wire = (
            bool(every) and self._probe_calls % every == 0
        )  # K-split merge tripwire (audit 2 F2-1): eager only, one readback of the sdpa output
        if wire:
            self.chain.tap = (*self.chain.tap, "att")
        self.chain.out.pack = pack  # qsa_stock.Dense.__call__: the to-DRAM copy becomes ar_pack.pack_copy
        try:
            out = self.chain.run()
        finally:
            self.chain.out.pack = None
        if wire:
            self.chain.tap = tuple(t for t in self.chain.tap if t != "att")
            self.chain.ks_tripwire()
        if probing:
            self.margins.append(self.chain.probe_margin())
            self.chain.tap = tuple(t for t in self.chain.tap if t != "sparse")
        if permute:
            out = ttnn.matmul(
                self.perm_out,
                out,
                memory_config=out.memory_config(),
                dtype=ttnn.bfloat16,
                compute_kernel_config=self._perm_ckc,
            )
        return out


def upload_residual(mesh, r4: torch.Tensor, mc=DRAM):
    """``[4, 32, 2048]`` -> ``[1,4,32,2048]`` bf16 TILE on the chip."""
    return ttnn.from_torch(
        r4.reshape(1, 4, ROWS, HIDDEN).bfloat16().contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=mc,
    )


def upload_block(mesh, y: torch.Tensor, mc=L1):
    """``[32, 2048]`` -> ``[1,1,32,2048]`` bf16 TILE (the all-reduced block output)."""
    return ttnn.from_torch(
        y.reshape(1, 1, ROWS, HIDDEN).bfloat16().contiguous(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=mc,
    )


def download(t, shape) -> torch.Tensor:
    return ttnn.to_torch(t).float().reshape(shape)
