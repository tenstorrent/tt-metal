# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""SP4 prefill backend, DEVICE side: the ttnn implementation of the ``sp4.Ops`` / ``LayerOps`` / ``PleOps`` protocols on a 1xK mesh (K = 4 ring, 2 pair)
whose device d holds converter slice ``chips[d]`` (``mesh_slices.MeshSlices``), the mesh seam resolver (real ring collectives) and the builders.

One decode ``Qwen4Model`` carries everything: its layers are wrapped (``Sp4Layer``) so the decode protocol is untouched (``__getattr__`` delegation) and every
layer owns a prefill view ``layer.pf`` built from the SAME converter files in the same ``MeshSlices`` replay (GDN ``GdnPrefill`` C1, QSA ``QsaPrefill`` C2,
``HCPrefill`` / ``PrefillMoe`` / ``PlePrefill`` C3), writing the decode state in place.  The decode model is therefore also the oracle (prefill by decode steps).

Per layer and chunk (L2 form, ``sp4.chunk_body``): HC read on the device's own T/K tokens -> all-gather -> head-slice cores (GDN C1 / QSA C2: the device's
heads; MoE C3: its experts) on ALL chunk tokens -> reduce-scatter back to token shards -> HC write; the shared expert (full width) on the own tokens.

Variant hooks (env-gated, default = the stock path run today; the fused K1 kernels slot in here without touching the schedule):
  ``QWEN4_PREFILL_HC``   ``stock`` (``hc.HCPrefill``)                 -> ``HC_IMPLS``
  ``QWEN4_PREFILL_MOE``  ``stock`` (S0 moe_compute) | ``unified`` (S1U)     -> ``moe.PrefillMoe`` (``MOE_IMPLS`` may add fused builders)
"""

from __future__ import annotations

import dataclasses
import os
import threading
import time
from typing import Callable, Sequence

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as GD
from models.demos.blackhole.qwen4_35b_a3b.ttnn import model_build as mbd
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.moe_block import BlockWeights
from models.demos.blackhole.qwen4_35b_a3b.ttnn.gdn_prefill import HALO as GDN_HALO
from models.demos.blackhole.qwen4_35b_a3b.ttnn.gdn_prefill import GdnPrefill
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import driver as drv
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import g0_tap as g0tap
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import hc as hcm
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import head as headm
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import persist_guard
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import ple as plem
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import ple_rows as plr
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.moe import CALL, PrefillMoe, PrefillMoeOpts
from models.demos.blackhole.qwen4_35b_a3b.ttnn.qsa_prefill import PrepStore, QsaPrefill, engine_sdpa_chunk, rows_kwargs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.weights import Unit

DRAM = ttnn.DRAM_MEMORY_CONFIG
HID = 2048
HC_ENV, MOE_ENV = "QWEN4_PREFILL_HC", "QWEN4_PREFILL_MOE"
EAGER_ENV = "QWEN4_SP4_EAGER_CONSTS"  # 1 (default): every ``MeshIO._const`` row is created at attach, before any trace capture; 0 = the old lazy order (A/B only: it is the aliasing bug)
KEEP_PREP_ENV = "QWEN4_SP4_KEEP_PREP"  # 1 = keep the QSA per-(p0, n) cos/sin/mask tables across requests (the old behaviour: new tables after a capture are persistent allocations); default: freed per request
P0_ENV = "QWEN4_PF_P0"  # 1 (default): P0 (D-441) the QSA prefill tables are ONE set per chunk shared by the 10 layers, freed when the chunk is done, block -> token expansion by repeat_interleave; 0 = the old order (per layer, kept to the request end, 0/1 matmul)
EXPAND_ENV = "QWEN4_PF_EXPAND"  # "repeat" | "matmul": overrides the expansion choice of P0_ENV (bit-identical masks: 0 / 2**30 per token either way)
HC_IMPLS: dict[str, Callable] = {
    "stock": hcm.HCPrefill
}  # name -> class(mesh, host_w, wdtype=..., inject=...) with read / write
MOE_IMPLS: dict[
    str, Callable
] = {}  # extra name -> builder(mesh, cfg, bw, se, chip, opts) -> object with route / routed / shared


def _free(*ts):
    for t in ts:
        if t is not None:
            ttnn.deallocate(t)


# ---------------------------------------------------------------------------------------------------------------- mesh helpers
class MeshIO:
    """Per-device uploads / reads on the mesh (device d = token shard d / converter slice ``chips[d]``)."""

    def __init__(self, mesh, chips: Sequence[int], topology, ccl_topology):
        self.mesh, self.chips, self.k = mesh, tuple(chips), int(mesh.get_num_devices())
        self.topology, self.ccl = topology, ccl_topology
        self._const: dict = {}
        self.captured: Callable[[], bool] = lambda: False  # set by attach: has a decode trace been captured yet?

    def shards(self, per_dev: Sequence[torch.Tensor], dtype, layout, mc=DRAM):
        """One tensor per device (different data per device) -> a mesh tensor."""
        assert len(per_dev) == self.k, (len(per_dev), self.k)
        host = [ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout) for t in per_dev]
        dev = ttnn.to_device(ttnn.from_host_shards(host, self.mesh.shape), self.mesh, memory_config=mc)
        dev.update_tensor_topology(self.topology)
        return dev

    def rep(self, t: torch.Tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=DRAM):
        return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=self.mesh, memory_config=mc)

    def scalar_row(self, values: Sequence[float], key=None, width: int = HID):
        """[1,1,1,width] bf16 TILE per device filled with ``values[d]`` (a per-device 0/1 select multiplier, row-broadcast over the tokens)."""
        key = (key if key is not None else tuple(values), width)
        if key not in self._const:
            if self.captured():
                persist_guard.late("MeshIO._const", key)
            self._const[key] = self.shards(
                [torch.full((1, 1, 1, width), float(v)) for v in values], ttnn.bfloat16, ttnn.TILE_LAYOUT
            )
        return self._const[key]

    def read(self, t, d: int) -> torch.Tensor:
        return ttnn.to_torch(ttnn.get_device_tensors(t)[d])

    def sync(self):
        ttnn.synchronize_device(self.mesh)


class MeshSeams:
    """``sp4.Seam`` resolution with the real ring collectives (``drive_mesh``): ag / rs on dim 2 of the [1,1,*,2048] tensors, halo / ple_window / bcast on the
    small PLE and head rows, candidate gather through the model's own hooks."""

    def __init__(self, io: MeshIO, model):
        self.io, self.model = io, model
        k = io.k
        # halo select: device d takes the chunk carry (d == 0) or the tail of device d-1
        self.sel = [
            io.scalar_row([1.0 if d == j else 0.0 for d in range(k)], ("halo", j)) for j in range(k)
        ]  # sel[0]: carry, sel[j]: tail of device j-1
        self.count: dict = {}

    def _ag(self, x, dim=2):
        return ttnn.all_gather(x, dim=dim, cluster_axis=1, topology=self.io.ccl, memory_config=DRAM)

    def __call__(self, s: sp4.Seam):
        k, io = s.kind, self.io
        self.count[k] = self.count.get(k, 0) + 1
        if k == "ag":
            return self._ag(s.payload)
        if k == "rs":
            return ttnn.reduce_scatter(s.payload, dim=2, cluster_axis=1, topology=io.ccl, memory_config=DRAM)
        if k == "halo":
            tail, carry = s.payload  # [1,4,9,2048] RM bf16
            g = self._ag(tail)  # [1,4,9K,2048]
            tile = lambda t: ttnn.to_layout(t, ttnn.TILE_LAYOUT, memory_config=DRAM)  # noqa: E731
            acc = ttnn.multiply(tile(carry), self.sel[0], memory_config=DRAM)
            for j in range(io.k - 1):
                piece = tile(ttnn.slice(g, (0, 0, 9 * j, 0), (1, 4, 9 * j + 9, HID), memory_config=DRAM))
                nxt = ttnn.addcmul(acc, piece, self.sel[j + 1], memory_config=DRAM)
                _free(acc, piece)
                acc = nxt
            state = ttnn.to_layout(acc, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)
            last = ttnn.slice(g, (0, 0, 9 * (io.k - 1), 0), (1, 4, 9 * io.k, HID), memory_config=DRAM)
            return state, last
        if k == "ple_window":
            xn, carry = s.payload
            full = self._ag(xn.rm)  # [1,4,n_pad,2048]
            ext = ttnn.concat([carry, full], dim=2, memory_config=DRAM)
            return ttnn.slice(ext, (0, 0, s.meta, 0), (1, 4, s.meta + 9, HID), memory_config=DRAM)
        if k == "bcast":
            row = ttnn.to_layout(s.payload, ttnn.ROW_MAJOR_LAYOUT, memory_config=DRAM)  # [1,4,1,2048]
            g = self._ag(row)  # [1,4,K,2048]
            out = ttnn.slice(g, (0, 0, s.meta, 0), (1, 4, s.meta + 1, HID), memory_config=DRAM)
            return ttnn.to_layout(out, ttnn.TILE_LAYOUT, memory_config=DRAM)
        if k == "candidate_gather":
            return self.model.hooks.candidate_gather(s.payload, None)
        raise ValueError(k)


# ---------------------------------------------------------------------------------------------------------------- weights
def full_block_weights(cfg, unit: Unit, chips: Sequence[int] = (0, 1, 2, 3)) -> BlockWeights:
    """Full-width router + shared expert (``PrefillMoe`` runs the shared expert on the own T/K tokens at the full 512): the four chips' TP4 slices of the
    converter files stitched together (``layer.block_weights_from_files`` keeps one slice and zeroes the rest).  ``chips``: only the slices the mesh
    holds (a pair run is a truncated network: its decode shared expert is the sum of 2 TP4 slices, the prefill must match that).
    """
    big = cfg.shared_expert_intermediate_size
    sh = big // 4
    gate, up = torch.zeros(big, cfg.hidden_size), torch.zeros(big, cfg.hidden_size)
    down = torch.zeros(cfg.hidden_size, big)
    for c in chips:
        gu = unit.torch("shared_gate_up", c).float()
        gate[c * sh : (c + 1) * sh], up[c * sh : (c + 1) * sh] = gu[:, :sh].t(), gu[:, sh:].t()
        down[:, c * sh : (c + 1) * sh] = unit.torch("shared_down", c).float().t()
    sg = unit.torch("shared_scalar_gate", 0).float()[:, :1].t()
    bf = lambda t: t.contiguous().to(torch.bfloat16)  # noqa: E731
    return BlockWeights(bf(unit.torch("router", 0).float().t()), bf(gate), bf(up), bf(down), bf(sg))


def experts_view(se, tokens: int = CALL, shared: dict | None = None):
    """A ``tokens``-token ``StockExperts`` over the decode layer's own expert weights / mapping (no second copy of the 5 GiB), the C3-validated S0 form
    (legacy tail, pinned routing, ohsd 1, HiFi4 + fp32 acc); the small input / output buffers are shared across layers through ``shared``.
    """
    from ttnn.experimental.moe_compute_utils import auto_output_width_shard_dim

    v = es.StockExperts.__new__(es.StockExperts)
    geo = dataclasses.replace(se.geo, tokens=tokens)
    mesh, h = se.mesh, geo.hidden
    v.fill, v.score_trim, v.mask_scores = True, 1.0, False
    v.tail, v.route, v.sharded_out, v.ohsd = "legacy", "pinned", False, 1
    v.mesh, v.geo, v.wdtype = mesh, geo, ttnn.bfloat4_b
    v.math_fidelity, v.fp32_dest_acc_en = ttnn.MathFidelity.HiFi4, True
    v._rep = ttnn.ReplicateTensorToMesh(mesh)
    v.ring, v.tt_w01, v.tt_w2, v.mapping = se.ring, se.tt_w01, se.tt_w2, se.mapping
    v.w0 = v.w1 = v.w2 = None
    drain = ttnn.experimental.get_moe_tilize_drain_core(mesh, 1, auto_output_width_shard_dim(h), h)
    v.routing_l1 = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(
            ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)}), [tokens, geo.top_k], ttnn.ShardOrientation.ROW_MAJOR
        ),
    )
    ws = None if shared is None else shared.get("pf_experts_ws")
    if ws is None:
        t, k = tokens, geo.top_k
        ws = dict(
            x=v._up(torch.zeros(1, t, h), ttnn.bfloat16),
            idx=v._up(torch.zeros(1, 1, t, k, dtype=torch.int32), ttnn.uint16),
            scores=v._up(torch.zeros(t, 1, 1, k), ttnn.bfloat16),
            out=ttnn.from_torch(
                torch.zeros(k, t, h), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=DRAM,
                mesh_mapper=v._rep,
            ),
        )  # fmt: skip
        if shared is not None:
            shared["pf_experts_ws"] = ws
    v.x, v.idx, v.scores, v.out = ws["x"], ws["idx"], ws["scores"], ws["out"]
    v.out_mem, v.tile_mem = DRAM, ttnn.L1_MEMORY_CONFIG
    v.last = None
    v._reduce_ckc = ttnn.init_device_compute_kernel_config(
        mesh.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    return v


# ---------------------------------------------------------------------------------------------------------------- per-layer prefill view
QSA_MASK_ENV = "QWEN4_PF_QSA_MASK"


def qsa_own_flags(mode: str, chips: Sequence[int], pair: int):
    """Per-device 0/1 'this device holds the lane's QSA pool' flags, or None (every device writes).  ``mode``: '0' off | 'auto' (default: on iff the mesh
    spans both QSA pairs) | '1' on | 'f0,f1,..' explicit flags, one per device (isolation test on a single pair)."""
    if mode == "0":
        return None
    if "," in mode:
        flags = [float(x) for x in mode.split(",")]
        assert len(flags) == len(chips), (mode, chips)
        return flags
    if mode == "auto" and len({c // 2 for c in chips}) < 2:
        return None
    assert mode in ("auto", "1"), mode
    return [1.0 if c // 2 == pair else 0.0 for c in chips]


class LayerPF:
    """``sp4.LayerOps`` of one decoder layer on the mesh (every method is SPMD: the weights differ per device, the program does not)."""

    def __init__(self, dec, spec, L, chips: Sequence[int], io_getter: Callable[[], MeshIO]):
        b = spec.build
        mesh, chip, cfg = b.mesh, b.chip, b.cfg
        self.dec, self.mesh, self.cfg, self.index, self.kind = dec, mesh, cfg, spec.index, dec.kind
        self.chips, self.io_getter = tuple(chips), io_getter
        unit = Unit(spec.index, b.weights_root)
        hc_name = os.environ.get(HC_ENV, "stock")
        host = lambda w: {  # noqa: E731
            "norm_scale": unit.torch(f"{w}_norm_scale").float().reshape(1, 1, 1, -1),
            "down_inject": unit.torch(f"{w}_down_inject").float(),
            "up": unit.torch(f"{w}_up").float(),
        }
        self.hcp = {w: HC_IMPLS[hc_name](mesh, host(w), wdtype=mbd.hc_wdtype()) for w in ("attn", "mlp")}
        self.gp = self.qp = None
        if self.kind == "gdn":
            self.gp = GdnPrefill(mesh, unit, chip)
        else:
            # the decode model keeps persistent L1 tensors (~150 KB/core): the SDPA circular buffers of C2's 256-row chunks no longer fit beside them
            # (TT_THROW 'static circular buffers clash with L1 buffers'), so the chunk sizes are knobs (QWEN4_PF_SDPA_CHUNK, QWEN4_PF_MASK_CHUNKS = "q,k")
            kw = dict(sdpa_chunk=engine_sdpa_chunk())
            if "QWEN4_PF_MASK_CHUNKS" in os.environ:
                kw["mask_chunks"] = tuple(int(x) for x in os.environ["QWEN4_PF_MASK_CHUNKS"].split(","))
            p0_on = os.environ.get(P0_ENV, "1") == "1"
            kw["expand"] = os.environ.get(EXPAND_ENV, "repeat" if p0_on else "matmul")
            kw.update(
                rows_kwargs(os.environ.get(KEEP_PREP_ENV, "0") == "1")
            )  # P4: QWEN4_PF_QSA_ROWS=1 -> the sparse regime through sparse_sdpa index rows
            if (
                p0_on
            ):  # the tables depend on (p0, n) and the pool shape only: one store per device view, shared by its QSA layers
                kw["store"] = b.shared.setdefault(("pf_qsa_tables", id(mesh)), PrepStore())
            self.qp = QsaPrefill(
                mesh, dec.mix.chain, mbd.qsa_weights_from_files(cfg, unit, chip), dec.cos, dec.sin, **kw
            )
            if (
                getattr(dec.mix, "paged", None) is not None
            ):  # paged KV: the request's rows go through the OWNER pair's page table (``mixer``)
                self.qp.rowmaps = dec.mix.paged.rowmaps
        mode = os.environ.get(MOE_ENV, "stock")
        bw = full_block_weights(cfg, unit, self.chips)
        if mode == "stock":
            se = experts_view(
                dec.moe_shard.se, CALL
            )  # per-layer buffers: a shared dict would make the collect and build upload sequences differ
            self.moe = PrefillMoe(mesh, cfg, bw, None, chip, PrefillMoeOpts(mode="stock"), se=se)
        elif mode in MOE_IMPLS:
            self.moe = MOE_IMPLS[mode](mesh, cfg, bw, dec.moe_shard.se, chip, PrefillMoeOpts())
        else:  # unified: per-expert bfp4 copy from the checkpoint tensors (+4.2 GiB over 40 layers)
            from models.demos.blackhole.qwen4_35b_a3b.checkpoint import Qwen4Checkpoint
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import SNAPSHOT
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill.moe import load_layer_weights

            ck = b.shared.setdefault("pf_checkpoint", Qwen4Checkpoint(SNAPSHOT))
            _, expert_w = load_layer_weights(ck, spec.index, chip)
            self.moe = PrefillMoe(mesh, cfg, bw, expert_w, chip, PrefillMoeOpts(mode="unified"))

            def all_experts(
                ck=ck, layer=spec.index
            ):  # the 256 experts in global order: the mesh mapper of TtRoutedExpert shards them (device d <- chip d's 64)
                _, (w0, w1, w2) = load_layer_weights(ck, layer, 0, ep_chips=1)
                return [
                    {
                        "gate_proj": w0[0, e].t().contiguous(),
                        "up_proj": w1[0, e].t().contiguous(),
                        "down_proj": w2[0, e].t().contiguous(),
                    }
                    for e in range(w0.shape[1])
                ]

            self.moe.unified_all = all_experts
            self.moe.expert_cache = (
                os.environ.get("QWEN4_PF_EXPERT_CACHE"),
                f"qwen4_pf_L{spec.index}_k{len(self.chips)}",
            )

    # ---- LayerOps
    def new_carry(self):
        return self.gp.new_carry() if self.gp is not None else None

    def reset_carry(self, carry):
        """D-628: zero a pooled carry in place (QSA layers carry None)."""
        if self.gp is not None and carry is not None:
            self.gp.reset_carry(carry)

    def hc_read(self, which, R):
        return self.hcp[which].read(R)

    def _flag_rows(self, flags: Sequence[float], width: int):
        """(own, keep) [1,1,1,width] per-device rows of the 0/1 owner flags (keep = 1 - own)."""
        io, key = self.io_getter(), tuple(flags)
        return (
            io.scalar_row(flags, ("own", key), width),
            io.scalar_row([1.0 - f for f in flags], ("keep", key), width),
        )

    def flags_for(self, pair: int):
        """(wm, rs): the QSA owner flags of the users of ``pair``: ``wm`` = the pool write mask (None = every device writes), ``rs`` = the non-owner zeroing before the reduce-scatter (None = none)."""
        wm = qsa_own_flags(os.environ.get(QSA_MASK_ENV, "auto"), self.chips, pair)
        rs = (
            wm
            if wm is not None
            else qsa_own_flags("1", self.chips, pair)
            if len({c // 2 for c in self.chips}) > 1
            else None
        )
        return wm, rs

    def _pair_rows(self, pair: int):
        """The persistent owner-flag rows ``mixer`` uses for a user of ``pair``: (the pool write mask {width: (own, keep)} or None, the non-owner multiplier row [1,1,1,HID] or None)."""
        wm, rs = self.flags_for(pair)
        mask = None
        if wm is not None:
            mask = {w: self._flag_rows(wm, w) for w in (self.qp.chain.kv_cols, self.qp.s.idx_dim)}
        return mask, (self._flag_rows(rs, HID)[0] if rs is not None else None)

    def warm_consts(self, pairs=(0, 1)) -> int:
        """Create every flag row ``mixer`` can ask for NOW (``MeshIO._const`` is persistent): called at attach, before any decode trace is captured.  A persistent tensor allocated AFTER a capture can alias a trace
        intermediate and be overwritten by every replay (sp4-det cell d1: the pair-1 owner flag changed, every pair-1 user got a wrong QSA state).  -> the number of ``_const`` rows (own + keep) now held.
        """
        for pair in pairs:
            self._pair_rows(pair)
        return len(self.io_getter()._const)

    def mixer(self, x_full, ctx, carry):
        n_pad = int(x_full.shape[2])
        if self.kind == "gdn":
            out = self.gp.chunk(ttnn.reshape(x_full, (1, n_pad, HID)), carry, t_valid=ctx.n_real)
            return ttnn.reshape(out, (1, 1, n_pad, HID))
        qp, t = self.qp, ctx.n_real
        tp = qp._pad_rows(t)
        x = x_full
        if tp > n_pad:
            x = ttnn.pad(x_full, [(0, 0), (0, 0), (0, tp - n_pad), (0, 0)], 0.0, memory_config=DRAM)
        elif tp < n_pad:
            x = ttnn.slice(x_full, (0, 0, 0, 0), (1, 1, tp, HID), memory_config=DRAM)
        mask_rows, rs_row = self._pair_rows(ctx.binding.dp_pair)
        e4m3 = (
            getattr(getattr(qp, "layout", None), "fmt", None) == "e4m3"
        )  # the fp8 pool's W2 writer takes ownership from its ids, not from the blend
        if (
            qp.rowmaps is not None and mask_rows is None and not e4m3
        ):  # a paged lane has pages on its OWNER pair only: a device of the other pair must read back and rewrite what it holds, never write the chunk
            raise ValueError(
                f"paged KV needs the QSA owner-flag blend (write mask) on every chunk: {QSA_MASK_ENV}={os.environ.get(QSA_MASK_ENV, 'auto')!r} gave none (0, or a mesh of one pair)"
            )
        if (
            mask_rows is not None
        ):  # the pool of the lane lives on ONE pair: the other pair's chips must leave slot lane % 16 of their pool alone
            qp.write_mask = mask_rows
        if qp.rowmaps is not None:  # paged pool: this request's rows go through the OWNER pair's page table
            qp.rm = qp.rowmaps[ctx.binding.dp_pair]
            qp.own_flags = self.flags_for(ctx.binding.dp_pair)[0] if e4m3 else None
        try:
            kw = (
                {} if getattr(ctx, "vision", None) is None else {"vision": ctx.vision}
            )  # image request: 3-D RoPE rows (qsa_prefill.prepare)
            out = qp.forward(x, ctx.binding.qslot, ctx.pos0, t, **kw)  # [1,1,tp,2048], the chip's head half
        finally:
            qp.write_mask = None
            qp.rm = None
            qp.own_flags = None
        if tp > n_pad:
            out = ttnn.slice(out, (0, 0, 0, 0), (1, 1, n_pad, HID), memory_config=DRAM)
        elif tp < n_pad:
            out = ttnn.pad(out, [(0, 0), (0, 0), (0, n_pad - tp), (0, 0)], 0.0, memory_config=DRAM)
        if rs_row is not None:  # non-owner partials must not reach the reduce-scatter
            out = ttnn.multiply(out, rs_row, memory_config=DRAM)
        return out

    def shared(self, block):
        return self.moe.shared(block)

    def routed(self, x_full, ctx):
        r = self.moe.route(x_full)
        out = self.moe.routed(x_full, r)
        if r.scores is not None:
            _free(r.scores, r.idx)
        return out

    def combine(self, reduced, shared):
        out = ttnn.add(reduced, shared, memory_config=DRAM)
        _free(shared)
        return out

    def hc_write(self, which, out, R, coef):
        return self.hcp[which].write(out, coef, R)

    def hand_off(self, carry, binding, n: int) -> dict:
        persist_guard.trace(f"L{self.index} {self.kind} hand_off start (delta = the previous step)", self.io_getter())
        if self.kind == "gdn":
            gdn_hand_off(self.gp, carry, self.dec.mix, binding.user, n, self.mesh)
            return {"gdn_state": "state lane", "gdn_conv_ring": "3 raw rows"}
        return {
            "qsa_kv_rows": "written in place",
            "qsa_index_keys": "written in place",
            "qsa_index_ring": "written in place",
        }


def gdn_hand_off(gp: GdnPrefill, carry, shard, lane: int, pos: int, mesh):
    """Mesh form of ``GdnPrefill.hand_off`` (device ops only: ``ttnn.to_torch`` of a mesh tensor has no composer-less path): the fp32 state into the
    head-major state's lane, the three raw rows into ring slots ``t % 4`` of tokens ``pos-3 .. pos-1`` (a V2 shard, ``enable_v2``: the ROLES ``ring[0..2]``
    = tokens pos-3 .. pos-1, ``GdnShard.enable_v2``)."""
    rows = shard.rows
    gp.write_lane(carry.state, shard.state, rows, lane)
    if (
        getattr(shard, "ring_stack", None) is not None
    ):  # QWEN4_WIDE_GDN=chunk (K-A, G-A1): the history roles A B C are pages 0 .. 2 of the stacked ring; the lane replays no stale record
        stack_hand_off(carry, shard, lane, mesh)
        if shard.committer is not None:
            shard.committer.clear_lane(lane)
        return
    for j in range(GDN_HALO):
        slot = shard.ring[j if getattr(shard, "v2", None) is not None else (pos - GDN_HALO + j) % 4]
        h = int(slot.shape[2])
        sel = torch.zeros(1, 1, h, 1)
        sel[0, 0, lane, 0] = 1.0
        onehot = ttnn.from_torch(sel, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DRAM)
        keep = ttnn.from_torch(1.0 - sel, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DRAM)
        row = ttnn.slice(carry.history, (0, j, 0), (1, j + 1, GD.QKV_WIDTH), memory_config=DRAM)  # [1,1,2048] RM
        row_t = ttnn.to_layout(ttnn.reshape(row, (1, 1, 1, GD.QKV_WIDTH)), ttnn.TILE_LAYOUT, memory_config=DRAM)
        put = ttnn.multiply(onehot, row_t, memory_config=DRAM)
        kept = ttnn.multiply(slot, keep, memory_config=DRAM)
        new = ttnn.add(kept, put, memory_config=DRAM)
        ttnn.copy(new, slot)
        _free(onehot, keep, row, row_t, put, kept, new)


def stack_hand_off(carry, shard, lane: int, mesh):
    """The three raw rows (tokens pos-3 .. pos-1) of ``carry.history`` into the roles A, B, C (tile rows ``32 j + lane``) of the stacked ring ``shard.ring_stack`` [1, 1, 32 (W + 3), 2048]: ONE masked update of the whole stack
    (every other row, the W roles and the other lanes' rows included, is kept bit for bit: x * 1 + 0 * row in bf16)."""
    stack = shard.ring_stack
    total = int(stack.shape[2])
    sel = torch.zeros(3, 1, 1, total, 1)
    for j in range(GDN_HALO):
        sel[j, 0, 0, 32 * j + lane, 0] = 1.0
    up = lambda t: ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=DRAM
    )  # noqa: E731
    keep = up(1.0 - sel.sum(0))
    new = ttnn.multiply(stack, keep, memory_config=DRAM)
    _free(keep)
    for j in range(GDN_HALO):
        onehot = up(sel[j])
        row = ttnn.slice(carry.history, (0, j, 0), (1, j + 1, GD.QKV_WIDTH), memory_config=DRAM)  # [1,1,2048] RM
        row_t = ttnn.to_layout(ttnn.reshape(row, (1, 1, 1, GD.QKV_WIDTH)), ttnn.TILE_LAYOUT, memory_config=DRAM)
        put = ttnn.multiply(onehot, row_t, memory_config=DRAM)
        merged = ttnn.add(new, put, memory_config=DRAM)
        _free(onehot, row, row_t, put, new)
        new = merged
    ttnn.copy(new, stack)
    _free(new)


class PleView:
    """``sp4.PleOps`` over ``PlePrefill`` + the decode PLE ring / host contexts."""

    def __init__(self, pf: plem.PlePrefill, model, io: MeshIO):
        self.pf, self.model, self.io = pf, model, io

    def pre(self, rows, R):
        return self.pf.pre(rows, R)

    def tail(self, xn):
        return self.pf.tail(xn)

    def post(self, gv, xn, R, state):
        h, ext = self.pf.post(gv, xn, R, state)
        _free(ext, gv)
        return h

    def zero_state(self):
        return self.pf.zero_state()

    def hand_off(self, window, binding, n: int) -> dict:
        persist_guard.trace("ple hand_off start (delta = the previous step)", self.io)
        p = self.model.parts
        lane_ring = getattr(
            self.model, "ple_lane", None
        )  # an MtpV2Model keeps its PLE ring in ONE tensor [9,4,32,2048] (per-lane slots), not in ``ple.slots``
        if lane_ring is not None:
            plem.handoff_lane_ring(lane_ring.ring, window, binding.user, n, self.model.mesh)
        else:
            plem.handoff_lane(p.ple.slots, window, binding.user, n, self.model.mesh)
        tail = getattr(self, "prompt_tail", [])
        p.ple_host.reset(binding.user, tail)
        return {"ple_ring": "9 slots", "ple_host_tail": list(tail)}


# ---------------------------------------------------------------------------------------------------------------- the model-level ops
class Sp4Ops:
    """``sp4.Ops`` for ONE view on the mesh (``Sp4Backend(resolve_mesh=MeshSeams)``)."""

    _vision_req = False  # the running request carries image features (``stage``): its QSA tables are freed even under ``KEEP_PREP_ENV``
    g0_tap = None  # G0 tap capture (``g0_tap.G0Tap``): set from ``QWEN4_G0_TAP_DIR`` below, None = off

    def __init__(self, model, io: MeshIO, ple_pf: plem.PlePrefill | None):
        self.model, self.io = model, io
        if os.environ.get(g0tap.ENV):
            self.g0_tap = g0tap.from_env(lambda t: torch.cat([io.read(t, d) for d in range(io.k)], dim=2))
        self.layer_ids = model.layer_ids
        self.layers = [layer.pf for layer in model.layers]
        self.ple = PleView(ple_pf, model, io) if ple_pf is not None and model.uses_ple else None
        self.ple_layer = model.cfg.ple_layers[0] if self.ple is not None else None
        self._eos = int(model.parts.ple_host.table.eos) if model.parts.ple_host is not None else 0
        self._tail = np.full(2, self._eos, dtype=np.int64)
        self.t_stage = 0.0
        captures = lambda: int(getattr(model, "stats", {}).get("captures", 0))  # noqa: E731
        io.captured = lambda: captures() > 0
        self.steady = persist_guard.Steady(
            lambda: (persist_guard.dram_bytes(io.mesh), captures()) if captures() else None
        )

    # ---- D-628 pooled carries: allocated ONCE (before the first decode capture), zeroed / parked in place, so a decode replay may run between the chunks of a request
    def pool_state(self):
        """-> the ``ChunkState`` whose tensors never move: the GDN carries (updated in place by every chunk) and the PLE carry (replaced by a new tensor per chunk: ``park`` copies it back)."""
        self._ple_zero = self.ple.zero_state() if self.ple is not None else None
        carries = [L.new_carry() for L in self.layers]
        return sp4.ChunkState(carries, self.ple.zero_state() if self.ple is not None else None)

    def reset_state(self, pool) -> None:
        for L, c in zip(self.layers, pool.carries):
            L.reset_carry(c)
        if pool.ple_carry is not None:
            ttnn.copy(self._ple_zero, pool.ple_carry)

    def park(self, st, pool) -> None:
        """End of a non-last chunk: the chunk left a NEW PLE carry tensor (allocated after the captures): copy it into the pooled one and free it."""
        if st.ple_carry is not None and st.ple_carry is not pool.ple_carry:
            src, dst = st.ple_carry, pool.ple_carry
            if (tuple(src.shape), src.dtype, src.layout) != (tuple(dst.shape), dst.dtype, dst.layout):
                raise RuntimeError(
                    f"pooled PLE carry {tuple(dst.shape)} {dst.dtype} {dst.layout} != the chunk's {tuple(src.shape)} {src.dtype} {src.layout}"
                )
            ttnn.copy(src, dst)
            _free(src)
            st.ple_carry = dst

    def warm_consts(self) -> int:
        """Create every persistent constant row the mixers will ask for (``LayerPF.warm_consts``), BEFORE any trace is captured (``EAGER_ENV`` = 0: skip, the old lazy order).  -> the number of ``_const`` rows held."""
        if os.environ.get(EAGER_ENV, "1") == "0":
            return 0
        for L in self.layers:
            if L.qp is not None:
                L.warm_consts()
        return len(self.io._const)

    def end_chunk(self, ci):
        """P0 (D-441): the chunk is through every layer, so its QSA position tables (keyed by (p0, n); the next chunk has other keys) are dead: free them now instead of at the request end
        (7.0 GB/chip at a 15999 prompt, 40 GB at 32K, ``qsa_prefill.sparse_table_bytes``).  ``QWEN4_PF_P0=0`` (the old order) and ``KEEP_PREP_ENV`` = 1 (tables cached across requests) keep them.
        """
        self.steady.note_chunk((getattr(ci.chunk, "start", None), getattr(ci.chunk, "end", None)))
        free = os.environ.get(P0_ENV, "1") == "1" and os.environ.get(KEEP_PREP_ENV, "0") != "1"
        qps = [L.qp for L in self.layers if L.qp is not None]
        stores = list({id(q._store): q._store for q in qps}.values())
        if (
            os.environ.get(persist_guard.TRACE_ENV) == "1" and qps
        ):  # the P0 window's gate: shared = 1 store, 1 build and (layers - 1) hits per chunk; the old order = one store, 1 build per layer
            print(
                f"p0_tables chunk{ci.chunk.index} stores={len(stores)} builds={sum(x.builds for x in stores)} hits={sum(x.hits for x in stores)} qsa_layers={len(qps)} expand={qps[0].expand} free={int(free)}",
                flush=True,
            )
            if any(q.rows for q in qps):  # the P4 window's gate: one rows-table build per chunk, (layers - 1) hits
                print(
                    f"p4_rows chunk{ci.chunk.index} builds={sum(x.rows_builds for x in stores)} hits={sum(x.rows_hits for x in stores)} qsa_layers={len(qps)}",
                    flush=True,
                )
        for x in stores:
            x.builds = x.hits = x.rows_builds = x.rows_hits = 0
        persist_guard.trace(
            f"chunk{ci.chunk.index} end before free (QSA tables)", self.io
        )  # DRAM with the chunk's tables alive; the next line's delta = what the free returned
        for q in qps if free else ():
            q.free_prepared()
        for (
            q
        ) in (
            qps
        ):  # P4: request-bound rows tables never outlive their chunk (P0 off / kept position tables do not apply to them)
            q.free_rows()
        persist_guard.trace(f"chunk{ci.chunk.index} end (QSA tables {'freed' if free else 'kept'})", self.io)

    def free_request(self):
        """Per-request tensors that outlive the request's chunks: the QSA position tables (``KEEP_PREP_ENV`` = 1 keeps them; an image request's tables are request-specific and never kept)."""
        keep, vis, self._vision_req = os.environ.get(KEEP_PREP_ENV, "0") == "1", self._vision_req, False
        if keep and not vis:
            return
        for L in self.layers:
            if L.qp is not None:
                L.qp.free_prepared(**({"vision_only": True} if keep else {}))

    def trace_mark(self, what: str) -> None:
        persist_guard.trace(what, self.io)

    def begin_request(self, binding, tail=None):
        """A fresh request starts with the empty n-gram history (a 1-token prompt must not see the previous request's last tokens); a request resumed from the prefix cache starts with the prompt's own
        2 tokens before the resume point."""
        self._tail = np.full(2, self._eos, dtype=np.int64)
        if tail is not None:
            self._tail = np.concatenate([self._tail, np.asarray(tail, dtype=np.int64)])[-2:].copy()
        persist_guard.request_begin()
        persist_guard.trace(f"user{getattr(binding, 'user', '?')} begin_request", self.io)

    def abort_request(self, binding):
        persist_guard.request_end()
        self.free_request()

    # ---- inputs
    def stage(self, plan: sp4.ShardPlan, ci):
        persist_guard.trace(f"chunk{ci.chunk.index} stage", self.io)
        t0 = time.perf_counter()
        io, m = self.io, plan.m
        ids = [torch.as_tensor(a, dtype=torch.int32).reshape(1, m).expand(4, m) for a in plan.split(ci.tokens)]
        ids_dev = io.shards(ids, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        rows_dev = None
        if self.ple is not None:
            rows = ci.ple_rows if ci.ple_rows is not None else np.zeros((ci.chunk.n_pad, HID), dtype=np.int16)
            shards = [
                torch.from_numpy(np.ascontiguousarray(a)).view(torch.bfloat16).reshape(1, 1, m, HID)
                for a in plan.split(rows)
            ]
            rows_dev = io.shards(shards, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        feat_dev = None
        vp = getattr(ci, "vision", None)
        if vp is not None:
            from models.demos.blackhole.qwen4_35b_a3b import vision

            self._vision_req = True

            # image request: the chunk's feature rows (bf16 bits, zero elsewhere) + the keep mask, one full-width tile tensor per shard (ids stay the RAW ids)
            feat, img = vision.chunk_features(vp, ci.chunk.start, ci.chunk.n_real, ci.chunk.n_pad)
            keep = np.broadcast_to((~img).astype(np.float32)[:, None], (img.size, HID))
            x4 = (
                lambda t: t.reshape(1, 1, m, HID).expand(1, 4, m, HID).contiguous()
            )  # noqa: E731  the 4 HC streams carry the same embedding row (ids are expanded to [4, m] above)
            fs = [x4(torch.from_numpy(np.ascontiguousarray(a)).view(torch.bfloat16)) for a in plan.split(feat)]
            ks = [x4(torch.from_numpy(np.ascontiguousarray(a)).bfloat16()) for a in plan.split(keep)]
            feat_dev = (io.shards(fs, ttnn.bfloat16, ttnn.TILE_LAYOUT), io.shards(ks, ttnn.bfloat16, ttnn.TILE_LAYOUT))
        self._tail = np.concatenate([self._tail, ci.tokens[: ci.chunk.n_real]])[
            -2:
        ].copy()  # host n-gram history after this chunk
        if self.ple is not None:
            self.ple.prompt_tail = [
                int(t) for t in self._tail
            ]  # read by the PLE hand-off (which runs before finish_head)
        self.t_stage += time.perf_counter() - t0
        return (ids_dev, rows_dev, m) if feat_dev is None else (ids_dev, rows_dev, m, feat_dev)

    def embed(self, staged):
        ids, _, m, *img = staged
        out = ttnn.embedding(
            ids, self.model.parts.emb.table, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, memory_config=DRAM
        )
        out = ttnn.reshape(out, (1, 4, m, HID))
        if (
            img
        ):  # image request: ``emb * keep + feat`` == masked_scatter of the feature rows (vision.embed_rows); NOT chip-verified (V2 chip window)
            feat, keep = img[0]
            kept = ttnn.multiply(out, keep, memory_config=DRAM)
            _free(out)
            out = ttnn.add(kept, feat, memory_config=DRAM)
            _free(kept)
        return out

    def ple_rows(self, staged):
        return staged[1]

    def take_row(self, R, row: int):
        return headm.last_row(R, row)

    # ---- head
    def head(self, row, binding):
        persist_guard.trace("head", self.io)
        m, p = self.model, self.model.parts
        tile = headm.lane_tile(m.mesh, row, binding.user)
        m.R_head = tile  # the MTP tap: residual before the final mixer, lane = the user
        return p.tail(p.head_logits(tile))

    def finish_request(self, binding, n_tokens: int):
        """The decode position counter (shared by the 32 lanes: one prefilled prompt at a time) continues at n."""
        self.model.pos, self.model._pos_fed = int(n_tokens), None
        persist_guard.request_end()
        self.free_request()
        persist_guard.trace("finish_request (tables freed)", self.io)
        self.steady.mark(
            "Sp4Ops.finish_request", (getattr(binding, "user", None), int(n_tokens), getattr(self, "request_sig", ()))
        )  # the same point of every request: this request's carries / head tensors alive, the previous ones freed; key (lane, n): a new n builds new programs (D-341), a repeat must not grow

    def finish_head(self, gathered, row, binding):
        persist_guard.trace("finish_head (after every layer hand-off)", self.io)
        m, p = self.model, self.model.parts
        m._cand = gathered
        if not p.can_resolve(gathered):
            raise RuntimeError(
                "the candidate gather is not the full ring width: set ModelOptions.ring_devices to the mesh size"
            )
        p.resolve(gathered, into=m.token_row)
        tok = int(p.read_tokens(m.token_row, gathered, m.chip)[binding.user])
        return tok, {"r_head_tap": "lane tile", "first_token": tok}


# ---------------------------------------------------------------------------------------------------------------- builders
def sp4_layer_factory(base: Callable, chips: Sequence[int], io_holder: dict):
    """``MeshSlices.layer_factory`` base: the decode ``ConverterLayer`` + its prefill view, built in one replay."""

    def factory(spec):
        dec = base(spec)
        layer = Sp4Layer(dec)
        layer.pf = LayerPF(dec, spec, mbd.layer_impl(), chips, lambda: io_holder["io"])
        return layer

    return factory


class Sp4Layer:
    """The decode layer, unchanged for the decode protocol (attribute delegation), plus ``pf`` (the prefill view)."""

    def __init__(self, dec):
        self.__dict__["dec"] = dec
        self.__dict__["pf"] = None

    def __getattr__(self, name):
        return getattr(self.__dict__["dec"], name)


def sp4_parts_factory(base: Callable):
    """``MeshSlices.parts_factory`` base: the decode parts + the PLE prefill weights (the same converter files as ``FileParts``' ``PleDevice``)."""

    def factory(build):
        parts = base(build)
        parts.ple_pf = None
        cfg = build.cfg
        if cfg.ple_layers and parts.ple is not None:
            w = mbd.ple_host_weights(cfg, Unit(f"layer{cfg.ple_layers[0]:02d}", build.loader.root), build.chip)
            parts.ple_pf = plem.PlePrefill(build.mesh, w)
        return parts

    return factory


PREFILL_GATHER_ENV = "QWEN4_PLE_PREFILL_MODE"  # the prefill row gather's read path: mmap | pread | same
# A prefill chunk's gather is ONE call of n = 128..4096 rows (16 heads each) that the chunk cannot start without
# (``driver.PrefillJob.step``: ``nxt.result()`` before ``run_chunk``), and it is the same ``lookup_rows`` path as decode.  The
# per-row cost is the read path, not the row count: one ``preadv`` per 256 B row is ~42 us/token on this box (2.6 us per
# syscall, 65 536 rows for a 4096-token chunk = 173 ms, flat when the rows are already cached, so a warm window pays it
# every chunk), while the mmap gather is one numpy fancy-gather per shard file inside the thread pool: ~3 us/token
# (12 ms per 4096-token chunk, 6 ms at the p50 1610-token suffix).  ``RowsPrefetch`` drops the mappings after every chunk
# (``release_mappings``), so the mmap path does not grow the process RSS the way the served decode mapping once did - and
# the decode round keeps the ``pread`` path it was measured best with (``PleTable`` of ``build.ple_host``, untouched).
# Bit-identical: both paths copy the same table rows for the same ids into the same int16 buffer.
# This only changes the host read path, not one device op.  Default ``mmap``; ``pread`` restores the pre-2026-12-25 behaviour.


PREFETCH_ENV = "QWEN4_PLE_PREFETCH"  # D-798: 1 = gather the request's suffix rows at ADMISSION, 0 = the per-chunk lookahead of D-628
PREFETCH_TOKENS = 4096  # rows of one admitted span: the first chunk of a long prompt (max_num_batched_tokens)
MAX_SPANS = 8  # admitted spans kept (one per in-flight admission; a span is 4 KB per token)


class _Span:
    """One admitted span: ``tokens`` from ``start`` on (the first ``PREFETCH_TOKENS`` of them), its history ``tail``, and the lookup already running."""

    __slots__ = ("start", "tokens", "tail", "fut")

    def __init__(self, start: int, tokens: np.ndarray, tail: np.ndarray, fut):
        self.start, self.tokens, self.tail, self.fut = int(start), tokens, tail, fut


class PleRowsAdapter:
    """``driver.PleRows`` over a prefill-only view of the same host PLE table (``PREFILL_GATHER_ENV``, chunk-ahead prefetch)."""

    def __init__(self, table, threads: int = 8):
        self.table = table
        mode = os.environ.get(PREFILL_GATHER_ENV, "mmap").strip().lower()
        if mode not in ("mmap", "pread", "same"):
            raise ValueError(f"{PREFILL_GATHER_ENV}={mode!r}: mmap | pread | same")
        pf = table
        if mode not in ("same", table.mode):
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.ple_host import PleTable

            pf = PleTable(
                table.embedding, mode=mode, advise=True
            )  # same shards, second read path (no device state); advise = WILLNEED before the mapping touch
        self.pf = pf
        self.pre = plr.RowsPrefetch(pf, threads)
        self._spans: list[_Span] = []
        self._lock = threading.Lock()

    def initial_tail(self):
        return plr.initial_tail(self.table)

    def prefetch(self, tokens, start: int) -> None:
        """D-798: gather the rows of the request's suffix [``start``, n) NOW, at admission, so the scheduler's queue time hides the gather
        that chunk 0 would otherwise start with (``driver.PrefillJob.step``: ``ple_wait`` = 0.09 s of a p50 4K-token suffix).  Same
        ``lookup_rows`` over the same history tail as ``begin_job`` (``prompt[start - k : start]``), so the rows are bit-identical;
        ``submit`` of a chunk inside the span slices them out of it (a view, no second gather).  ``start`` = the prefix hit the
        scheduler will resume at; a span is per admission and dropped by the chunk that reaches its end (or when MAX_SPANS is hit).
        """
        if os.environ.get(PREFETCH_ENV, "0") != "1":
            return
        tokens = np.asarray(tokens, dtype=np.int64)
        tail = self.initial_tail()
        k, n = tail.size, tokens.size
        if (
            not k <= start < n
        ):  # no history inside the prompt (start < k) or nothing to gather: the per-chunk lookahead does it
            return
        span = tokens[start : start + PREFETCH_TOKENS].copy()
        with self._lock:
            for (
                sp
            ) in self._spans:  # ``admit`` is idempotent (the scheduler asks on every pass): one gather per admission
                if sp.start == int(start) and np.array_equal(sp.tokens, span):
                    return
            if len(self._spans) >= MAX_SPANS:
                self._spans.pop(0)
            self._spans.append(
                _Span(start, span, tokens[start - k : start].copy(), self.pre.submit(span, tokens[start - k : start]))
            )

    def _span_slice(self, tokens, tail):
        """The admitted span whose rows cover ``tokens`` after history ``tail``, with its offset, else None."""
        tokens = np.asarray(tokens)
        if not tokens.size:
            return None
        n = tokens.size
        for sp in self._spans:
            for off in np.flatnonzero(sp.tokens[: sp.tokens.size - n + 1] == tokens[0]):
                off = int(off)
                if np.array_equal(sp.tokens[off : off + n], tokens) and np.array_equal(
                    np.concatenate([sp.tail, sp.tokens[:off]])[-tail.size :], tail
                ):
                    return sp, off
        return None

    def submit(self, tokens, tail):
        with self._lock:
            hit = self._span_slice(tokens, tail)
            if hit is None:
                fut = self.pre.submit(tokens, tail)
            else:
                sp, off = hit
                if off + np.asarray(tokens).size >= sp.tokens.size:  # the span's last chunk: nothing left to slice
                    self._spans.remove(sp)
                fut = self.pre.submit_slice(sp.fut, tokens, tail, off)
        return fut

    def close(self):
        with self._lock:
            self._spans.clear()
        self.pre.close()


PRODUCT_G_OFFSET = 2e-5  # the PREFILL product config (b6 window part 2): compensates the scan op's TF32 truncation, 8K state gain 0.9779 -> 0.9911


def set_g_offset(model, g_offset: float) -> None:
    """Set the GDN prefill ``g += c`` compensation on every GDN layer of a built model (the code default stays 0 = off: bit-identical regressions)."""
    for layer in model.layers:
        if layer.pf.gp is not None:
            layer.pf.gp.g_offset = float(g_offset)
    print(
        f"*** SP4 PREFILL GDN g_offset = {g_offset:g} on {sum(l.pf.gp is not None for l in model.layers)} GDN layers ***",
        flush=True,
    )


def build_driver(
    model, io: MeshIO, chunk: int = 4096, *, lanes: int = 32, max_ctx: int = 8192, ple_threads: int = 8, g_offset=None
):
    """The SP4 ``PrefillDriver`` of a decode ``Qwen4Model`` that was built inside a ``MeshSlices`` with ``sp4_layer_factory`` / ``sp4_parts_factory``
    (``io`` = its ``MeshIO``): ``driver.prefill_forward(tokens, request_id, user=lane)`` fills the lane's decode state and returns the first token.
    Returns (driver, ops, seams)."""
    if g_offset is not None:
        set_g_offset(model, g_offset)
    ops = Sp4Ops(model, io, getattr(model.parts, "ple_pf", None))
    seams = MeshSeams(io, model)
    ops.warm_consts()
    backend = sp4.Sp4Backend([ops], devices=io.k, resolve_mesh=seams)
    host = model.parts.ple_host
    ple = PleRowsAdapter(host.table, ple_threads) if ops.ple is not None else None
    ltypes = [model.cfg.layer_types[i] if i in model.layer_ids else "skip" for i in range(model.cfg.num_hidden_layers)]
    driver = drv.PrefillDriver(
        backend,
        drv.SlotTable(lanes, max_ctx, 2),
        layer_types=ltypes,
        chunk=chunk,
        ple=ple,
        eos_token_id=int(host.table.eos) if host is not None else 0,
        pages=getattr(model, "paged", None),
    )
    return driver, ops, seams
