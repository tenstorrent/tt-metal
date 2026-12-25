# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-720): the W-row verify round of Dflash2 (W = K + 1 rows per user, B = 4: W in {4, 5, 6, 8}, B = 8: W = 4), behind ``QWEN4_WIDE=<W>`` (or K-F's ``QWEN4_DFL_K=<K>``), default OFF.

``QWEN4_WIDE`` unset never reaches this file: ``mtp_v2.MtpV2Model`` and the k = 2 / 3 ``mtp_vk.MtpVkModel`` are untouched (the shared files changed by K-H are byte-identical on that path, tests).  The model is the parked
``MtpVkModel`` generalised to W <= 8 through the frozen contract (``dfl/iface.py``, ``INTERFACE.md``) and the merged tracks, with ONE draft-free target: the drafts come from outside (K-E's drafter through K-F's adapter, or a
``draft_hook``), there is no MTP head in the model (``NoDraft``).

What each merged track contributes, and what is a stand-in (the stand-ins are the G2 list in the K-H status section of DFLASH2_PLAN.md):

* trunk rows      compact row ``j B + u`` (iface I1); the 32-row carrier holds B W live rows, the padded rows replicate compact row 0 in the host-built ids (``iface.pack_ids``).
* GDN             STAND-IN: today's SERIAL ``gdn_step`` (``GdnShard.mixer_vk``: W calls per layer on the row groups moved to lanes 0..B-1) + dense snapshots (W - 1 per lane) + the interim where-chain commit
                  (``GdnShard.commit_vk``, advance index 1..W).  The seam for K-A's V2 chunked kernel + K-B1's one-program ``GdnCommitWide`` is ``MtpWideModel._make_committer`` (K-B1: needs ``ring_stack`` / the dense ``snaps`` slab,
                  which today's per-tensor allocations do not provide) and ``WideMixers.gdn`` (K-A: replaces ``mixer_vk``).  ``QWEN4_WIDE_GDN=chunk`` (D-722, default off, ``dfl/chunk_plan.py``) wires K-A's chunked
                  kernel there (ONE launch per layer, V2 pending records, stacked ring) with K-B1's PENDING-mode commit: TIMING path while ``gdn_step.KERNEL_REAL`` is False (needs ``QWEN4_WIDE_TIMING_ONLY=1``).
* QSA             K-D: ``rows_per_user`` = W lanes per user, lane row ``16 pair + W i + j`` (canonical ``W i + j`` on the 1x4 mesh), the K2 position-keyed index program (``QWEN4_QSA_INDEX_K2=1``, set together with the width flag and
                  REQUIRED at build: K-D audit F1), ``enable_lanes`` / ``mixer_lanes`` of the layer.
* MoE             K-C: B W rows through the stock ``moe_compute`` block (``QWEN4_MOE_STREAM`` forced off: ``stream_rows`` refuses 20 / 24 rows), padded rows routed like compact row 0 (``fold_dead``: ``set_dead_live(B W)`` per width,
                  or the 0/1 fill matmul), no padding at B W = 32.
* taps            K-G: ``hc_taps.install_from_env`` in the constructor, BEFORE any capture; ``HcChain.read`` fills the five slots (``WideOut.taps``).
* PLE             the ``PleDevice`` runs W calls per round (``ple_vk``), taps by one-hot slot masks or the same-round stash (``wide_plan.ple_tap_kinds``: rows 3..7 tap one stash, rows 6 and 7 two at W = 8).
* widths          ONE process compiles the widths of ``QWEN4_WIDE_WIDTHS`` (default only W): a narrower round runs a PREFIX of the W-width buffers (roles ``A B C W1 .. Ww``, snapshots S1 .. S(w-1), PLE calls 0 .. w-1); the stage /
                  commit traces are keyed by the width (``StepCtx(0, w, w)``).  QSA lanes and the lane permutations are those of the compile width W (the lanes of the rows >= w run junk rows at positions p + j, as the rejected
                  rows of any round do: finite, overwritten before a lane at that position reads them).

K-F adapter interface (``server/wide.py``): ``wide_widths``, ``round_wide`` / ``launch_wide`` + ``read_wide`` (``split_round``), ``commit_wide`` callable between rounds (and folded into the next round through ``commit=(pos, adv)``,
``commit_folds``), ``paged_kv.EXTRA`` >= W (``wide_plan.paged_extra``).  ``takes_feed`` is False (no feed prefetch).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import hc_taps, moe_front_flag
from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed as WF
from models.demos.blackhole.qwen4_35b_a3b.ttnn.bconfig import pair_users
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import chunk_plan as CP
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan as WP
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_commit
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import program as fp
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_commit import pages as gdn_pages
from models.demos.blackhole.qwen4_35b_a3b.ttnn.hc_chain import HcChain
from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import Qwen4Model, Seam, StepCtx
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_rows import ROWS
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import (
    DRAM,
    SLOTS,
    ChipMismatch,
    _dev,
    _upload,
    ple_tap_mem,
    read0_cadence,
)
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_vk import MtpVkModel, PleLaneRingK, RowShiftK, VkCtx, ple_vk
from models.demos.blackhole.qwen4_35b_a3b.ttnn.phase_log import phase

logger = logging.getLogger(__name__)
ENV_ABSORB = "QWEN4_WIDE_ABSORB"  # 1: the HC write rides on the next read (``HcChain(True)``); default off, not measured at W rows
ENV_READ0 = "QWEN4_V2_READ0"
READ0_DEFAULT = 8  # D-732: the wide path's default (G1 thread / spin A/B 17:02Z: device 0's verdict row only between the identity checks = -2.0 ms loop wall at W = 8 vs the all-device read, host_ms 3.5 -> 1.5)
ENV_ABLATE = "QWEN4_WIDE_ABLATE"  # timing only (G1 per-term split): "gdn" runs the serial GDN at ONE row, "ple" the PLE at ONE call; tokens are garbage
ENV_TIMING_ONLY = "QWEN4_WIDE_TIMING_ONLY"  # 1 acknowledges the ablation (the model refuses ENV_ABLATE without it)
ABLATIONS = ("gdn", "ple")


def _rows_scan_enabled(env=None) -> bool:
    """Read the opt-in without importing the stock-off path's kernel package."""

    env = os.environ if env is None else env
    if env.get("QWEN4_GDN_ROWS_SCAN", "0") == "0":
        return False
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_rows_scan

    return gdn_rows_scan.enabled(env)


def _check_rows_scan_widths(lanes, compile_width, env=None) -> None:
    """Refuse every unsupported compiled width before model construction, not at its first launch."""

    if not _rows_scan_enabled(env):
        return
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_rows_scan

    for width in WP.widths_from_env(compile_width, env):
        gdn_rows_scan.check_rows(lanes, width)


def ablations(env=None) -> frozenset:
    env = os.environ if env is None else env
    names = frozenset(t.strip() for t in str(env.get(ENV_ABLATE, "")).split(",") if t.strip())
    bad = names - set(ABLATIONS)
    if bad:
        raise ValueError(f"{ENV_ABLATE}: {sorted(ABLATIONS)} only, got {sorted(bad)}")
    if names and env.get(ENV_TIMING_ONLY) != "1":
        raise ValueError(
            f"{ENV_ABLATE}={sorted(names)} makes the tokens garbage: set {ENV_TIMING_ONLY}=1 (timing cells only)"
        )
    return names


# ---- row shifts, the round context ---------------------------------------------------------------------------------------------------------------------
class RowShiftW(RowShiftK):
    """``RowShiftK`` for W row groups (``wide_plan.shift_matrices``: bit-equal to ``mtp_k.shift_matrices`` at W <= 4): ``up(j, x)`` moves rows ``j B .. j B + B - 1`` to lanes ``0 .. B - 1``, ``down(j, x)`` the reverse."""

    def __init__(self, mesh, cfg: I.Cfg):
        self.mesh, self.live, self.k = mesh, cfg.B, cfg.K
        ups, downs, keep = WP.shift_matrices(cfg)
        mk = lambda t: ttnn.from_torch(  # noqa: E731
            t.reshape(1, 1, *t.shape[-2:]).bfloat16().contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            device=mesh, memory_config=DRAM,
        )  # fmt: skip
        self.ups, self.downs, self.keep = [mk(t) for t in ups], [mk(t) for t in downs], mk(keep)
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False,
        )  # fmt: skip


class HalfTile:
    """K-V (D-796, ``QWEN4_GDN_TILE_LANES`` = TL): the half-tile layout of the chunked GDN kernel at 64 rows, shared by every GDN layer: ``P`` [64, 64] (``chunk_plan.half_perm_matrix``: carrier row -> half-tile row), ``PT`` its transpose, and the
    kernel's 64-row output ``out`` (written and consumed inside one layer's mixer).  Every permutation is a 0/1 matmul (HiFi4, fp32 accumulate: exact).
    """

    def __init__(self, mesh, cfg: I.Cfg, tl: int):
        from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D

        P = torch.from_numpy(CP.half_perm_matrix(cfg.B, cfg.W, tl))
        n = P.shape[0]
        self.tl, self.rows = tl, n
        self.P = _dev(mesh, P.reshape(1, 1, *P.shape))
        self.PT = _dev(mesh, P.t().contiguous().reshape(1, 1, P.shape[1], P.shape[0]))
        self.out = fp.allocate((1, 1, n, D.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.L1_MEMORY_CONFIG)
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False,
        )  # fmt: skip


class HcChainTiles:
    """K-V (D-796): ``HcChain`` over the 32-row tiles of a multi-tile round (lists of tiles in, lists out).  One ``layer.hc_read`` / ``hc_write`` per tile on that tile's residual (the same weights / layout / program per tile: ``fused/tile_loop``'s
    contract), the K-G taps get ``tile=t``.  No absorb (``QWEN4_WIDE_ABSORB`` is refused at build for tiles > 1)."""

    def __init__(self, tiles: int):
        self.tiles = tiles
        self.taps = hc_taps.active()

    def read(self, layer, which, Rs):
        blocks, coefs = [], []
        for t, R in enumerate(Rs):
            block, coef = layer.hc_read(which, R)
            if self.taps is not None:
                self.taps.record(layer, which, block, R, tile=t)
            blocks.append(block)
            coefs.append(coef)
        return blocks, coefs, Rs

    def write(self, layer, which, reduced, Rs, coefs):
        return [layer.hc_write(which, r, R, c) for r, R, c in zip(reduced, Rs, coefs)]

    def flush(self, Rs):
        return Rs


class WideCtx(VkCtx):
    """Resources shared by every layer of the W-row model (``VkCtx`` generalised; its ``set_adv`` / ``derive_masks`` are reused).  ``select(w)`` makes width ``w`` current (the dead-row fill / fold of B w rows):
    call it before an eager or captured stage of that width.  ``live_rows`` = B W (the HC gate rows, ``LayerBuild.enable_vk``); ``lane_perms`` = the QSA compact <-> lane rows of the COMPILE width (the 1x4 mesh's
    canonical composites per device when ``pairs`` is given)."""

    def __init__(self, mesh, cfg: I.Cfg, shared: dict, *, widths=None, dead_rows: str = "moe", pairs=None):
        self.mesh, self.cfg, self.k, self.B, self.W = mesh, cfg, cfg.K, cfg.B, cfg.W
        self.live_rows = cfg.rows
        self.widths = tuple(widths) if widths else (cfg.W,)
        if dead_rows == "ple":
            raise ValueError("v2_dead_rows = ple is a k = 1 mode; use moe or off on the wide path")
        self.cfgs = {w: WP.cfg_of(cfg.B, w) for w in self.widths}
        self.dead_rows = dead_rows if any(c.pad_rows for c in self.cfgs.values()) else "off"
        self.pairs = None if pairs is None else [int(p) for p in pairs]
        self.tiles = cfg.tiles  # K-V (D-796): 32-row carrier tiles (1 in every frozen geometry)
        self.half = None
        if self.tiles > 1 and CP.active():
            self.half = HalfTile(mesh, cfg, CP.tile_lanes())
        self.pd = None
        if self.pairs is not None:
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.mesh_slices import PerDevice

            self.pd = PerDevice(mesh)
        self.mutate_ring = False
        self.rs = (
            RowShiftW(mesh, cfg) if self.tiles == 1 else None
        )  # a multi-tile round has no serial GDN / per-call PLE: nothing reads the shift matrices
        self.p_fills = {}
        if self.dead_rows != "off":
            self.p_fills = {
                w: _dev(mesh, WP.dead_fill_matrix(c).reshape(1, 1, ROWS, ROWS))
                for w, c in self.cfgs.items()
                if c.pad_rows
            }
        self.fold, self._fold_layers, self.w = False, [], cfg.W
        from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D

        out2 = shared.get("gdn_out2")
        if out2 is None:
            out2 = shared["gdn_out2"] = ttnn.from_torch(
                torch.zeros(1, 1, 32, D.VALUE_WIDTH), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                memory_config=ttnn.L1_MEMORY_CONFIG,
            )  # fmt: skip
        self.out2 = out2
        self.adv_ring = _dev(mesh, torch.ones(1, 1, cfg.B, 1))
        self.adv_state = _dev(mesh, torch.ones(1, cfg.B, 1, 1))
        z = lambda s: _dev(mesh, torch.zeros(s))  # noqa: E731
        self.ge = {m: z((1, 1, cfg.B, 1)) for m in range(2, cfg.W + 1)}  # adv >= m (ring roles)
        self.eq = {m: z((1, cfg.B, 1, 1)) for m in range(1, cfg.W)}  # adv == m (state snapshots)
        self.host_masks = os.environ.get("QWEN4_VK_HOST_MASKS", "0") == "1"
        self.ckc = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False,
        )  # fmt: skip
        self._perms: dict = {}

    # ---- the QSA lanes -----------------------------------------------------------------------------------------------------------------------------------
    def lane_perms(self, pair: int, canonical: bool = False):
        key = "canonical" if canonical else pair
        if key not in self._perms:
            if canonical:
                if self.pd is None:
                    raise ValueError("canonical lane permutations need the per-device pairs (WideCtx(pairs=...))")
                Ps = [torch.from_numpy(WP.lane_perm(self.cfg, p, True)).reshape(1, 1, ROWS, ROWS) for p in self.pairs]
                up = lambda ts: self.pd.upload(  # noqa: E731
                    [t.bfloat16().contiguous() for t in ts], ttnn.bfloat16, ttnn.TILE_LAYOUT, DRAM
                )
                self._perms[key] = (up(Ps), up([P.transpose(-1, -2) for P in Ps]), self.ckc)
            else:
                P = torch.from_numpy(WP.lane_perm(self.cfg, pair)).reshape(1, 1, ROWS, ROWS)
                self._perms[key] = (_dev(self.mesh, P), _dev(self.mesh, P.transpose(-1, -2)), self.ckc)
        return self._perms[key]

    def lane_perm_tiles(self, pair: int):
        """K-V: the canonical lane composite [32, rows] of ``pair`` as ([p_in_t], [p_out_t]) 32 x 32 blocks per compact tile, per-device (``lane_perms(canonical=True)`` split by tile)."""
        key = ("tiles", "canonical")
        if key not in self._perms:
            if self.pd is None:
                raise ValueError("canonical lane permutations need the per-device pairs (WideCtx(pairs=...))")
            Ps = [torch.from_numpy(WP.lane_perm(self.cfg, p, True)) for p in self.pairs]  # each [32, rows]
            up = lambda ts: self.pd.upload(  # noqa: E731
                [t.reshape(1, 1, *t.shape).bfloat16().contiguous() for t in ts], ttnn.bfloat16, ttnn.TILE_LAYOUT, DRAM
            )
            T = ROWS
            ins = [up([P[:, T * t : T * (t + 1)] for P in Ps]) for t in range(self.tiles)]
            outs = [up([P.t()[T * t : T * (t + 1), :] for P in Ps]) for t in range(self.tiles)]
            self._perms[key] = (ins, outs, self.ckc)
        return self._perms[key]

    # ---- width / dead rows ---------------------------------------------------------------------------------------------------------------------------------
    def fold_dead(self, layers) -> bool:
        """``QWEN4_MF_DEAD_FOLD=1`` (default off) and the ``moe`` mode: every layer's fused moe_front routes the rows >= B w like row 0 (``set_dead_live``), the 0/1 fill matmul is skipped.  All or nothing."""
        self.fold, self._fold_layers = False, list(layers)
        if self.dead_rows != "moe" or not moe_front_flag.dead_fold_enabled():
            return False
        if all(getattr(layer, "set_dead_live", lambda n: False)(self.cfgs[self.w].rows) for layer in self._fold_layers):
            self.fold = True
        else:
            for layer in self._fold_layers:
                getattr(layer, "set_dead_live", lambda n: False)(ROWS)
        return self.fold

    def select(self, w: int) -> None:
        """Width ``w`` is current: the fold of B w live rows (its programs are baked at the next eager run / capture), the fill matrix of ``fill_dead``."""
        if w not in self.cfgs:
            raise ValueError(f"width {w} is not compiled (widths {self.widths})")
        self.w = w
        if self.fold:
            for layer in self._fold_layers:
                layer.set_dead_live(self.cfgs[w].rows)

    def fill_dead(self, block):
        """The MoE input with the padded rows replaced by live row 0 (a NEW tensor, the caller frees it unless it IS ``block``: the fold, no padded row at B w = 32, or the ``off`` mode)."""
        p = None if self.fold else self.p_fills.get(self.w)
        return block if p is None else self.rs._mm(p, block)

    def fills(self) -> bool:
        return self.dead_rows == "moe" and not self.fold and self.w in self.p_fills


class PleLaneRingW(PleLaneRingK):
    """``PleLaneRingK`` at W calls per round: the tap plan / write slots of ``iface`` (any W <= 8), the same-round stash taps by the static ``wide_plan.ple_tap_kinds`` (``PleLaneRingK.tap`` knows only k = 3), the commit
    over the calls of the round's width."""

    def __init__(self, mesh, B: int, W: int):
        super().__init__(mesh, B, W - 1)
        self.W = W
        self.kinds = WP.ple_tap_kinds(W)
        self.tap_mem = (
            ple_tap_mem()
        )  # QWEN4_PLE_TAP_L1=1 (opt-in here, D-310 measured it at k = 1 only): the 4.7 MB tap product in L1, placement only

    def set_taps(self, pos, w=None):
        for c, taps in enumerate(I.ple_tap_plan(self.W if w is None else w, pos)):
            for j, (kind, src) in enumerate(taps):
                if kind == "ring":
                    _upload(self._onehot((src + self.slot_offset) % SLOTS), self.tap_masks[c][j])

    def set_write(self, c: int, pos, adv):
        slots = I.ple_write_slots(self.W, pos, adv)[c]
        _upload(self._onehot([None if x < 0 else int(x) for x in slots]), self.write_masks[c])

    def set_writes(self, pos, adv, w=None):
        for c in range(self.W if w is None else w):
            self.set_write(c, pos, adv)

    def tap(self, j: int):
        kind, src = self.kinds[self.call][j]
        if kind == "stash":  # x_{t-back} of this row is row ``src`` of THIS round: not in the ring yet
            return self.stash_buf[src]
        return super(PleLaneRingK, self).tap(j)

    def commit(self, w=None):
        for c in range(self.W if w is None else w):
            ttnn.where(self.write_masks[c], self.stash_buf[c], self.ring, output_tensor=self.ring)


class NoDraft:
    """The ``draft`` slot of a model without the in-model MTP head (``MtpV2Model``'s ``_wire_paged`` / ``set_rope_shifts`` / ``reset_state`` read ``draft.layer`` / ``draft.reset``)."""

    def __init__(self):
        self.layer = SimpleNamespace(kind="none", set_lane_pos=lambda *a, **k: None, set_rope_shift=lambda s: None)
        self.moe_hook = None

    def reset(self):
        pass


class WideMixers:
    """The GDN seam: ``gdn(layer, block, lc, k)`` is the serial ``gdn_step`` stand-in (``k + 1`` calls on the row groups; the default, ``QWEN4_WIDE_GDN`` unset / ``serial``) or, under ``QWEN4_WIDE_GDN=chunk`` (K-A, D-722,
    ``dfl/chunk_plan.py``), ONE chunked launch per layer (``GdnShard.mixer_chunk``; the layers were built with ``enable_vk(vk, chunk=True)``).  ``QWEN4_GDN_CHUNK`` is K-H's placeholder name, never wired: set, the build refuses
    (a silent serial fallback would hide a missing kernel in a timing window).
    """

    ENV_CHUNK = "QWEN4_GDN_CHUNK"

    @classmethod
    def check(cls, env=None):
        env = os.environ if env is None else env
        if env.get(cls.ENV_CHUNK, "0") == "1":
            raise NotImplementedError(
                f"{cls.ENV_CHUNK}=1: K-A's chunked GDN kernel is wired behind {CP.ENV_GDN}=chunk (D-722), not under this name"
            )
        if CP.active(env) and not _rows_scan_enabled(env):
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step

            CP.check_flags(env, kernel_real=gdn_step.KERNEL_REAL)

    @classmethod
    def check_tiles(cls, cfg: I.Cfg, env=None):
        """K-V (D-796): what a multi-tile (B W > 32) round REQUIRES, refused before the multi-minute build (a silent fallback would hide a missing piece in a timing window): the chunked GDN with the half-tile layout and its commit table, the K-M row-group
        MoE per tile, the batched PLE pass with the compact-xn commit (``QWEN4_WIDE_FEED`` is irrelevant there: the commit batch replaces the feed-mode masks), no absorb.
        """
        env = os.environ if env is None else env
        bad = []
        if not CP.active(env):
            bad.append(f"{CP.ENV_GDN}=chunk (the serial GDN has no multi-tile layout)")
        if not CP.tile_lanes(env):
            bad.append(f"{CP.ENV_TILE_LANES}=4 (the half-tile layout of the chunked kernel; B = 8 W = 8)")
        if env.get("QWEN4_GDN_COMMIT_WIDE", "0") != "1":
            bad.append("QWEN4_GDN_COMMIT_WIDE=1 (the real chunked round replays by the committer's table)")
        if not moe_front_flag.stream_enabled():
            bad.append(f"{moe_front_flag.ENV_STREAM}=1")
        if not moe_front_flag.moe32_enabled():
            bad.append(f"{moe_front_flag.ENV_MOE32}=1 (the per-tile call is the K-M row-group kernel)")
        if env.get(ENV_ABSORB, "0") == "1":
            bad.append(f"{ENV_ABSORB} unset / 0 (no absorbed HC read over tiles)")
        if not WF.ple_batch(env):
            bad.append(f"{WF.ENV_PLE_BATCH} unset / 1 (the per-call PLE path is one-tile)")
        if not WF.commit_batch(env):
            bad.append(f"{WF.ENV_COMMIT_BATCH} unset / 1 (the where-chain commit reads one-tile stash buffers)")
        if bad:
            raise NotImplementedError(
                f"B = {cfg.B} K = {cfg.K} ({cfg.rows} rows, {cfg.tiles} tiles) needs: " + "; ".join(bad)
            )

    @classmethod
    def gdn_tiles(cls, layer, blocks, lc, k):
        return layer.mixer_chunk_tiles(blocks, lc, k)

    @classmethod
    def gdn(cls, layer, block, lc, k):
        if CP.active() and not _rows_scan_enabled():
            return layer.mixer_chunk(block, lc, k)
        return layer.mixer_vk(block, lc, k=k)


# ---- results -------------------------------------------------------------------------------------------------------------------------------------------------
@dataclass
class WideRound:
    y: np.ndarray  # [B, w] main tokens after every row
    wall_s: float
    traced: bool
    width: int


def wide_read0() -> int:
    """``QWEN4_V2_READ0`` of the wide path: unset = ``READ0_DEFAULT`` (8), ``0`` = off (every round reads and compares all devices), N = the full-check cadence (``mtp_v2.read0_cadence``)."""
    return read0_cadence() if ENV_READ0 in os.environ else READ0_DEFAULT


@dataclass
class WideLaunch:
    """A round whose stages are launched and whose D2H is queued (``launch_wide``); ``read_wide`` finishes it."""

    w: int
    pos: np.ndarray
    ctx_after: object
    flags: list
    pending: object
    t0: float
    dev0: bool = False  # QWEN4_V2_READ0: ``pending`` is device 0's copy only (``read_dev0_async``)


@dataclass
class WideResult:
    tokens: list
    rounds: list  # per round: dict(pos [B], acc [B] accepted drafts, adv [B], width)
    prefill_s: float
    rounds_s: float


class MtpWideModel(MtpVkModel):
    """``Qwen4Model`` whose step is the W-row verify round (needs ``opts.mtp_lanes``, ``opts.mtp_k`` = W - 1, B = 4 | 8).  See the module docstring."""

    wide = True
    split_round = True  # K-F: ``launch_wide`` + ``read_wide`` (the adapter runs host work between them)
    commit_folds = True  # K-F: ``round_wide(commit=(pos, adv))`` issues the previous round's commit first

    @property
    def commit_live(self) -> bool:
        """K-A G-A1: under ``QWEN4_WIDE_GDN=chunk`` the commit takes the live mask (``commit=(pos, adv, live)``): the idle lanes' table word is 0 (the real round replays nothing on them, the ring stays)."""
        return bool(CP.active() and not _rows_scan_enabled() and getattr(self, "committer", None) is not None)

    takes_feed = False  # K-F: no feed prefetch (``prefetch_candidates`` absent)

    def __init__(self, *a, draft_factory=None, **kw):
        w = WP.width_from_env()
        if w is None:
            raise ValueError(
                f"MtpWideModel needs {WP.ENV_WIDE} / {WP.ENV_DFL_K} (the production path is mtp_v2.MtpV2Model)"
            )
        o0 = kw.get("options")
        if o0 is not None:  # before the multi-minute build
            if o0.mtp_k != w - 1:
                raise ValueError(
                    f"MtpWideModel: opts.mtp_k = {o0.mtp_k} but the width flag asks W = {w} (mtp_k = {w - 1})"
                )
            c0 = WP.check_served(o0.live, w)
            _check_rows_scan_widths(c0.B, w)  # refuse unsupported served/compiled geometry before the model build
            if c0.tiles > 1:  # K-V (D-796): the multi-tile requirements, refused before the build
                WideMixers.check_tiles(c0)
        WP.check_k2(w)  # K-D audit F1: no wide round without the K2 index program
        WideMixers.check()
        self._ablate = ablations()
        self.feed_mode = (
            WF.feed_mode()
        )  # QWEN4_WIDE_FEED (D-724): off | host | dev, validated before the multi-minute build
        Qwen4Model.__init__(self, *a, **kw)  # not MtpV2Model.__init__: its k = 1 structures are not built
        o = self.opts
        if not o.mtp_lanes:
            raise ValueError("MtpWideModel needs ModelOptions(mtp_lanes=True)")
        if o.device_feed or o.early_positions:
            raise ValueError("the wide round feeds its ids from the host (device_feed / early_positions off)")
        if o.mtp_k != w - 1:
            raise ValueError(f"MtpWideModel: opts.mtp_k = {o.mtp_k} but the width flag asks W = {w}")
        B = o.live
        self.wcfg = WP.check_served(B, w)
        self.tiles = (
            self.wcfg.tiles
        )  # K-V (D-796): 32-row carrier tiles; 1 = the frozen one-tile round, every branch below is then the code that was
        if self.tiles > 1:
            if WP.widths_from_env(w) != (w,):
                raise NotImplementedError(
                    f"a multi-tile round compiles the ONE width W = {w} (a narrower round changes the tile count)"
                )
            ex = self.parts.alloc_tiles(self.tiles - 1)  # tile 0 = the model's own buffers
            self.ids4_t, self.R_buf_t, self.token_row_t = (
                [self.ids4] + ex[0],
                [self.R_buf] + ex[1],
                [self.token_row] + ex[2],
            )
        self.W, self.K, self.B, self.h = w, w - 1, B, pair_users(B, o.mtp_pair_users)
        if self.h != self.wcfg.h:
            raise ValueError(
                f"pair users {self.h} (ModelOptions.mtp_pair_users) != the contract's h = {self.wcfg.h} (iface.Cfg: pair 0 = users 0..h-1)"
            )
        pairs = None
        if getattr(
            self.parts, "multi", False
        ):  # the 1x4 ring: device d = converter chip mesh_chips[d]; both QSA pairs = canonical rows, per-device pair data
            if o.mesh_chips is None or len(o.mesh_chips) != int(self.mesh.get_num_devices()):
                raise ValueError("a multi-device mesh needs ModelOptions(mesh_chips=<converter chip of every device>)")
            pairs = [int(c) // 2 for c in o.mesh_chips]
            pairs = pairs if len(set(pairs)) > 1 else None
        self.pairs = pairs
        self.feed_pairs, self.lane_mutation = None, 0
        self.check_chips = bool(
            getattr(self.parts, "multi", False)
        )  # every round: the verdict row must be identical on all devices
        self.async_read = os.environ.get("QWEN4_V2_ASYNC_READ", "1") == "1"
        self.read0 = (
            wide_read0()
        )  # QWEN4_V2_READ0=N (unset = 8, 0 = off): device 0's verdict row only, the identity check on rounds 0..2, every N-th and at the end
        self.widths = WP.widths_from_env(w)
        self.v2 = self.vk = WideCtx(
            self.mesh, self.wcfg, self.build.shared, widths=self.widths, dead_rows=o.v2_dead_rows, pairs=pairs
        )
        self.chunk = CP.active() and not _rows_scan_enabled()
        if (
            self.chunk
        ):  # K-A (D-722): the contract + L1 check of the chunked kernel BEFORE the persistent buffers (stack, records) are allocated
            from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step

            phase("wide_gdn_chunk", W=w, B=B, **CP.check_build(gdn_step, B, w), **CP.buffer_bytes(B, w))
        for layer in self.layers:
            layer.enable_vk(self.vk, chunk=True) if self.chunk else layer.enable_vk(self.vk)
        phase(
            "wide_enabled",
            W=w,
            B=B,
            widths=list(self.widths),
            dead_rows=self.vk.dead_rows,
            snapshots_mb=0.0
            if self.chunk
            else round(WP.rounds_snapshots_bytes(self.wcfg) / 2**20, 1),  # V2: no dense slab
        )
        self.committer = self._make_committer()
        if (
            CP.active() and self.committer is not None
        ):  # G-A1: the real chunked round replays by the committer's lane words (one table, every GDN layer)
            for layer in self.layers:
                if layer.kind == "gdn":
                    layer.mix.table, layer.mix.committer = self.committer.table, self.committer
        self.no_draft = True
        self.draft = NoDraft()
        self.paged = getattr(o, "paged", None)
        self.pidx = getattr(o, "pidx", None)
        if self.paged is not None:
            self._wire_paged()
        self.vk.fold_dead(self.layers)
        self.taps = hc_taps.install_from_env(
            self.mesh, self.wcfg.padded_rows
        )  # K-G: the five tap slots, allocated BEFORE any capture (D-177 / D-315); None unless QWEN4_DFL_TAPS=1
        self.expert_log = None
        self.ple_rows2 = self.ple_lane = self.ple_batch = self.commit_batch = None
        self.ple_rows_k = []
        if self.uses_ple:
            batch = (
                WF.ple_batch()
            )  # D-732: ONE PLE pass over the compact rows (QWEN4_WIDE_PLE_BATCH, unset = on, 0 = the per-call path)
            self.ple_rows_k = [self.ple_rows] + (
                [] if batch else [self.parts.alloc_ple_rows() for _ in range(w - 1)]
            )  # the batched pass reads the ONE compact tensor: no per-call buffers (L1)
            self.ple_lane = PleLaneRingW(self.mesh, B, w)
            if (
                self.tiles > 1
            ):  # K-V (D-796): the compact PLE rows / xn per 32-row tile; the one-tile feed modes were refused in ``check_tiles``
                from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed_dev as FD
                from models.demos.blackhole.qwen4_35b_a3b.ttnn.wide_ple_batch import CommitBatchTiles, PleBatchTiles

                self.ple_pack = FD.PleRowsPackedTiles(self.mesh, B, w, WF.HIDDEN, self.tiles)
                self.commit_batch = CommitBatchTiles(self.mesh, self.ple_lane, B, w)
                self.ple_batch = PleBatchTiles(
                    self.mesh, self.ple_lane, B, w, lambda: self.vk.w, xn_keep=self.commit_batch.xn
                )
                self.parts.ple.lane_hook = self.ple_batch
            else:
                if (
                    self.feed_mode != "off" or batch
                ):  # D-724: the fewer-writes feed (lazy: wide_feed_dev imports this module)
                    from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed_dev as FD

                    if self.feed_mode != "off":
                        self.ple_lane = (FD.PleLaneRingD if self.feed_mode == "dev" else FD.PleLaneRingH)(
                            self.mesh, B, w
                        )
                    if self.feed_mode == "dev" or batch:
                        self.ple_pack = FD.PleRowsPacked(self.mesh, B, w, WF.HIDDEN, select=not batch)
                self.parts.ple.lane_hook = self.ple_lane
                if batch:
                    from models.demos.blackhole.qwen4_35b_a3b.ttnn.wide_ple_batch import PleBatch

                    cbatch = (
                        WF.commit_batch()
                    )  # D-734: the commit's ring write as one gather matmul + one where (default on since D-737)
                    if cbatch:
                        from models.demos.blackhole.qwen4_35b_a3b.ttnn.wide_ple_batch import CommitBatch

                        self.commit_batch = CommitBatch(self.mesh, self.ple_lane, B, w)
                    self.ple_batch = PleBatch(
                        self.mesh,
                        self.ple_lane,
                        B,
                        w,
                        lambda: self.vk.w,
                        xn_keep=None if self.commit_batch is None else self.commit_batch.xn,
                    )
                    self.parts.ple.lane_hook = (
                        self.ple_batch
                    )  # the commit keeps the ring object (write masks, where chain)
                elif (
                    WF.commit_batch_explicit()
                ):  # unset (the default) with the PLE batch off = no commit batch, no error
                    raise ValueError(
                        f"{WF.ENV_COMMIT_BATCH}=1 needs {WF.ENV_PLE_BATCH}=1 (the commit gathers from the compact xn of the batched PLE pass)"
                    )
        self._absorb = bool(
            os.environ.get(ENV_ABSORB, "0") == "1"
            and o.hc_absorb
            and all(hasattr(layer, "hc_read_absorbed") for layer in self.layers)
        )
        self._cm = {}  # width -> the commit trace
        self._override = None
        self._forced = self._bypass = False  # ``MtpV2Model._run_stage`` reads them
        self._write0_pos = None
        self._pending_w = None
        self.phase_s = None

    # ---- seams ------------------------------------------------------------------------------------------------------------------------------------------
    def _make_committer(self):
        """K-B1's one-program ``GdnCommitWide`` (``QWEN4_GDN_COMMIT_WIDE=1``) needs the per-layer ``ring_stack`` (one [1, 1, 32 (W + 3), 2048] tensor) and, in SNAPSHOT mode, the dense ``snaps`` slab; the serial path's
        ``GdnShard.enable_vk`` allocates separate per-page tensors, so the flag is refused there.  ``QWEN4_WIDE_GDN=chunk`` (K-A, ``GdnShard.enable_chunk``) provides the stack and no slab: the committer is built in PENDING
        mode (V2: the commit moves the conv ring only, the next round's GDN replays the pending records by the lane word ``adv``).  ``None`` = the interim where-chain commit (``commit_vk``, per layer).
        """
        if _rows_scan_enabled():
            # The scan writes the existing per-page roles/snapshots + head-major snapshots that commit_vk consumes, not
            # K-A's ring_stack: the one-program commit over those SAME tensors is ``GdnCommitPages``.  Without it the
            # commit falls back to ``commit_vk``: a ``where`` chain of 3 + 3 (k - 1) ring ops + k fp32 state ops PER
            # LAYER -- on the served 32-lane tile, 12.7 ms (W = 4) / 29.7 ms (W = 8) for 30 layers of device time,
            # against 3.3 / 3.9 ms for one program (silicon, trace replay).  That regression is what hid the fused
            # GDN's isolated 1.42-1.53x in serving, so the pages commit is the DEFAULT here (0 = the where chain).
            if gdn_pages.disabled():
                return None
            gdn = [layer.mix for layer in self.layers if layer.kind == "gdn"]
            if not all(hasattr(s, "snaps") and s.snaps for s in gdn):
                raise NotImplementedError(
                    f"{gdn_pages.ENV}=0: the commit_vk fallback needs the per-page roles / snapshots of GdnShard.enable_vk too"
                )
            return gdn_pages.GdnCommitPages(gdn, self.mesh, self.W)
        if os.environ.get("QWEN4_GDN_COMMIT_WIDE", "0") != "1":
            if gdn_commit.enabled():  # the server catalog lists the k = 1 levers: not an error, not this round's commit
                logger.info(
                    "QWEN4_GDN_COMMIT=1 is the k = 1 / 2 one-program commit: ignored by the wide round (QWEN4_GDN_COMMIT_WIDE=1 = K-B1, else the where-chain)"
                )
            return None
        gdn = [layer.mix for layer in self.layers if layer.kind == "gdn"]
        if not all(hasattr(s, "ring_stack") for s in gdn):
            raise NotImplementedError(
                "QWEN4_GDN_COMMIT_WIDE=1: GdnCommitWide needs shards with ring_stack + a dense snaps slab (K-A's row kernel layout); GdnShard.enable_vk allocates per-page tensors"
            )
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import commit as C
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_commit.wide import GdnCommitWide

        if CP.active():
            return GdnCommitWide(gdn, self.mesh, self.W, mode=C.PENDING)
        return GdnCommitWide(gdn, self.mesh, self.W)  # flags off: the call is K-H's, argument for argument

    @property
    def wide_widths(self) -> tuple:
        return self.widths

    tiles = (
        1  # K-V (D-796): the carrier tiles; a class default for the host tests that build the model with ``__new__``
    )
    feed_mode = "off"  # class default: the host tests build the model with ``__new__``
    commit_batch = None  # D-734: ``wide_ple_batch.CommitBatch`` under QWEN4_WIDE_COMMIT_BATCH=1
    ple_batch = None  # D-732: the batched PLE pass (``wide_ple_batch.PleBatch``) unless QWEN4_WIDE_PLE_BATCH=0 (None here: the class default of the host tests that build the model with ``__new__``)
    _rot_derived = False

    def _ple(self, R):
        if self.ple_batch is not None:
            return self._ple_batched(R)
        n = 1 if "ple" in self._ablate else self.vk.w
        if self.feed_mode != "dev":
            return ple_vk(self.parts.ple, self.ple_lane, self.ple_rows_k[:n], R, self.vk.rs)
        if not self._rot_derived:  # once per stage trace: the rotated tap masks from the round's slot row
            self.ple_lane.derive_taps()
            self._rot_derived = True
        rows = [self.ple_pack.rows(c) for c in range(n)]  # the call rows of the ONE compact upload
        try:
            return ple_vk(self.parts.ple, self.ple_lane, rows, R, self.vk.rs)
        finally:
            for r in rows:
                ttnn.deallocate(r)

    def _ple_batched(self, R):
        """D-732: all ``vk.w`` calls in ONE ``PleDevice.step`` over the compact rows (the stash / taps by ``PleBatch``).  The dev feed still derives the rotated masks the COMMIT trace reads (``derive_taps``)."""
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.wide_ple_batch import ple_batched

        if (
            self.feed_mode == "dev" and not self._rot_derived and self.commit_batch is None
        ):  # the rotated masks only feed the where-chain's write masks
            self.ple_lane.derive_taps()
            self._rot_derived = True
        return ple_batched(self.parts.ple, self.ple_batch, self.ple_pack.packed, R, self.vk.w)

    def _ple_tiles(self, Rs):
        """K-V (D-796): the batched PLE pass per 32-row tile (``wide_ple_batch.ple_batched_tiles``): the compact residual tiles -> the new residual tiles."""
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.wide_ple_batch import ple_batched_tiles

        return ple_batched_tiles(self.parts.ple, self.ple_batch, self.ple_pack.packed, Rs, self.vk.w)

    # ---- the round body ----------------------------------------------------------------------------------------------------------------------------------
    def _stage_body_tiles(self, st, ctx):
        """K-V (D-796): ``_stage_body`` over the LIST of 32-row carrier tiles (B = 8 K = 7: compact rows 0..31 / 32..63).  Row-wise ops (HC read / write, MoE front, head, argmax) run once per tile on that tile's tensors; the mixers take the whole
        list (GDN: the half-tile permutation + ONE launch, QSA: the lane tile of the pair), the MoE its K-M row-group calls on one weight copy.  Every all-reduce is one seam per tile (the [32, 2048] message of the 32-row round).
        """
        p, vk, T = self.parts, self.vk, self.tiles
        k = vk.w - 1
        Rs = [p.residual(i4) for i4 in self.ids4_t] if st.embed else list(self.R_buf_t)
        if st.name == "P":
            Rs = self._ple_tiles(Rs)
        chain = HcChainTiles(T)
        for i in st.layers:
            if st.name == "ALL" and st.ple and i in self.cfg.ple_layers:
                Rs = self._ple_tiles(chain.flush(Rs))
            layer = self.layers[self.layer_ids.index(i)]
            lc = StepCtx(0, 0, 0, i)
            blocks, coefs, Rs = chain.read(layer, "attn", Rs)
            partials = (
                WideMixers.gdn_tiles(layer, blocks, lc, k) if layer.kind == "gdn" else layer.mixer_vk_tiles(blocks, lc)
            )
            reduced = []
            for part in partials:
                reduced.append((yield Seam("allreduce", i, "attn", part)))
            Rs = chain.write(layer, "attn", reduced, Rs, coefs)
            blocks, coefs, Rs = chain.read(layer, "mlp", Rs)
            partials = layer.moe_tiles(blocks, lc)
            reduced = []
            for part in partials:
                reduced.append((yield Seam("allreduce", i, "mlp", part)))
            Rs = chain.write(layer, "mlp", reduced, Rs, coefs)
        Rs = chain.flush(Rs)
        if st.head:
            self.R_head = Rs
            self._cand_t = []
            for t, R in enumerate(Rs):
                cand = p.tail(p.head_logits(R))
                gathered = yield Seam("candidate_gather", -1, "", cand)
                if not p.can_resolve(gathered):
                    raise RuntimeError("the wide round needs the resolved token row")
                p.resolve(gathered, into=self.token_row_t[t])
                self._cand_t.append(gathered)
            self._cand = self._cand_t[0]
            return
        for R, buf in zip(Rs, self.R_buf_t):
            p.copy_into(R, buf)

    def _stage_body(self, st, ctx):
        if self.tiles > 1:
            return (yield from self._stage_body_tiles(st, ctx))
        self._rot_derived = False
        p, vk = self.parts, self.vk
        k = 0 if "gdn" in self._ablate else vk.w - 1
        R = p.residual(self.ids4) if st.embed else self.R_buf
        if st.name == "P":
            R = self._ple(R)
        chain = HcChain(self._absorb)  # K-G: ``HcChain.read`` copies the five tap blocks (hc_taps.active())
        for i in st.layers:
            if st.name == "ALL" and st.ple and i in self.cfg.ple_layers:
                R = self._ple(chain.flush(R))
            layer = self.layers[self.layer_ids.index(i)]
            lc = StepCtx(0, 0, 0, i)
            block, coef, R = chain.read(layer, "attn", R)
            partial = WideMixers.gdn(layer, block, lc, k) if layer.kind == "gdn" else layer.mixer_vk(block, lc)
            reduced = yield Seam("allreduce", i, "attn", partial)
            R = chain.write(layer, "attn", reduced, R, coef)
            block, coef, R = chain.read(layer, "mlp", R)
            moe_in = vk.fill_dead(block) if vk.dead_rows == "moe" else block
            partial = layer.moe(moe_in, lc)
            if moe_in is not block:
                ttnn.deallocate(moe_in)
            if self.expert_log is not None:
                self.expert_log.record(i, layer)
            reduced = yield Seam("allreduce", i, "mlp", partial)
            R = chain.write(layer, "mlp", reduced, R, coef)
        R = chain.flush(R)
        if st.head:
            self.R_head = R
            logits = p.head_logits(R)
            cand = p.tail(logits)
            gathered = yield Seam("candidate_gather", -1, "", cand)
            self._cand = gathered
            if not p.can_resolve(gathered):
                raise RuntimeError("the wide round needs the resolved token row")
            p.resolve(gathered, into=self.token_row)
            return
        p.copy_into(R, self.R_buf)

    # ---- host feeds ----------------------------------------------------------------------------------------------------------------------------------------
    def _feed_positions(self, pos):
        lp = I.lane_positions(
            self.wcfg, pos
        )  # the compile width's lanes: lane j of a user at p + j whatever the round's width
        pd, pairs = self.vk.pd, self.feed_pairs or self.pairs
        for layer in self.layers:
            layer.set_lane_pos(lp, pd, pairs)

    def _feed_ple_round(self, rows_tok: np.ndarray, w: int) -> np.ndarray:
        """``rows_tok`` [B, w]: uploads the w PLE row buffers (lane u of call c = row c of user u); returns the host contexts after 0 .. w tokens [B, w + 1, C]."""
        host, n = self.parts.ple_host, rows_tok.shape[0]
        rows, ctx_after = host.table.lookup_tokens_lanes(rows_tok.astype(np.int64), host.contexts[:n])
        if (
            self.feed_mode == "dev" or self.ple_batch is not None
        ):  # ONE compact upload; the traces select the call rows / read the compact rows
            self.ple_pack.upload(rows)
        elif self.feed_mode == "host":  # persistent staging, one assignment
            if getattr(self, "_ple_stage", None) is None:
                self._ple_stage = torch.zeros(self.W, self.opts.users, rows.shape[2], dtype=torch.int16)
            WF.stage_rows(self._ple_stage, rows)
            for c in range(w):
                self.parts.upload_ple_rows(self._ple_stage[c].view(torch.bfloat16), self.ple_rows_k[c])
        else:
            for c in range(w):
                st = torch.zeros(self.opts.users, rows.shape[2], dtype=torch.int16)
                st[:n] = torch.from_numpy(np.ascontiguousarray(rows[:, c]))
                self.parts.upload_ple_rows(st.view(torch.bfloat16), self.ple_rows_k[c])
        return ctx_after

    def _feed_taps(self, pos, w):
        """Launch side of the PLE ring feed: the tap masks of the round and the write mask of row 0."""
        if (
            self.ple_batch is not None
        ):  # D-732: ONE carrier slot row (the masks are derived in the trace) + the lane slot row / write mask of row 0 the commit reads
            self.ple_batch.set_slots(pos, w)
            if self.commit_batch is not None:  # D-734: the commit's masks are fed after the verdict (``_feed_writes``)
                return
            if self.feed_mode == "dev":
                self.ple_lane.set_slots(pos)
            else:
                self.ple_lane.set_write0(pos)
            return
        if self.feed_mode == "dev":
            self.ple_lane.set_slots(pos)
        elif self.feed_mode == "host":
            self.ple_lane.set_feed(pos, w)
        else:
            self.ple_lane.set_taps(pos, w)
            self.ple_lane.set_write0(pos)

    def _feed_writes(self, pos, adv, w):
        """Commit side: the advance (dev) / the write masks of rows 1 .. w - 1 (the row-0 mask was fed at the launch unless the commit's positions differ)."""
        ring = self.ple_lane
        if (
            self.commit_batch is not None
        ):  # D-734: two small masks (any write per slot / lane, the gather row) instead of W write masks / adv32
            self.commit_batch.set_masks(pos, adv, w)
            return
        stale = self._write0_pos is None or not np.array_equal(self._write0_pos, pos)
        if self.feed_mode == "dev":
            if (
                stale
            ):  # a commit at other positions than the launched round's (never in generate_wide): re-derive eagerly
                ring.set_slots(pos)
                ring.derive_taps()
            ring.set_adv32(adv)
            return
        if stale:
            ring.set_write0(pos)
        if self.feed_mode == "host":
            ring.set_write_rows(pos, adv, w)
        else:
            for c in range(1, w):
                ring.set_write(c, pos, adv)

    # ---- one round -----------------------------------------------------------------------------------------------------------------------------------------
    def launch_wide(self, x, d, pos, width=None, commit=None, feed=None) -> WideLaunch:
        """Feed + launch the stages of one verify round of ``width`` rows per user (x [B], d [B, width - 1], pos [B]) and queue the D2H of the verdict row; nothing is read.  ``commit`` = (pos, adv) of the previous round,
        issued first (K-F ``commit_folds``)."""
        w = self.W if width is None else int(width)
        if w not in self.widths:
            raise ValueError(f"width {w} is not compiled (wide_widths {self.widths})")
        if feed is not None:
            raise ValueError("MtpWideModel does not take a feed stage (takes_feed is False)")
        if commit is not None:
            self.commit_wide(*commit)
        t0 = time.perf_counter()
        if self._pending:
            raise RuntimeError(
                "MtpWideModel.round: the previous round was not committed (one commit per round, in order)"
            )
        B = self.B
        x = torch.as_tensor(x, dtype=torch.int64).reshape(-1)
        d = torch.as_tensor(d, dtype=torch.int64).reshape(B, w - 1)
        pos = np.asarray(pos, dtype=np.int64)
        if x.numel() != B or pos.shape != (B,):
            raise ValueError(f"rounds need all {B} users (x {tuple(x.shape)}, pos {pos.shape})")
        if int(pos.max()) + w > self.opts.context:
            raise ValueError(f"position {int(pos.max())} + {w} exceeds the context {self.opts.context}")
        if self.paged is not None:
            self._paged_round_start(None)  # freeze the wiring (first call), refresh the device block table
        self.vk.select(w)
        ids = torch.from_numpy(
            I.pack_ids(WP.cfg_of(B, w), x.numpy(), d.numpy()).astype(np.int64)
        )  # compact rows, padded rows = row 0's token
        if self.tiles > 1:  # K-V: tile t = compact rows 32 t .. 32 t + 31
            for t, buf in enumerate(self.ids4_t):
                self.parts.upload_ids(ids[I.TILE_ROWS * t : I.TILE_ROWS * (t + 1)], buf)
        else:
            self.parts.upload_ids(ids, self.ids4)
        tp = self._ph("ids", t0)
        self._feed_positions(pos)
        tp = self._ph("lane_pos", tp)
        ctx_after = None
        if self.uses_ple:
            ctx_after = self._feed_ple_round(torch.cat([x.reshape(B, 1), d], dim=1).numpy(), w)
            tp = self._ph("ple_rows", tp)
            self._feed_taps(pos, w)
            self._write0_pos = pos.copy()
            tp = self._ph("ple_taps", tp)
        ctx = StepCtx(
            0, w, w
        )  # the trace key carries the width (stages with a GDN layer: gdn_phase, the PLE stage: ple_phase)
        flags = [self._run_stage(st, ctx)[1] for st in self.stages]
        tp = self._ph("stages_launch", tp)
        pending = None
        dev0 = self.check_chips and not self._full_check_round()  # QWEN4_V2_READ0: one reader instead of one per device
        if dev0:
            try:
                pending = self.parts.read_dev0_async(self._token_rows())
            except Exception as e:  # noqa: BLE001 - an API problem must not cost the round: full reads for good
                self.read0, dev0 = 0, False
                logger.warning("QWEN4_V2_READ0: device-0 read unavailable (%s: %s): full reads", type(e).__name__, e)
        if self.check_chips and self.async_read and not dev0:  # the D2H queues behind the stage launches: one wake-up
            try:
                pending = self.parts.read_all_async(self._token_rows())
            except Exception as e:  # noqa: BLE001 - an API problem must not cost the round: blocking reads for good
                self.async_read = False
                logger.warning("async verdict read unavailable (%s: %s): blocking reads", type(e).__name__, e)
        self.stats["steps"] += 1
        self._pending, self._pending_w = True, w
        return WideLaunch(w, pos, ctx_after, flags, pending, t0, dev0)

    def read_wide(self, h: WideLaunch):
        """Finish a launched round: ``WideOut`` (K-F)."""
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.wide import WideOut

        tp = time.perf_counter()
        y = self._read_verdict(h)
        self._ph("read_wait", tp)
        return WideOut(y=y, width=h.w, ctx_after=h.ctx_after, taps=self.taps, drafts_by_adv=None, device_adv=None)

    def _token_rows(self) -> tuple:
        """The resolved token rows to read: ``(token_row,)``, or one per 32-row tile of a multi-tile round (K-V, D-796)."""
        return tuple(self.token_row_t) if self.tiles > 1 else (self.token_row,)

    def _read_verdict(self, h: WideLaunch) -> np.ndarray:
        B, w = self.B, h.w
        if h.dev0:
            fin = self.parts.read_dev0_finish(h.pending)
            row = torch.cat(fin) if self.tiles > 1 else fin[0]
        elif self.check_chips:
            row = self._checked_row(h.pending, w)
        elif self.tiles > 1:
            raise NotImplementedError(
                "a multi-tile round reads the resolved token rows of the 1 x 4 mesh (check_chips)"
            )
        else:
            row = self.parts.read_tokens(self.token_row, self._cand, self.chip)
        return np.stack([row[j * B : (j + 1) * B].numpy() for j in range(w)], axis=1)

    def _checked_row(self, pending, w) -> torch.Tensor:
        """The verdict row of every device (``pending`` = ``read_all_async``, else a blocking read), identical on all of them (``ChipMismatch``); device 0's row."""
        B = self.B
        if pending is not None:
            fin = self.parts.read_all_finish(pending)
        else:
            fin = [self.parts.read_tokens_all(r) for r in self._token_rows()]
        a = torch.cat(fin, dim=1) if self.tiles > 1 else fin[0]  # [devices, 32 tiles]
        bad = (a != a[0]).any(dim=1).nonzero().flatten().tolist()
        if bad:
            raise ChipMismatch(
                f"verdict row differs on device(s) {bad} vs device 0 (round {self.stats['steps']}): d0 {a[0][: B * w].tolist()} vs {[a[d][: B * w].tolist() for d in bad]}"
            )
        return a[0]

    def final_chip_check(self):
        """``QWEN4_V2_READ0``: one full identity check of the last verdict row (the rounds in between read device 0 only); the row survives the commit."""
        if self.check_chips and self.read0:
            self._checked_row(None, getattr(self, "_pending_w", self.W))

    def round_wide(self, x, d, pos, width=None, commit=None, feed=None):
        return self.read_wide(self.launch_wide(x, d, pos, width=width, commit=commit, feed=feed))

    def round(self, x, d, pos, width=None):
        """``MtpVkModel.round`` shape: ``(WideRound, ctx_after)`` (the demo / tests)."""
        h = self.launch_wide(x, d, pos, width=width)
        out = self.read_wide(h)
        return WideRound(np.asarray(out.y), time.perf_counter() - h.t0, all(h.flags), h.w), out.ctx_after

    # ---- commit --------------------------------------------------------------------------------------------------------------------------------------------
    def _commit_body(self, w: int):
        self.vk.derive_masks()
        if (
            self.committer is not None
        ):  # K-B1: ONE program for every GDN layer (ring roles + state by the per-lane advance)
            self.committer.run()
        else:
            for layer in self.layers:
                layer.commit_vk(k=w - 1)
        if self.commit_batch is not None:
            self.commit_batch.commit(w)
        elif self.ple_lane is not None:
            self.ple_lane.commit(w)

    def commit_wide(self, pos, adv, live=None):
        """Per lane commit of the pending round: ``adv`` [B] in 1 .. w (an idle lane 1).  Callable between rounds (K-F folds it into the next ``launch_wide``).  ``live`` [B] bool (default all live): the idle lanes' table word is
        0 (K-A's V2 prologue replays nothing on them: an admitted lane's state must not see a stale record); only the PENDING committer uses it.
        """
        tp = time.perf_counter()
        if not self._pending:
            raise RuntimeError("MtpWideModel.commit: no uncommitted round (a commit is not idempotent)")
        w = self._pending_w
        adv = np.asarray(adv, dtype=np.int64).reshape(-1)
        if adv.shape != (self.B,) or int(adv.min()) < 1 or int(adv.max()) > w:
            raise ValueError(f"advance index must be {self.B} values in 1..{w}, got {adv.tolist()}")
        pos = np.asarray(pos, dtype=np.int64)
        self._pending = False
        self.vk.set_adv(adv)
        if self.committer is not None:
            self.committer.set_adv(adv) if live is None else self.committer.set_adv(adv, live=live)
        if self.ple_lane is not None:
            self._feed_writes(pos, adv, w)
            self._write0_pos = None
        tp = self._ph("accept_masks", tp)
        if self.opts.use_trace and self.driver is not None:
            cm = self._cm.get(w)
            if cm is None:
                self._commit_body(w)
                self.driver.sync()
                self._cm[w], _ = self.driver.capture(lambda: self._commit_body(w))
            else:
                self.driver.replay(cm, blocking=False)
                self._ph("commit_launch", tp)
        else:
            self._commit_body(w)

    commit = commit_wide

    def _handles(self, w: int) -> list:
        ctx = StepCtx(0, w, w)
        out = []
        for st in self.stages:
            entry = self._traces.get(st.key(ctx))
            if entry is None:
                raise KeyError(
                    f"variant {st.key(ctx)} of width {w} not captured yet (run rounds + commits at this width first)"
                )
            out.append(entry[0])
        return out

    def _timed(self, fn, reps: int, windows: int):
        wins = []
        for _ in range(windows):
            self.driver.sync()
            t0 = time.perf_counter()
            for _ in range(reps):
                fn()
            self.driver.sync()
            wins.append((time.perf_counter() - t0) / reps * 1e6)
        wins.sort()
        return wins[len(wins) // 2], wins[0]

    def round_us(self, w=None, reps: int = 20, windows: int = 5, with_min: bool = False):
        """Replay-only microseconds of (the stage traces of width ``w`` back to back, the commit trace of width ``w``): median over the windows, ``with_min`` appends the two minima.  Both must have been captured
        (rounds + commits ran at that width); the G1 window's per-width numbers (the width slope = c)."""
        w = self.W if w is None else int(w)
        handles = self._handles(w)
        if w not in self._cm:
            raise KeyError(f"the commit trace of width {w} is not captured yet")
        rnd, rnd_min = self._timed(lambda: [self.driver.replay(h, blocking=False) for h in handles], reps, windows)
        com, com_min = self._timed(lambda: self.driver.replay(self._cm[w], blocking=False), reps, windows)
        return (rnd, com, rnd_min, com_min) if with_min else (rnd, com)

    def stage_us(self, w=None, reps: int = 10, windows: int = 3) -> list:
        """Replay-only median microseconds of each stage trace of width ``w`` on its own (the per-stage split of ``round_us``'s first figure)."""
        w = self.W if w is None else int(w)
        return [
            round(self._timed(lambda h=h: self.driver.replay(h, blocking=False), reps, windows)[0], 1)
            for h in self._handles(w)
        ]

    def reset_state(self):
        Qwen4Model.reset_state(self)
        self._pending = False
        if (
            getattr(self, "chunk", False) and self.committer is not None
        ):  # a fresh sequence: no lane replays a record of the previous one
            self.committer.set_adv(np.zeros(self.B, dtype=np.int64), live=np.zeros(self.B, dtype=bool))
        if self.ple_lane is not None:
            self.ple_lane.reset()

    def close(self):
        if self.driver is not None:
            for handle in self._cm.values():
                self.driver.release(handle)
        self._cm.clear()
        Qwen4Model.close(self)

    # ---- prefill + rounds (the in-process demo) -------------------------------------------------------------------------------------------------------------
    def generate_wide(
        self, prompts, new_tokens: int, *, width=None, draft_hook=None, on_round=None, force=None
    ) -> WideResult:
        """Greedy decode of B equal-length prompts, per-user advance 1 .. w.  ``draft_hook(round, emitted, d [B, w - 1]) -> d`` gives the drafts (zeros without a hook: every round advances 1, the plain greedy ids).
        The emitted ids equal the plain greedy ids of the same build whatever the drafts are (the gate: tokens bit-equal to the production W = 2 path).
        ``force`` (default None = the loop above, unchanged; K-A's token-identity A/B, ``tests/perf/gdn/ti_ab.py``): TEACHER FORCING, an object with ``first(x [B]) -> x`` (called once with the prefill's first token) and
        ``verdict(round, emitted, v, d, y) -> v`` (called with each round's ``iface.Verdict`` before it is committed; may replace ``emitted`` / ``x_next`` but not ``adv``): the committed stream is the reference's, the
        mismatches are the harness's to record.
        """
        w = self.W if width is None else int(width)
        B, host, k = self.B, (self.parts.ple_host if self.uses_ple else None), w - 1
        if len(prompts) != B or len({len(p) for p in prompts}) != 1:
            raise ValueError(f"{B} prompts of one length")
        P = len(prompts[0])
        if P + new_tokens + w > self.opts.context:
            raise ValueError("context too small")
        tp = time.perf_counter()
        traced, self.opts.use_trace = self.opts.use_trace, False
        self.reset_state()
        pr = torch.as_tensor(prompts, dtype=torch.int64)
        pos = np.zeros(B, dtype=np.int64)
        t, full = 0, np.full(B, w, dtype=np.int64)
        while P - t >= w:  # forced-accept rounds over the groups (t .. t + w - 1)
            ro, ctx_after = self.round(pr[:, t].clone(), pr[:, t + 1 : t + w].clone(), pos, width=w)
            self.commit_wide(pos, full)
            if host is not None:
                host.contexts[:B] = ctx_after[:, w]
            pos += w
            t += w
        r = (
            P - t
        )  # 0 .. w - 1 prompt tokens left: one round, the tail rows true, the rest wrong drafts (never committed)
        if r > 0:
            d = torch.zeros(B, k, dtype=torch.int64)
            d[:, : r - 1] = pr[:, t + 1 : t + r]
            ro, ctx_after = self.round(pr[:, t].clone(), d, pos, width=w)
            self.commit_wide(pos, np.full(B, r, dtype=np.int64))
            if host is not None:
                host.contexts[:B] = ctx_after[:, r]
            pos += r
            x = torch.as_tensor(ro.y[:, r - 1]).clone()
        else:
            x = torch.as_tensor(ro.y[:, k]).clone()
        d = torch.zeros(B, k, dtype=torch.int64)
        if force is not None:
            x = torch.as_tensor(force.first(x)).clone()
        emitted = [[int(x[u])] for u in range(B)]
        prefill_s, tr = time.perf_counter() - tp, time.perf_counter()
        self.opts.use_trace = traced
        rounds, cfg = [], WP.cfg_of(B, w)
        while min(len(e) for e in emitted) < new_tokens:
            if draft_hook is not None:
                d = torch.as_tensor(draft_hook(len(rounds), emitted, d)).reshape(B, k)
            ro, ctx_after = self.round(x, d, pos, width=w)
            v = I.verdict(cfg, ro.y, d.numpy(), pos)
            if force is not None:
                v = force.verdict(len(rounds), emitted, v, d.numpy(), ro.y)
            self.commit_wide(pos, v.adv)
            for u in range(B):
                emitted[u].extend(v.emitted[u])
            x = torch.as_tensor(v.x_next).clone()
            if host is not None:
                host.contexts[:B] = ctx_after[np.arange(B), v.adv]
            rounds.append(dict(pos=pos.tolist(), acc=v.a.tolist(), adv=v.adv.tolist(), width=w))
            if on_round is not None:
                on_round(rounds[-1], ro)
            pos = v.p_next
        self.final_chip_check()
        return WideResult([e[:new_tokens] for e in emitted], rounds, prefill_s, time.perf_counter() - tr)
