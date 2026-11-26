# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tencent/Hy4-preview on the 8x4 mesh with BOTH ways into a conversation: the prefill stack (up to 4,096 prompt
tokens of one row in one pass, during which no row decodes) and the fused decode step (one token for each of the 8
rows in one pass). Both weight sets are resident; the stack's passes and the decode step are trace replays in one
process (PLAN.md section 24; tests/test_prefill_beside_decode.py is this order as a test).

    model = PrefillDecodeModel.open(layers=78)          # or PrefillDecodeModel(mesh_device, ...) on an open mesh
    model.reset_row(r)                                  # row r's conversation starts empty
    model.prefill(r, ids, 0, n)                         # ONE pass: ids[0:n] at positions [0, n); next position n
    model.reset_row(r, keep=n - 1)                      # the step of the last prompt token gives the first new token
    out = model.step(tokens, positions)                 # as DecodeModel.step

The interface is decode_model.DecodeModel's (rows, max_positions, reset_row, step, read_logits, status, close) plus
``prefill``; a serving loop sees ``supports_prefill``, ``prefill_chunk`` and ``prefill_grid``.

Start-up order (each line after the lines above it):
  a. the prefill stack in trace mode in its tp32 layout, its two caches for 8 rows of max_positions positions, its
     programs compiled with nothing of the decode step in L1
  b. a DRAM ballast holds the range the decode model will take (reserve.DramReserve)
  c. the stack's trace captured
  d. every free DRAM block plugged, the ballast freed: the decode model on the stack's caches (DecodeModel(stores=),
     append "truncate" and the latent scale: the stack's pack cuts toward zero), two warm-up passes of all rows on
     token 0 (the first compiles the step, the second is its capture and first replay), between them the restore
     program made, launched and captured; the plugs freed, every DRAM buffer of the decode side checked to lie in
     the range
A prefill pass is followed by one replay of the restore trace (the stack's programs write L1 the decode step owns),
inside ``prefill``: the caller never sees a state in which a step may not run.

What a row holds after the warm-up: token 0's rows at positions 0 and 1, which the first prefill pass or step of a
conversation overwrites.
"""

from __future__ import annotations

import time

from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.model import reserve as RS
from models.experimental.hy4_preview.fused.model.decode_model import MESH, DecodeModel
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock
from models.experimental.hy4_preview.tt import prefill_bridge as pb

TRACE_REGION = 256 << 20  # the stack's trace (145 MB at 78 layers) and the decode step's
LATENT_SCALE = 1.0430  # (fused/README.md "Accuracy": the stack's truncating pack)
# DRAM a chip the decode side takes at a depth, measured (the range is asked for with some room): 6 layers 2,420 MB,
# 78 layers 15,710 MB
RESERVE_GB = {6: 3.0, 78: 16.5}  # (78 layers: 15,709 MB with experts tp32, 16,002 MB with tp8g4)
# DRAM a chip one prefill pass works in, outside the range (the trace's own tensors: its capture needs them free, and
# every replay writes them, so nothing else may ever live there). Measured at 78 layers, tp32: a capture with 1,018 MB
# free passed, one with 845 MB ran out in the middle of the capture, after which the mesh could not be closed.
PREFILL_WORK_MB = {6: 256, 78: 960}
# With layers whose experts the stack reads sliced from the shared tensors: the sliced path's work tensors are larger
# (a dispatch buffer of 226 MB, the op's output and its untilized copy; arithmetic from the shapes, not a capture)
SHARED_WORK_MB = 400
# DRAM a chip a shared layer's gate | up tensor takes outside the decode range (116,785,536 B)
SHARED_GATE_UP_MB = 112


class PrefillDecodeModel:
    rows: int = ROWS
    supports_rewind: bool = True
    supports_prefill: bool = True
    prefill_chunk: int = pb.CHUNK  # the most tokens one prefill pass writes
    prefill_grid: int = pb.CHUNK  # a prefill pass starts at a multiple of this

    def __init__(
        self,
        mesh_device,
        layers=78,
        max_positions=65_536,
        keep_logits=False,
        prefill_layout="tp32",
        reserve_gb=None,
        mlp_split="tp8g4",
        check_every=64,
        stores=None,
        shared_layers=(),
    ):
        """shared_layers: MoE layers whose routed experts exist ONCE: their gate | up tensor (fused/moe/prepare.py
        format 2, under HY4_MOE_SHARED) is loaded first, the stack reads it through per-expert views (its MoE of
        that layer runs sliced: tt/hy4/shared_experts.py) and the decode model streams the same tensor. Every MoE
        layer of the decode side is then in the shared order (expert_order="shared"); experts tp8g4 only.
        max_positions: positions a row holds (frames of 8,192); the stack's caches are allocated for 8 rows of it
        (1,805 B a position a chip over the 78 + 21 layer slots). reserve_gb: the DRAM range of the decode side, per
        chip (default by depth). stores: only on the mock, where no stack is built: two tensors of the stack's
        layout (tests)."""
        t0 = time.perf_counter()
        self.mesh, self.layers = mesh_device, int(layers)
        self.bridge = self.reserve = self.pf = self.restore = self.restore_trace = self.dm = None
        self.passes, self.prefill_s, self.restore_s = 0, 0.0, 0.0
        self.shared_layers = sorted(int(n) for n in shared_layers)
        self.shared = {}  # layer -> {"gate_up": tensor, "down": the stack's own down slices}
        assert all(0 < n < self.layers for n in self.shared_layers), (self.shared_layers, self.layers)
        assert not self.shared_layers or mlp_split == "tp8g4", "shared experts are the 8-chip-group layout's"
        reserve = int(float(reserve_gb if reserve_gb is not None else RESERVE_GB.get(self.layers, 16.5)) * (1 << 30))
        if reserve_gb is None:  # (the shared layers' gate | up streams are not allocated inside the range)
            reserve -= len(self.shared_layers) * SHARED_GATE_UP_MB << 20
        banks = RS.dram_view(mesh_device)["banks"]
        try:
            if is_mock():
                assert stores is not None, "the mock builds no prefill stack: stores=(latent rows, index keys)"
            else:
                from models.experimental.hy4_preview.fused.kv_store.engine import StackPrefill

                self._load_shared()
                self.bridge = pb.PrefillBridge(
                    mesh_device,
                    num_layers=self.layers,
                    num_users=ROWS,
                    max_seq_len=int(max_positions),
                    use_trace=True,
                    layout=prefill_layout,
                )
                try:
                    self.bridge.build()
                finally:
                    self._unregister_shared()
                stores = (self.bridge.kv_caches.kvpe.storage, self.bridge.kv_caches.index)
            t_stack = time.perf_counter() - t0
            self.reserve = RS.DramReserve(mesh_device, reserve // banks)
            if not is_mock():
                free, need = RS.dram_view(mesh_device)["free"] * banks >> 20, PREFILL_WORK_MB.get(self.layers, 960)
                need += SHARED_WORK_MB if self.shared_layers else 0
                assert free >= need, (
                    f"{free} MB of DRAM a chip is free beside the stack ({max_positions} positions a row) and a "
                    f"{reserve >> 20} MB range; a prefill pass works in {need} MB: fewer positions or a smaller range"
                )
                runtime, caches = self.bridge.runtime, self.bridge.kv_caches
                runtime.capture_trace(caches)
                ttnn.synchronize_device(mesh_device)
                self.pf = StackPrefill(runtime, caches, mesh_device, pb.MESH, trace=True)
            before = RS.buffers(mesh_device, "DRAM")
            self.reserve.plug()
            self.reserve.open()
            t1 = time.perf_counter()
            self.dm = dm = DecodeModel(
                mesh_device,
                layers=self.layers,
                max_positions=int(max_positions),
                trace=True,
                keep_logits=keep_logits,
                check_every=check_every,
                mlp_split=mlp_split,
                append="truncate",
                latent_scale=LATENT_SCALE,
                stores=stores,
                **(
                    dict(expert_order="shared", shared_streams={n: t["gate_up"] for n, t in self.shared.items()})
                    if self.shared_layers
                    else {}
                ),
            )
            self.max_positions, self.supports_logits = dm.max_positions, dm.supports_logits
            # the warm-up inside the range: pass 1 compiles the step; the restore program; pass 2 is the step's capture
            dm.step([0] * ROWS, [0] * ROWS)
            self._mark_per_step([0] * ROWS, [1] * ROWS)
            self.restore = dm.st.make_restore()
            self.restore.launch()  # (compiled here, before the step's capture; the step is at rest: it changes nothing)
            ttnn.synchronize_device(mesh_device)
            if not is_mock():
                self.restore_trace, _ = tracing.capture(mesh_device, self.restore.launch)
                ttnn.synchronize_device(mesh_device)
            dm.step([0] * ROWS, [1] * ROWS)
            used, outside = self.reserve.close(before)
            assert not outside, f"DRAM tensors of the decode side outside the reserved range: {outside}"
            status = {} if is_mock() else dm.status()
            assert not status, f"the warm-up left a status: {str(status)[:600]}"
            for r in range(ROWS):
                dm.reset_row(r)
            logger.info(
                f"HY4_PDM PrefillDecodeModel: {self.layers} layers, {self.max_positions} positions a row, prefill stack "
                f"{prefill_layout} built in {t_stack:.0f} s, decode model and both captures in {time.perf_counter() - t1:.0f} s "
                f"({used * banks >> 20} MB a chip of a {reserve >> 20} MB reserve; experts of layers "
                f"{self.shared_layers or 'none'} in one copy); {self.restore.summary()}; "
                f"DRAM a chip {pb.dram(mesh_device)}"
            )
        except BaseException:
            self.close()
            raise

    def _load_shared(self):
        """The shared layers' tensors, loaded before anything else of either model, and registered for the stack's
        build (tt/hy4/shared_experts.py: the prefill block builds a registered layer's MoE sliced)."""
        if not self.shared_layers:
            return
        import os

        from models.demos.deepseek_v3_d_p.tt.hy4 import shared_experts
        from models.experimental.hy4_preview.fused.moe import prepare as MP

        root = os.environ.get("HY4_MOE_SHARED", MP.DEFAULT_OUT)
        for n in self.shared_layers:
            self.shared[n] = MP.load_shared(self.mesh, root, n, "tp8g4", kinds=("gate_up", "down"))
            shared_experts.register(
                n, shared_experts.SharedExpertTensors(self.shared[n]["gate_up"], self.shared[n]["down"])
            )
        logger.info(
            f"HY4_PDM shared experts: layers {self.shared_layers} loaded from {root}; DRAM a chip {pb.dram(self.mesh)}"
        )

    def _unregister_shared(self):
        if self.shared_layers:
            from models.demos.deepseek_v3_d_p.tt.hy4 import shared_experts

            shared_experts.clear()

    def _mark_per_step(self, tokens, positions):
        """The L1 tensors the host writes before EVERY step: found by writing a step's inputs once more and seeing which
        registered tensors were written. The restore leaves them alone and its image is not stale because of them."""
        hw = self.dm.st.hw
        before = {a: e.writes for a, e in hw.live().items()}
        self.dm._inputs(tokens, positions)
        ttnn.synchronize_device(self.mesh)
        for a, e in hw.live().items():
            if e.writes != before.get(a):
                e.per_step = True

    # ------------------------------------------------------------------------------------------ the interface
    def reset_row(self, row: int, keep: int = 0) -> None:
        self.dm.reset_row(row, keep)

    def step(self, tokens, positions, want_logits: bool = False):
        return self.dm.step(tokens, positions, want_logits)

    def prefill(self, row: int, ids, start: int, end: int) -> None:
        """ONE pass of the prefill stack: tokens ids[start:end] of row ``row`` at positions [start, end). start is a
        multiple of prefill_grid, 0 < end - start <= prefill_chunk, and the row holds ids[:start] at positions
        [0, start) already. No row decodes meanwhile. Afterwards the row holds [0, end) and its next position is
        ``end``; the decode step's L1 state is restored."""
        assert 0 <= row < ROWS, row
        assert start % self.prefill_grid == 0 and 0 < end - start <= self.prefill_chunk, (start, end)
        assert end <= len(ids) and end < self.max_positions, (end, len(ids), self.max_positions)
        assert start <= self.dm.next_position(
            row
        ), f"row {row}: a pass from {start}, but the row holds positions below {self.dm.next_position(row)} only"
        if is_mock():
            self.dm.adopt_row(row, end)
            return
        t0 = time.perf_counter()
        self.pf(row, start, end, ids)
        t1 = time.perf_counter()
        assert not self.restore.stale(), "the restore image is stale: a stored L1 tensor was written since it was made"
        ttnn.execute_trace(self.mesh, self.restore_trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(self.mesh)
        t2 = time.perf_counter()
        self.passes, self.prefill_s, self.restore_s = (
            self.passes + 1,
            self.prefill_s + t1 - t0,
            self.restore_s + t2 - t1,
        )
        self.dm.adopt_row(row, end)

    # ------------------------------------------------------------------------------------------ host views
    def next_position(self, row: int) -> int:
        return self.dm.next_position(row)

    def read_logits(self):
        return self.dm.read_logits()

    def read_selection(self):
        return self.dm.read_selection()

    def status(self) -> dict:
        return self.dm.status()

    def release_trace(self):
        if self.dm is not None:
            self.dm.release_trace()

    # ------------------------------------------------------------------------------------------ open / close
    @classmethod
    def open(cls, trace_region_size=TRACE_REGION, **kwargs) -> "PrefillDecodeModel":
        """Open the 8x4 mesh (decode_model.mesh_requirements with this module's trace region) and build the model on
        it; the mesh is then this object's to close."""
        from tt_py_test_utils_common.device_params import get_updated_device_params

        params = get_updated_device_params(dict(pb.device_params(), trace_region_size=int(trace_region_size)))
        fabric_config, reliability = params.pop("fabric_config"), params.pop("reliability_mode")
        router = params.pop("fabric_router_config")
        ttnn.set_fabric_config(
            fabric_config,
            reliability,
            None,
            ttnn.FabricTensixConfig.DISABLED,
            ttnn.FabricUDMMode.DISABLED,
            ttnn.FabricManagerMode.DEFAULT,
            router,
        )
        mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*MESH), **params)
        model = None
        try:
            model = cls(mesh, **kwargs)
        finally:
            if model is None:
                for submesh in mesh.get_submeshes():
                    ttnn.close_mesh_device(submesh)
                ttnn.close_mesh_device(mesh)
                ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        model._opened = True
        return model

    def close(self) -> None:
        """Both traces released, the registry taken off ttnn, the stack released (its trace before the mesh closes:
        tt_prefill_runtime.release_trace), the mesh closed if open() opened it. Call it from the thread that built the
        model, once, after the last pass. Safe on a half-built model."""
        from models.experimental.hy4_preview.fused.model import hostwrites

        steps = []
        if self.restore_trace is not None:
            steps.append(lambda: ttnn.release_trace(self.mesh, self.restore_trace))
        if self.dm is not None:
            steps.append(self.dm.release_trace)
        steps.append(hostwrites.uninstall)
        if self.reserve is not None:
            steps.append(self.reserve.release)
        if self.bridge is not None:
            steps.append(self.bridge.close)

        def free_shared():
            for tensors in self.shared.values():
                for tensor in tensors.values():
                    ttnn.deallocate(tensor)
            self.shared = {}

        steps.append(free_shared)
        errors = []
        for step in steps:
            try:
                step()
            except Exception as error:  # (keep going: a half-released model must not stop the mesh from closing)
                errors.append(f"{getattr(step, '__name__', 'step')}: {error}")
        self.restore_trace = self.dm = self.reserve = self.bridge = None
        if getattr(self, "_opened", False):
            self._opened = False
            for submesh in self.mesh.get_submeshes():
                ttnn.close_mesh_device(submesh)
            ttnn.close_mesh_device(self.mesh)
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        assert not errors, f"closing the model: {errors}"
