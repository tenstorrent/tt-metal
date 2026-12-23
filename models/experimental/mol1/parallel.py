# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""4-chip Blackhole QuietBox (2x2 / 1x4) CCL helper and trunk sharding utilities for Mol-1.

Provides ``Mol1CCLHelper`` wrapping ``models.tt_dit.parallel.manager.CCLManager`` with
persistent ping-pong DRAM buffers and semaphores so the 20-cycle Mol-1 trunk runs
4-way row-sharded (``z`` sharded on dim 0 as ``[N_pad/4, N_pad, C]``) with zero per-call
allocation barriers and clean fallback to single-chip (``1x1``) or replicated execution.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
from loguru import logger

import ttnn
from models.experimental.mol1.ops.common import (
    TILE_SIZE,
    _split_fp32_to_bf16_pair,
    make_key_padding_bias_mask,
    round_up_tile,
)
from models.tt_dit.parallel.manager import CCLManager


def _env_flag_enabled(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw not in ("0", "false", "no", "off")


def is_trunk_parallel_enabled(mesh_device: ttnn.MeshDevice) -> bool:
    """Return True iff 4-chip trunk parallelism should be active on ``mesh_device``.

    Gated by ``MOL1_TRUNK_PARALLEL`` (default ``"1"`` on multi-device meshes with active fabric,
    set ``"0"`` to force replicated single-chip-equivalent trunk for A/B benchmarking).
    Automatically falls back to ``False`` on 1-chip meshes or meshes opened with ``FABRIC_DISABLED``.
    """
    if int(mesh_device.get_num_devices()) <= 1:
        return False
    if not _env_flag_enabled("MOL1_TRUNK_PARALLEL", default=True):
        return False
    try:
        fabric = ttnn.get_fabric_config(mesh_device)
        if fabric == ttnn.FabricConfig.DISABLED:
            logger.warning(
                "[Mol1Parallel] Mesh has >1 devices but fabric is DISABLED; "
                "falling back to replicated trunk. Call open_mol1_mesh_device() to enable 4-chip trunk parallelism."
            )
            return False
    except Exception:
        return False
    return True


_PARENT_MESH_BY_SUBMESH: dict[int, ttnn.MeshDevice] = {}


def _default_fabric_config_for_mesh(mesh_shape: tuple[int, int]) -> ttnn.FabricConfig:
    env_cfg = os.environ.get("MOL1_FABRIC_CONFIG", "").strip().upper()
    if env_cfg and hasattr(ttnn.FabricConfig, env_cfg):
        return getattr(ttnn.FabricConfig, env_cfg)
    if mesh_shape[0] > 1 and mesh_shape[1] > 1:
        return ttnn.FabricConfig.FABRIC_2D
    return ttnn.FabricConfig.FABRIC_1D_RING


def _parse_mesh_shape_env() -> Optional[tuple[int, int]]:
    raw = os.environ.get("MOL1_MESH_SHAPE", "").strip().lower()
    if not raw:
        return None
    parts = raw.replace(",", "x").split("x")
    if len(parts) == 2:
        return (int(parts[0]), int(parts[1]))
    return None


def open_mol1_mesh_device(
    mesh_shape: Optional[tuple[int, int]] = None,
    *,
    enable_fabric: Optional[bool] = None,
    fabric_config: Optional[ttnn.FabricConfig] = None,
    trace_region_size: Optional[int] = None,
) -> ttnn.MeshDevice:
    """Open a Mol-1 MeshDevice (``1x4`` / ``2x2`` on 4+ devices, ``1x1`` fallback) with fabric configured.

    On 4-chip Blackhole QuietBox, defaults to ``(1, 4)`` with ``FABRIC_1D_RING`` (single-call
    4-chip bidirectional ring, ~38 GB/s/link vs ~21 GB/s 2-stage Linear on ``2x2``).
    On 8-chip Blackhole LoudBox, automatically opens the full ``(2, 4)`` parent mesh first and
    carves the requested 4-chip submesh via ``create_submesh`` (required by TT-Fabric).
    """
    num_dev = int(ttnn.get_num_devices())
    if trace_region_size is None:
        trace_region_size = int(os.environ.get("MOL1_TRACE_REGION_SIZE", str(128 * 1024 * 1024)))
    open_kwargs = {"trace_region_size": int(trace_region_size)} if int(trace_region_size) > 0 else {}
    if mesh_shape is None:
        env_shape = _parse_mesh_shape_env()
        if env_shape is not None and env_shape[0] * env_shape[1] <= num_dev:
            mesh_shape = env_shape
        elif num_dev >= 4:
            mesh_shape = (1, 4)
        else:
            mesh_shape = (1, 1)

    n_req = mesh_shape[0] * mesh_shape[1]
    use_fabric = (
        (n_req > 1 and _env_flag_enabled("MOL1_TRUNK_PARALLEL", default=True))
        if enable_fabric is None
        else bool(enable_fabric and n_req > 1)
    )
    if use_fabric:
        fcfg = fabric_config if fabric_config is not None else _default_fabric_config_for_mesh(mesh_shape)
        # On 8-chip LoudBox opening a 2x4 parent mesh with a 2x2 or 1x4 submesh:
        # FABRIC_2D works on both axes of 2x4, while FABRIC_1D_RING works on 1x4 along axis 1!
        if num_dev > n_req:
            if num_dev == 8:
                parent_shape = (2, 4)
                if fcfg == ttnn.FabricConfig.FABRIC_1D_RING and mesh_shape == (2, 2):
                    fcfg = ttnn.FabricConfig.FABRIC_2D
            elif num_dev == 32:
                parent_shape = (4, 8)
                if fcfg == ttnn.FabricConfig.FABRIC_1D_RING and mesh_shape == (2, 2):
                    fcfg = ttnn.FabricConfig.FABRIC_2D
            else:
                parent_shape = (1, num_dev)
            ttnn.set_fabric_config(fcfg)
            parent = ttnn.open_mesh_device(ttnn.MeshShape(*parent_shape), **open_kwargs)
            submesh = parent.create_submesh(ttnn.MeshShape(*mesh_shape))
            _PARENT_MESH_BY_SUBMESH[id(submesh)] = parent
            return submesh
        ttnn.set_fabric_config(fcfg)
    return ttnn.open_mesh_device(ttnn.MeshShape(*mesh_shape), **open_kwargs)


def close_mol1_mesh_device(mesh_device: ttnn.MeshDevice) -> None:
    """Close ``mesh_device`` (and any parent mesh for submeshes) and reset fabric to ``DISABLED``."""
    fabric_was_active = False
    try:
        fabric_was_active = ttnn.get_fabric_config(mesh_device) != ttnn.FabricConfig.DISABLED
    except Exception:
        pass
    parent = _PARENT_MESH_BY_SUBMESH.pop(id(mesh_device), None)
    try:
        ttnn.close_mesh_device(mesh_device)
    finally:
        if parent is not None:
            try:
                ttnn.close_mesh_device(parent)
            except Exception:
                pass
        if fabric_was_active:
            try:
                ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
            except Exception:
                pass


class Mol1CCLHelper:
    """Persistent-buffer CCL helper for 4-chip row-sharded Mol-1 trunk execution.

    Supports both 2D meshes (``MeshShape(2, 2)`` with ``FABRIC_2D``) and 1D meshes
    (``MeshShape(1, 4)`` / ``MeshShape(4, 1)`` with ``FABRIC_1D_RING`` or ``FABRIC_2D``).

    Row-sharding invariant:
      - ``N_pad = round_up_tile(n_valid, 32 * num_devices)`` (128 on 4-chip).
      - ``shard_rows = N_pad // num_devices`` (always a multiple of 32 tiles).
      - A row-sharded 3D pair tensor has local shape ``[shard_rows, N_pad, C]`` on each chip
        in linear row-major mesh order (matching ``ttnn.ShardTensorToMesh(mesh, dim=0)`` and
        ``ttnn.ConcatMeshToTensor(mesh, dim=0)``).

    Ownership note:
      - ``all_gather_dim0``, ``all_gather_dim_last``, ``reduce_scatter_dim0``, and
        ``reduce_scatter_dim1_3d`` return tensors backed by ``CCLManager``'s persistent
        ping-pong buffers when ``use_persistent_buffer=True`` (BF16). Callers must consume
        them immediately and must NOT call ``ttnn.deallocate()`` on their return values.
      - ``transpose_row_to_col``, ``transpose_col_to_row``, ``scatter_from_replicated``,
        and ``gather_to_replicated`` return freshly allocated tensors owned by the caller.
    """

    def __init__(
        self,
        mesh_device: ttnn.MeshDevice,
        *,
        num_links: Optional[int] = None,
        use_persistent_a2a: bool = True,
        fp32_ag_native: Optional[bool] = None,
    ) -> None:
        self.mesh_device = mesh_device
        self.mesh_shape: tuple[int, int] = (int(mesh_device.shape[0]), int(mesh_device.shape[1]))
        self.num_devices: int = int(mesh_device.get_num_devices())
        if self.num_devices <= 1:
            raise ValueError(f"Mol1CCLHelper requires num_devices > 1, got {self.num_devices}")
        if num_links is None:
            env_links = os.environ.get("MOL1_CCL_NUM_LINKS", "").strip()
            if env_links:
                num_links = int(env_links)
            else:
                is_1d_ring = False
                if self.mesh_shape[0] == 1 or self.mesh_shape[1] == 1:
                    try:
                        is_1d_ring = ttnn.get_fabric_config(mesh_device) == ttnn.FabricConfig.FABRIC_1D_RING
                    except Exception:
                        is_1d_ring = False
                num_links = 2 if is_1d_ring else 1
        self.num_links: int = int(num_links)
        self.use_persistent_a2a: bool = bool(use_persistent_a2a)
        self.fp32_ag_native: Optional[bool] = fp32_ag_native

        self.ccl_manager = CCLManager(mesh_device, num_links=self.num_links)
        self._a2a_ping_pong_cache: dict[tuple, list[ttnn.Tensor]] = {}
        self._a2a_ping_pong_idx: dict[tuple, int] = {}
        self._valid_pair_mask_cache: dict[tuple[int, int, ttnn.DataType], ttnn.Tensor] = {}
        self._key_pad_bias_cache: dict[tuple[int, int, ttnn.DataType, float], ttnn.Tensor] = {}

    def pad_len(self, n_valid: int) -> int:
        """Round ``n_valid`` up to a multiple of ``32 * num_devices`` (128 on 4-chip)."""
        return round_up_tile(int(n_valid), align=TILE_SIZE * self.num_devices)

    def shard_rows(self, n_pad: int) -> int:
        assert n_pad % self.num_devices == 0, f"n_pad={n_pad} not divisible by num_devices={self.num_devices}"
        return n_pad // self.num_devices

    def _ag_axes(self, *, col_major: bool = False) -> tuple[int, ...]:
        """Mesh axis order for AllGather so concatenated output is in exact ascending shard order."""
        r, c = self.mesh_shape
        if r == 1:
            return (1,)
        if c == 1:
            return (0,)
        # 2D mesh: row-major linear shard id = r_idx * c + c_idx -> gather inner axis 1 first, then axis 0.
        # col-major shard id = c_idx * r + r_idx -> gather axis 0 first, then axis 1.
        return (0, 1) if col_major else (1, 0)

    def _rs_axes(self) -> tuple[int, ...]:
        """Mesh axis order for ReduceScatter so output shards match row-major linear order."""
        r, c = self.mesh_shape
        if r == 1:
            return (1,)
        if c == 1:
            return (0,)
        # Reverse of row-major AG: split outer axis 0 first, then inner axis 1.
        return (0, 1)

    def _get_a2a_ping_pong_buffer(
        self,
        out_shape: tuple[int, ...],
        in_dim: int,
        out_dim: int,
        mesh_axis: int,
        dtype: ttnn.DataType,
    ) -> ttnn.Tensor:
        key = ("a2a", out_shape, in_dim, out_dim, mesh_axis, dtype)
        if key not in self._a2a_ping_pong_cache:
            ttnn.synchronize_device(self.mesh_device)
            bufs = [
                ttnn.allocate_tensor_on_device(
                    ttnn.Shape(list(out_shape)),
                    dtype,
                    ttnn.TILE_LAYOUT,
                    self.mesh_device,
                    ttnn.DRAM_MEMORY_CONFIG,
                )
                for _ in range(2)
            ]
            self._a2a_ping_pong_cache[key] = bufs
            self._a2a_ping_pong_idx[key] = 0
            ttnn.synchronize_device(self.mesh_device)
        idx = self._a2a_ping_pong_idx[key]
        self._a2a_ping_pong_idx[key] = 1 - idx
        return self._a2a_ping_pong_cache[key][idx]

    def _all_gather_4d_axes(
        self,
        x4: ttnn.Tensor,
        *,
        dim: int,
        axes: tuple[int, ...],
        use_hyperparams: bool = True,
    ) -> ttnn.Tensor:
        cur = x4
        for axis in axes:
            cur = self.ccl_manager.all_gather_persistent_buffer(
                cur,
                dim=dim,
                mesh_axis=axis,
                use_hyperparams=use_hyperparams,
            )
        return cur

    def _all_gather_fp32_split(
        self,
        x4: ttnn.Tensor,
        *,
        dim: int,
        axes: tuple[int, ...],
    ) -> ttnn.Tensor:
        """Lossless FP32 AllGather via BF16 (hi, lo) split when native FP32 AG is unavailable."""
        hi, lo = _split_fp32_to_bf16_pair(x4)
        hi_full = self._all_gather_4d_axes(hi, dim=dim, axes=axes, use_hyperparams=True)
        hi_f32 = ttnn.typecast(hi_full, ttnn.float32)
        ttnn.deallocate(hi)

        lo_full = self._all_gather_4d_axes(lo, dim=dim, axes=axes, use_hyperparams=True)
        lo_f32 = ttnn.typecast(lo_full, ttnn.float32)
        ttnn.deallocate(lo)

        out = ttnn.add(hi_f32, lo_f32)
        ttnn.deallocate(hi_f32)
        ttnn.deallocate(lo_f32)
        return out

    def all_gather_dim0(
        self,
        x: ttnn.Tensor,
        *,
        col_major: bool = False,
    ) -> tuple[ttnn.Tensor, bool]:
        """All-gather a dim-0 sharded 3D ``[shard, D1, D2]`` or 4D ``[1, shard, D1, D2]`` tensor.

        Returns ``(gathered_tensor, caller_owns)``. When ``caller_owns`` is ``False``, the tensor
        is backed by ``CCLManager``'s persistent ping-pong buffer and must NOT be deallocated.
        """
        rank = len(x.shape)
        if rank == 3:
            x4 = ttnn.reshape(x, (1, int(x.shape[0]), int(x.shape[1]), int(x.shape[2])))
            gather_dim = 1
        elif rank == 4:
            x4 = x
            gather_dim = 1 if int(x.shape[0]) == 1 else 0
        else:
            raise ValueError(f"all_gather_dim0 expects 3D or 4D tensor, got shape {tuple(x.shape)}")

        axes = self._ag_axes(col_major=col_major)
        caller_owns = False
        if x4.dtype == ttnn.float32:
            if self.fp32_ag_native is False:
                y4 = self._all_gather_fp32_split(x4, dim=gather_dim, axes=axes)
                caller_owns = True
            else:
                try:
                    y4 = self._all_gather_4d_axes(x4, dim=gather_dim, axes=axes, use_hyperparams=True)
                    self.fp32_ag_native = True
                except Exception as exc:
                    logger.warning(f"[Mol1CCLHelper] Native FP32 all_gather failed ({exc}); using BF16 hi+lo split")
                    self.fp32_ag_native = False
                    y4 = self._all_gather_fp32_split(x4, dim=gather_dim, axes=axes)
                    caller_owns = True
        else:
            y4 = self._all_gather_4d_axes(x4, dim=gather_dim, axes=axes, use_hyperparams=True)

        if rank == 3:
            return ttnn.reshape(y4, (int(y4.shape[1]), int(y4.shape[2]), int(y4.shape[3]))), caller_owns
        return y4, caller_owns

    def all_gather_dim1_3d(self, x_3d: ttnn.Tensor) -> tuple[ttnn.Tensor, bool]:
        """All-gather a 3D ``[C, shard_rows, N_pad]`` tensor along dim 1 -> ``[C, N_pad, N_pad]``.

        Used by ``TriMulOut`` with fast ``permute((2, 0, 1))`` + ``transpose_b=True`` so neither
        ``a`` nor ``b`` ever triggers the slow generic ``permute((2, 1, 0))`` kernel.
        """
        assert len(x_3d.shape) == 3, f"Expected 3D tensor, got {tuple(x_3d.shape)}"
        x4 = ttnn.reshape(x_3d, (1, int(x_3d.shape[0]), int(x_3d.shape[1]), int(x_3d.shape[2])))
        axes = self._ag_axes(col_major=False)
        caller_owns = False
        if x4.dtype == ttnn.float32 and self.fp32_ag_native is False:
            y4 = self._all_gather_fp32_split(x4, dim=2, axes=axes)
            caller_owns = True
        else:
            y4 = self._all_gather_4d_axes(x4, dim=2, axes=axes, use_hyperparams=True)
        return ttnn.reshape(y4, (int(y4.shape[1]), int(y4.shape[2]), int(y4.shape[3]))), caller_owns

    def all_gather_dim_last(self, x_3d: ttnn.Tensor) -> tuple[ttnn.Tensor, bool]:
        """All-gather a 3D ``[C, N_pad, shard_cols]`` tensor along its last dim -> ``[C, N_pad, N_pad]``.

        Used by ``TriMulOut`` to gather ``b_local_perm [C, N_pad, N_pad/4]`` directly into the
        ``[C, N_pad, N_pad]`` matmul operand without a full-size permute.
        """
        assert len(x_3d.shape) == 3, f"Expected 3D tensor, got {tuple(x_3d.shape)}"
        x4 = ttnn.reshape(x_3d, (1, int(x_3d.shape[0]), int(x_3d.shape[1]), int(x_3d.shape[2])))
        axes = self._ag_axes(col_major=False)
        caller_owns = False
        if x4.dtype == ttnn.float32 and self.fp32_ag_native is False:
            y4 = self._all_gather_fp32_split(x4, dim=3, axes=axes)
            caller_owns = True
        else:
            y4 = self._all_gather_4d_axes(x4, dim=3, axes=axes, use_hyperparams=True)
        return ttnn.reshape(y4, (int(y4.shape[1]), int(y4.shape[2]), int(y4.shape[3]))), caller_owns

    def reduce_scatter_dim0(
        self,
        x: ttnn.Tensor,
        *,
        use_persistent: bool = True,
    ) -> tuple[ttnn.Tensor, bool]:
        """Reduce-scatter a 3D ``[N_pad, D1, D2]`` or 4D ``[1, N_pad, D1, D2]`` tensor along dim 0.

        Returns ``(sharded_tensor, caller_owns)``. Pass ``use_persistent=False`` for large
        infrequent collectives (e.g. OuterProductMean) to avoid holding multi-GB persistent buffers.
        """
        rank = len(x.shape)
        if rank == 3:
            x4 = ttnn.reshape(x, (1, int(x.shape[0]), int(x.shape[1]), int(x.shape[2])))
            rs_dim = 1
        elif rank == 4:
            x4 = x
            rs_dim = 1 if int(x.shape[0]) == 1 else 0
        else:
            raise ValueError(f"reduce_scatter_dim0 expects 3D or 4D tensor, got shape {tuple(x.shape)}")

        use_persistent_buf = bool(use_persistent) and (x4.dtype == ttnn.bfloat16)
        cur = x4
        for axis in self._rs_axes():
            cur = self.ccl_manager.reduce_scatter(
                cur,
                dim=rs_dim,
                mesh_axis=axis,
                use_persistent_buffer=use_persistent_buf,
            )
        caller_owns = not use_persistent_buf
        if rank == 3:
            return ttnn.reshape(cur, (int(cur.shape[1]), int(cur.shape[2]), int(cur.shape[3]))), caller_owns
        return cur, caller_owns

    def reduce_scatter_dim1_3d(self, x_3d: ttnn.Tensor) -> tuple[ttnn.Tensor, bool]:
        """Reduce-scatter a 3D ``[C, N_pad, N_pad]`` tensor along dim 1 -> ``[C, shard_rows, N_pad]``.

        Used by ``TriMulIn`` directly on the batched matmul partial output ``p_partial``
        before permuting back to ``[shard_rows, N_pad, C]`` (4x smaller permute!).
        """
        assert len(x_3d.shape) == 3, f"Expected 3D tensor, got {tuple(x_3d.shape)}"
        x4 = ttnn.reshape(x_3d, (1, int(x_3d.shape[0]), int(x_3d.shape[1]), int(x_3d.shape[2])))
        # On large N (e.g. 7wux N=1218), pinning double-sized Linear RS ping-pong buffers for both
        # C=448 and C=320 consumes >11 GB DRAM and OOMs full 48-block trunk; use transient buffers above 300M elems.
        n_elems = int(x_3d.shape[0]) * int(x_3d.shape[1]) * int(x_3d.shape[2])
        use_persistent = (x4.dtype == ttnn.bfloat16) and (n_elems <= 300_000_000)
        cur = x4
        for axis in self._rs_axes():
            cur = self.ccl_manager.reduce_scatter(
                cur,
                dim=2,
                mesh_axis=axis,
                use_persistent_buffer=use_persistent,
            )
        caller_owns = not use_persistent
        return ttnn.reshape(cur, (int(cur.shape[1]), int(cur.shape[2]), int(cur.shape[3]))), caller_owns

    def _a2a_step(self, x4: ttnn.Tensor, *, in_dim: int, out_dim: int, axis: int) -> tuple[ttnn.Tensor, bool]:
        """Run one ``all_to_all_async_generic`` step along ``axis`` (gathers ``in_dim``, splits ``out_dim``)."""
        extent = self.mesh_shape[axis]
        out_shape = list(int(d) for d in x4.shape)
        out_shape[in_dim] *= extent
        out_shape[out_dim] //= extent

        pbuf = (
            self._get_a2a_ping_pong_buffer(tuple(out_shape), in_dim, out_dim, axis, x4.dtype)
            if self.use_persistent_a2a
            else None
        )
        out = ttnn.experimental.all_to_all_async_generic(
            x4,
            in_dim=in_dim,
            out_dim=out_dim,
            persistent_output_buffer=pbuf,
            num_links=self.num_links,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=self.ccl_manager.get_topology(axis),
            cluster_axis=axis,
        )
        return out, (pbuf is None)

    def transpose_row_to_col(self, x_3d: ttnn.Tensor) -> tuple[ttnn.Tensor, bool]:
        """Distributed transpose ``[shard_rows, N_pad, C]`` -> ``[shard_cols, N_pad, C]``.

        Input ``x_3d`` is row-sharded in row-major mesh order. Returns ``(x_t, is_col_major)``
        where ``x_t`` is a newly allocated tensor (owned by caller) with ``x_t[j_local, i, c] = full[i, j, c]``.
        On a ``2x2`` mesh, ``x_t``'s col shards are in col-major mesh order (``is_col_major=True``);
        pass ``col_major=is_col_major`` to ``all_gather_dim0`` and ``transpose_col_to_row``.
        """
        assert len(x_3d.shape) == 3, f"Expected 3D tensor, got {tuple(x_3d.shape)}"
        x4 = ttnn.reshape(x_3d, (1, int(x_3d.shape[0]), int(x_3d.shape[1]), int(x_3d.shape[2])))
        r, c = self.mesh_shape
        if r == 1:
            y4, owns_y4 = self._a2a_step(x4, in_dim=1, out_dim=2, axis=1)
            is_col_major = False
        elif c == 1:
            y4, owns_y4 = self._a2a_step(x4, in_dim=1, out_dim=2, axis=0)
            is_col_major = False
        else:
            # 2x2: axis 1 first (combines row pairs into N/2, splits cols to N/2), then axis 0
            # (combines rows to N, splits cols to N/4 in col-major mesh order).
            y_mid, owns_mid = self._a2a_step(x4, in_dim=1, out_dim=2, axis=1)
            y4, owns_y4 = self._a2a_step(y_mid, in_dim=1, out_dim=2, axis=0)
            if owns_mid:
                ttnn.deallocate(y_mid)
            is_col_major = True

        # y4 has shape [1, N_pad, shard_cols, C] -> permute to [shard_cols, N_pad, C]
        y3 = ttnn.reshape(y4, (int(y4.shape[1]), int(y4.shape[2]), int(y4.shape[3])))
        out = ttnn.permute(y3, (1, 0, 2), pad_value=0.0)
        if owns_y4:
            ttnn.deallocate(y4)
        return out, is_col_major

    def transpose_col_to_row(self, x_3d: ttnn.Tensor, *, is_col_major: bool = False) -> ttnn.Tensor:
        """Exact inverse of ``transpose_row_to_col``: ``[shard_cols, N_pad, C]`` -> ``[shard_rows, N_pad, C]``.

        Always returns a newly allocated tensor (owned by caller) in row-major mesh shard order.
        """
        assert len(x_3d.shape) == 3, f"Expected 3D tensor, got {tuple(x_3d.shape)}"
        x4 = ttnn.reshape(x_3d, (1, int(x_3d.shape[0]), int(x_3d.shape[1]), int(x_3d.shape[2])))
        r, c = self.mesh_shape
        if r == 1:
            y4, owns_y4 = self._a2a_step(x4, in_dim=1, out_dim=2, axis=1)
        elif c == 1:
            y4, owns_y4 = self._a2a_step(x4, in_dim=1, out_dim=2, axis=0)
        else:
            axes = (0, 1) if is_col_major else (1, 0)
            y_mid, owns_mid = self._a2a_step(x4, in_dim=1, out_dim=2, axis=axes[0])
            y4, owns_y4 = self._a2a_step(y_mid, in_dim=1, out_dim=2, axis=axes[1])
            if owns_mid:
                ttnn.deallocate(y_mid)

        # y4 has shape [1, N_pad_cols, shard_rows, C] -> permute to [shard_rows, N_pad_cols, C]
        y3 = ttnn.reshape(y4, (int(y4.shape[1]), int(y4.shape[2]), int(y4.shape[3])))
        out = ttnn.permute(y3, (1, 0, 2), pad_value=0.0)
        if owns_y4:
            ttnn.deallocate(y4)
        return out

    def row_to_channel_shard(self, x_3d: ttnn.Tensor) -> tuple[ttnn.Tensor, bool]:
        """All-to-all redistribute ``[C, shard_rows, N_pad]`` -> ``[C/P, N_pad, N_pad]``.

        Gathers the row-sharded dim 1 (4D dim 2) and shards channel dim 0 (4D dim 1, which has no
        32-tile alignment constraint, supporting C=64, 128, 320, 448 cleanly). Keeps peak DRAM 4x
        lower than AllGather/ReduceScatter TriMul.
        """
        assert len(x_3d.shape) == 3, f"Expected 3D tensor [C, shard_rows, N_pad], got {tuple(x_3d.shape)}"
        x4 = ttnn.reshape(x_3d, (1, int(x_3d.shape[0]), int(x_3d.shape[1]), int(x_3d.shape[2])))
        r, c = self.mesh_shape
        if r == 1:
            y4, owns_y4 = self._a2a_step(x4, in_dim=2, out_dim=1, axis=1)
        elif c == 1:
            y4, owns_y4 = self._a2a_step(x4, in_dim=2, out_dim=1, axis=0)
        else:
            y_mid, owns_mid = self._a2a_step(x4, in_dim=2, out_dim=1, axis=1)
            y4, owns_y4 = self._a2a_step(y_mid, in_dim=2, out_dim=1, axis=0)
            if owns_mid:
                ttnn.deallocate(y_mid)
        return ttnn.reshape(y4, (int(y4.shape[1]), int(y4.shape[2]), int(y4.shape[3]))), owns_y4

    def channel_to_row_shard(self, x_3d: ttnn.Tensor) -> tuple[ttnn.Tensor, bool]:
        """Exact inverse of ``row_to_channel_shard``: ``[C/P, N_pad, N_pad]`` -> ``[C, shard_rows, N_pad]``."""
        assert len(x_3d.shape) == 3, f"Expected 3D tensor [C/P, N_pad, N_pad], got {tuple(x_3d.shape)}"
        x4 = ttnn.reshape(x_3d, (1, int(x_3d.shape[0]), int(x_3d.shape[1]), int(x_3d.shape[2])))
        r, c = self.mesh_shape
        if r == 1:
            y4, owns_y4 = self._a2a_step(x4, in_dim=1, out_dim=2, axis=1)
        elif c == 1:
            y4, owns_y4 = self._a2a_step(x4, in_dim=1, out_dim=2, axis=0)
        else:
            y_mid, owns_mid = self._a2a_step(x4, in_dim=1, out_dim=2, axis=0)
            y4, owns_y4 = self._a2a_step(y_mid, in_dim=1, out_dim=2, axis=1)
            if owns_mid:
                ttnn.deallocate(y_mid)
        return ttnn.reshape(y4, (int(y4.shape[1]), int(y4.shape[2]), int(y4.shape[3]))), owns_y4

    def scatter_from_replicated(self, x_full: ttnn.Tensor, n_pad: int) -> ttnn.Tensor:
        """Pad a replicated 3D ``[N, N, C]`` tensor to ``[n_pad, n_pad, C]`` and shard on dim 0.

        Intended for one-time setup outside hot loops; bit-exact for both BF16 and FP32.
        """
        assert len(x_full.shape) == 3, f"Expected 3D tensor, got {tuple(x_full.shape)}"
        n_rows, n_cols, c_dim = int(x_full.shape[0]), int(x_full.shape[1]), int(x_full.shape[2])
        assert n_pad >= n_rows and n_pad >= n_cols and n_pad % self.num_devices == 0
        dtype = x_full.dtype
        torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
        cpu = ttnn.to_torch(ttnn.get_device_tensors(x_full)[0]).to(dtype=torch_dtype)
        if n_pad > n_rows or n_pad > n_cols:
            padded = torch.zeros((n_pad, n_pad, c_dim), dtype=torch_dtype)
            padded[:n_rows, :n_cols, :] = cpu
        else:
            padded = cpu.contiguous()
        return ttnn.from_torch(
            padded,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh_device,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh_device, dim=0),
        )

    def gather_to_replicated(self, x_shard: ttnn.Tensor, n_valid: int) -> ttnn.Tensor:
        """Gather a row-sharded ``[N_pad/P, N_pad, C]`` tensor back to replicated ``[n_valid, n_valid, C]``.

        Always returns an independent tensor owned by the caller (safe to deallocate).
        """
        assert len(x_shard.shape) == 3, f"Expected 3D tensor, got {tuple(x_shard.shape)}"
        n_pad = int(x_shard.shape[1])
        c_dim = int(x_shard.shape[2])
        full, owns_full = self.all_gather_dim0(x_shard, col_major=False)
        if n_valid < n_pad:
            out = ttnn.slice(full, [0, 0, 0], [n_valid, n_valid, c_dim], pad_value=0.0)
            if owns_full:
                ttnn.deallocate(full)
            return out
        if owns_full:
            return full
        return ttnn.clone(full)

    def get_sharded_valid_pair_mask(
        self,
        n_valid: int,
        n_pad: int,
        dtype: ttnn.DataType,
    ) -> ttnn.Tensor:
        """Return a cached row-sharded ``[shard_rows, n_pad, 1]`` pair validity mask (1 valid, 0 pad)."""
        key = (int(n_valid), int(n_pad), dtype)
        mask = self._valid_pair_mask_cache.get(key)
        if mask is None:
            torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
            m_cpu = torch.zeros((n_pad, n_pad, 1), dtype=torch_dtype)
            m_cpu[:n_valid, :n_valid, 0] = 1.0
            mask = ttnn.from_torch(
                m_cpu,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=self.mesh_device,
                mesh_mapper=ttnn.ShardTensorToMesh(self.mesh_device, dim=0),
            )
            self._valid_pair_mask_cache[key] = mask
        return mask

    def get_key_pad_bias(
        self,
        n_valid: int,
        n_pad: int,
        dtype: ttnn.DataType,
        neg_inf: float = float("-inf"),
    ) -> ttnn.Tensor:
        """Return a cached replicated ``[1, 1, 1, n_pad]`` key-axis ``-inf`` padding mask."""
        key = (int(n_valid), int(n_pad), dtype, float(neg_inf))
        mask = self._key_pad_bias_cache.get(key)
        if mask is None:
            mask = make_key_padding_bias_mask(
                n_valid,
                n_pad,
                self.mesh_device,
                dtype,
                neg_inf=neg_inf,
                shape=(1, 1, 1, n_pad),
            )
            self._key_pad_bias_cache[key] = mask
        return mask

    def clear_caches(self) -> None:
        """Deallocate all persistent ping-pong CCL buffers and cached masks."""
        def _dealloc(entry) -> None:
            if entry is None:
                return
            if isinstance(entry, (list, tuple)):
                for item in entry:
                    _dealloc(item)
            elif isinstance(entry, ttnn.Tensor):
                try:
                    if entry.is_allocated():
                        ttnn.deallocate(entry)
                except Exception:
                    pass

        for v in list(self.ccl_manager._ping_pong_buffer_cache.values()):
            _dealloc(v)
        self.ccl_manager._ping_pong_buffer_cache.clear()
        self.ccl_manager._ping_pong_buffer_indices.clear()

        for v in list(self._a2a_ping_pong_cache.values()):
            _dealloc(v)
        self._a2a_ping_pong_cache.clear()
        self._a2a_ping_pong_idx.clear()

        for cache in (self._valid_pair_mask_cache, self._key_pad_bias_cache):
            for v in list(cache.values()):
                _dealloc(v)
            cache.clear()


__all__ = [
    "Mol1CCLHelper",
    "close_mol1_mesh_device",
    "is_trunk_parallel_enabled",
    "open_mol1_mesh_device",
]
