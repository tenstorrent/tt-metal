# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3's MoE as a persistent TP12 server on Wormhole: one ``fused_experts`` launch serving every MoE layer.

The port of DeepSeek V4.1's ``PersistentMoE`` (metal_2 ``deepseek_v41_flash/tt/decode/persistent_moe.py``) to GLM on a
Wormhole Galaxy. The layout is the same: the MoE is the 3x4 submesh at mesh row 5 of the 8x4 Galaxy, each layer's
weights TP12 on it (DRAM ND-sharded, one ``[D/4, 64]`` gate/up K piece and one ``[I/12, 64]`` down slice a shard, round
robin over the 12 banks), and a requester is a 1x4 submesh above it. The op is launched once, on the first layer's
tensors, and loops on the device: it takes ``[64-byte header | rows]`` pages from its requesters over D2D sockets, the
header naming a row of the layer table, routes the rows (its router is sharded by expert over the 12 chips: chip m
scores experts ``[32m, 32m + 32)``), runs the union of their top-8 and the shared expert, and every MoE chip sends its
partial straight to the requester, which sums the twelve (``persistent_moe_request``).

What differs from DeepSeek, all for GLM's shapes on Wormhole's 8x9 worker grid:

* The op runs 4 expert groups (2 columns x 8 rows each) on the 8-wide grid, not 6; a group folds each of its 6 output
  slices per down core (D = 6144 is 96 shards over 16 down cores).
* The router row (y = 8) holds 4 K-split partial cores, the reducer and the route merge on x 0-5; the control/socket
  core is (7, 8) and the one fabric link's sender (6, 8). One link, not two.
* The router is GLM's: sigmoid scores plus the correction bias, ranked in fp32 (HiFi4 partials in an fp32 DEST,
  summed exactly, fp32 top-k), since GLM's 8th and 9th rankings sit ~2e-4 apart beside a ~35 bias. The bias goes in
  bf16 less its mean, as the TP8 single-op MoE does.
* 256 experts are padded to 384 (32 per chip): the 128 padding columns of the gate are zero and their bias -1e9, so
  they are never picked; their weights alias expert 0.
* I = 2048 is not whole tiles over 12 chips, so each expert's intermediate (the shared expert's too) is zero-padded to
  2304 (6 tiles a chip). The padding columns' SwiGLU is silu(0) * 0 = 0 and their down rows are zero.
* The shared expert is laid out as DeepSeek's ``FusedSharedExpert`` (the op reads it with its own readers): bf8,
  gate/up in whole-K ``[D, 64]`` shards, down one tile row a shard; its 6 I-tiles go 2, 2, 1, 1 over the 4 groups.
* Requests are blocks of 1, 2 or 4 token rows (``rows``); a block travels as its ``(rows x 32)`` tiles
  (:func:`tile_rows`). The fp32 router has no native one-row mode, so a launch serves one block size
  (``DEEPSEEK_V41_MOE_NATIVE_ONE_ROW=0`` is set here, before the op reads it).

Once launched, the MoE mesh's cores belong to the op until :meth:`GLM53PersistentMoE.stop`.
"""

import os
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import torch
import ttnn

# The fp32 sigmoid router has no native one-row path (fused_experts' program factory refuses it); the C++ side reads
# this once per process, so set it before the first request op.
os.environ.setdefault("DEEPSEEK_V41_MOE_NATIVE_ONE_ROW", "0")

TP_SIZE = 12
GALAXY_MESH = (8, 4)
MOE_MESH_SHAPE = (3, 4)
MOE_MESH_OFFSET = (5, 0)
REQUESTER_ROW = 4
STOP_LAYER = 0xFFFFFFFF
HEADER_BYTES = 64
TILE = 32
# The op's slot count: 32 experts a chip.
PADDED_EXPERTS = 32 * TP_SIZE
# gate/up K pieces per column shard: the routed K-split takes 4 (fused_experts_program_factory.cpp).
GATE_UP_K_SHARDS = 4
DRAM_BANKS = 12
# The expert grid's rows (Wormhole: 8 rows of 2-column groups); its output cores are group 0's 16 (x 0-1).
GRID_Y = 8
DOWN_CORES_PER_EXPERT = 2 * GRID_Y
ALL_REDUCE_AXES = (1, 0)
PAD_BIAS = -1.0e9


def padded_intermediate(inter: int, tp: int = TP_SIZE) -> int:
    """The smallest multiple of ``tp`` tiles at least ``inter``: 2048 -> 2304 at TP12."""
    step = tp * TILE
    return -(-inter // step) * step


def replica_grid(mesh) -> ttnn.CoreRangeSet:
    """The worker grid and router row the op multicasts each row over: the whole 8x9 Wormhole grid."""
    grid = mesh.compute_with_storage_grid_size()
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, GRID_Y))])


def default_socket_core(mesh) -> ttnn.CoreCoord:
    """The bottom-right worker core: past the router row's 6 cores, and not the link sender (the next free one)."""
    grid = mesh.compute_with_storage_grid_size()
    return ttnn.CoreCoord(grid.x - 1, grid.y - 1)


def tile_rows(block: torch.Tensor) -> torch.Tensor:
    """``block`` ``[rows, D]`` as the op's ``(rows x 32)`` tiles, flat: tile t is columns ``[32t, 32t + 32)``, face f
    its 16-column half, each face row-major."""
    rows, d = block.shape
    return block.reshape(rows, d // 32, 2, 16).permute(1, 2, 0, 3).reshape(-1)


def untile_rows(flat: torch.Tensor, rows: int) -> torch.Tensor:
    """The inverse of :func:`tile_rows`: ``[rows, D]``."""
    d = flat.numel() // rows
    return flat.reshape(d // 32, 2, rows, 16).permute(2, 0, 1, 3).reshape(rows, d)


def _nd_dram(rows: int, cols: int, shard_width: int, banks: int = DRAM_BANKS) -> ttnn.MemoryConfig:
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(b, 0), ttnn.CoreCoord(b, 0)) for b in range(banks)])
    return ttnn.MemoryConfig(
        ttnn.BufferType.DRAM,
        ttnn.NdShardSpec(
            shard_shape=[rows, shard_width],
            grid=grid,
            orientation=ttnn.ShardOrientation.ROW_MAJOR,
            shard_distribution_strategy=ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D,
        ),
    )


def _as_int32(values):
    return torch.tensor([v - (1 << 32) if v >= 1 << 31 else v for v in values], dtype=torch.int32)


def tp12_expert(gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor, tp: int = TP_SIZE):
    """One expert's TP12 host slices in the op's layout: ``gate``/``up`` ``[D, I]`` (x @ gate), ``down`` ``[I, D]``,
    I zero-padded to :func:`padded_intermediate`. Returns ``([tp * D, 2 s], [tp * s, D])``: chip c's gate/up
    ``[D, 2 s]`` (gate and up interleaved one 32-column tile at a time) and its down rows ``[s, D]``, stacked."""
    d, inter = gate.shape
    ip = padded_intermediate(inter, tp)
    if ip != inter:
        gate = torch.nn.functional.pad(gate, (0, ip - inter))
        up = torch.nn.functional.pad(up, (0, ip - inter))
        down = torch.nn.functional.pad(down, (0, 0, 0, ip - inter))
    s = ip // tp
    t = s // TILE
    # [D, tp, t, 32] each -> [D, tp, t, 2, 32] -> chip-major [tp, D, 2 s]
    g = gate.reshape(d, tp, t, TILE)
    u = up.reshape(d, tp, t, TILE)
    gu = torch.stack([g, u], dim=3).reshape(d, tp, 2 * s).permute(1, 0, 2).reshape(tp * d, 2 * s)
    return gu.contiguous(), down.contiguous()


@dataclass
class ServerLayer:
    """One MoE layer's TP12 tensors on the MoE mesh. ``gate_up`` / ``down``: :data:`PADDED_EXPERTS` per-expert
    tensors (the padding experts alias expert 0); ``router_column``: chip m's ``[D, 32]`` gate column m (DRAM);
    ``bias``: the ``[1, 1, 1, 384]`` bf16 ranking bias (replicated)."""

    gate_up: list
    down: list
    shared_gate_up: ttnn.Tensor
    shared_down: ttnn.Tensor
    router_column: ttnn.Tensor
    bias: ttnn.Tensor
    hidden: int
    intermediate: int  # per chip (padded)


def build_layer(
    moe_mesh,
    gate: torch.Tensor,
    bias: torch.Tensor,
    expert: Callable[[int], tuple],
    shared: tuple,
    num_experts: int,
    distinct: Mapping[int, int] | None = None,
    dtype=ttnn.bfloat4_b,
    shared_dtype=ttnn.bfloat8_b,
) -> ServerLayer:
    """A layer's server tensors from host weights.

    ``gate`` ``[D, E]`` (scores = sigmoid(x @ gate)), ``bias`` ``[E]`` (the correction bias), ``expert(e)`` -> expert
    e's ``(gate [D, I], up [D, I], down [I, D])``, ``shared`` the shared expert's. ``distinct`` (tests) maps an expert
    to the expert whose tensors it shares (``{e: e % 16}``): only the distinct ones are built."""
    chips = moe_mesh.get_num_devices()
    assert chips == TP_SIZE, f"the server runs TP{TP_SIZE}, got a {chips}-chip mesh"
    d = gate.shape[0]
    shard = ttnn.ShardTensorToMesh(moe_mesh, dim=0)
    rep = ttnn.ReplicateTensorToMesh(moe_mesh)

    def upload(g, u, dn, shared=False):
        # The routed experts' gate/up K-split in GATE_UP_K_SHARDS pieces, their down [s, 64] shards; the shared
        # expert's as DeepSeek's FusedSharedExpert (its own readers): gate/up whole-K [D, 64] shards, down one tile
        # row [32, 64] a shard, in bfloat8_b.
        gu, dnp = tp12_expert(g.float(), u.float(), dn.float())
        s = gu.shape[1] // 2
        gu_t = ttnn.from_torch(
            gu,
            dtype=shared_dtype if shared else dtype,
            layout=ttnn.TILE_LAYOUT,
            device=moe_mesh,
            mesh_mapper=shard,
            memory_config=_nd_dram(d if shared else d // GATE_UP_K_SHARDS, 2 * s, 2 * TILE),
        )
        dn_t = ttnn.from_torch(
            dnp,
            dtype=shared_dtype if shared else dtype,
            layout=ttnn.TILE_LAYOUT,
            device=moe_mesh,
            mesh_mapper=shard,
            memory_config=_nd_dram(TILE if shared else s, d, 2 * TILE),
        )
        return gu_t, dn_t, s

    built = {}
    gate_up, down = [], []
    for e in range(num_experts):
        src = distinct.get(e, e) if distinct is not None else e
        if src not in built:
            built[src] = upload(*expert(src))
        gate_up.append(built[src][0])
        down.append(built[src][1])
    gate_up += gate_up[:1] * (PADDED_EXPERTS - num_experts)
    down += down[:1] * (PADDED_EXPERTS - num_experts)
    sgu, sdn, s = upload(*shared, shared=True)

    gate_cols = torch.zeros(d, PADDED_EXPERTS)
    gate_cols[:, :num_experts] = gate.float()
    columns = torch.stack([gate_cols[:, 32 * m : 32 * (m + 1)] for m in range(chips)]).unsqueeze(1)  # [chips,1,D,32]
    router_column = ttnn.from_torch(
        columns,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=moe_mesh,
        mesh_mapper=shard,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    row = torch.full((PADDED_EXPERTS,), PAD_BIAS)
    row[:num_experts] = bias.float() - bias.float().mean()
    bias_t = ttnn.from_torch(
        row.reshape(1, 1, 1, PADDED_EXPERTS),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=moe_mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=rep,
    )
    return ServerLayer(gate_up, down, sgu, sdn, router_column, bias_t, d, s)


class GLM53PersistentMoE:
    """The persistent op over ``layers`` (``{layer id: ServerLayer}``) on ``moe_mesh``, serving one requester per mesh
    of ``request_meshes``, every request a block of ``rows`` token rows.

    ``single_senders`` (per requester) has the requester's first chip send each request to all twelve MoE chips (one
    multicast: the row right above the MoE), so they start together, instead of each chip down its own column.
    """

    def __init__(
        self,
        moe_mesh,
        request_meshes: Sequence,
        layers: Mapping[int, ServerLayer],
        top_k: int,
        routed_scaling_factor: float,
        swiglu_limit: float = float("inf"),
        rows: int = 1,
        socket_core: ttnn.CoreCoord | None = None,
        request_core: ttnn.CoreCoord | None = None,
        single_senders: Sequence[bool] | None = None,
        num_links: int = 1,
    ):
        if rows not in (1, 2, 4):
            raise ValueError(f"a request block takes 1, 2 or 4 rows, got {rows}")
        if not layers:
            raise ValueError("the persistent MoE needs at least one layer")
        self.moe_mesh = moe_mesh
        self.request_meshes = list(request_meshes)
        self.layers = dict(layers)
        self.layer_ids = sorted(self.layers)
        self.table_rows = {layer: row for row, layer in enumerate(self.layer_ids)}
        self.top_k = top_k
        self.scaling = routed_scaling_factor
        self.limit = swiglu_limit
        self.rows = rows
        self.num_links = num_links
        first = self.layers[self.layer_ids[0]]
        self.hidden = first.hidden
        self.row_bytes = self.hidden * 2 * rows
        self.socket_core = socket_core or default_socket_core(moe_mesh)
        self.request_core = request_core or default_socket_core(self.request_meshes[0])
        self.parts = 2  # partials parts: request_core's left neighbour and request_core
        self._single = list(single_senders) if single_senders is not None else [False] * len(self.request_meshes)

        moe_rows, moe_cols = tuple(moe_mesh.shape)
        self.request_tx, self.request_rx, self.partials, self.inputs = [], [], [], []
        for j, mesh in enumerate(self.request_meshes):
            if tuple(mesh.shape)[1] != moe_cols:
                raise ValueError(f"a requester must span the MoE's {moe_cols} columns, got {tuple(mesh.shape)}")
            single = self._single[j]
            connections = [
                ttnn.SocketConnection(
                    ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, 0 if single else c), self.request_core),
                    ttnn.MeshCoreCoord(ttnn.MeshCoordinate(r, c), self.socket_core),
                )
                for c in range(moe_cols)
                for r in range(moe_rows)
            ]
            tx, rx = ttnn.create_socket_pair(
                mesh,
                moe_mesh,
                ttnn.SocketConfig(
                    connections, ttnn.SocketMemoryConfig(ttnn.BufferType.L1, HEADER_BYTES + self.row_bytes)
                ),
            )
            self.request_tx.append(tx)
            self.request_rx.append(rx)
            self.partials.append(self._partials_buffer(mesh, moe_rows * moe_cols))
            self.inputs.append(self.request_input(j))
        self.layer_table = self._build_layer_table()
        self.scratch = self._launch()
        self.stopped = False

    def _build_layer_table(self) -> ttnn.Tensor:
        rows = []
        for row, layer in enumerate(self.layer_ids):
            lay = self.layers[layer]
            header = [
                row,
                lay.shared_gate_up.buffer_address(),
                lay.shared_down.buffer_address(),
                lay.router_column.buffer_address(),
                lay.bias.buffer_address(),
                0,  # kFeHdrTopK: the op's
                0,
                0,  # kFeHdrOnDemand
            ]
            header += [0] * (HEADER_BYTES // 4 - len(header))
            gate_up = [w.buffer_address() for w in lay.gate_up]
            down = [w.buffer_address() for w in lay.down]
            rows.append(_as_int32(header + gate_up + down))
        return ttnn.from_torch(
            torch.stack(rows),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.moe_mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.moe_mesh),
        )

    def output_memory_config(self) -> ttnn.MemoryConfig:
        """The op's (unused) output: group 0's 16 down cores, width-sharded."""
        return ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.WIDTH_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(
                ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, GRID_Y - 1))}),
                [self.rows, self.hidden // DOWN_CORES_PER_EXPERT],
                ttnn.ShardOrientation.COL_MAJOR,
            ),
        )

    def _launch(self):
        first = self.layers[self.layer_ids[0]]
        grid = replica_grid(self.moe_mesh)
        self.replica = ttnn.from_torch(
            torch.zeros(1, 1, grid.num_cores() * self.rows, self.hidden),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.moe_mesh,
            memory_config=ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(grid, [self.rows, self.hidden], ttnn.ShardOrientation.ROW_MAJOR),
            ),
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.moe_mesh),
        )
        return ttnn.experimental.deepseek.moe.fused_experts(
            self.replica,
            router_weight=first.router_column,
            router_bias=first.bias,
            router_sigmoid=True,
            gate_up_weights=first.gate_up,
            down_weights=first.down,
            # The union of the block's selections is at most rows * top_k experts.
            num_experts=self.top_k * self.rows,
            intermediate_size=first.intermediate,
            swiglu_limit=self.limit,
            top_k=self.top_k,
            routed_scaling_factor=self.scaling,
            routing_eps=1e-20,
            experts_block_size=0,
            shared_gate_up_weights=first.shared_gate_up,
            shared_down_weights=first.shared_down,
            shared_swiglu_limit=self.limit,
            memory_config=self.output_memory_config(),
            all_reduce_cluster_axes=ALL_REDUCE_AXES,
            all_reduce_num_links=self.num_links,
            all_reduce_topology=ttnn.Topology.Linear,
            persistent_layer_table=self.layer_table,
            persistent_socket_core=self.socket_core,
            persistent_input_sockets=self.request_rx,
            persistent_partials=self.partials,
        )

    def _partials_buffer(self, mesh, num_chips: int):
        part_bytes = self.hidden * 2 * self.rows // self.parts
        words = num_chips * (part_bytes + 4) // 4
        x, y = self.request_core.x, self.request_core.y
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x - 1, y), ttnn.CoreCoord(x, y))])
        return ttnn.from_torch(
            torch.zeros(self.parts, words, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.MemoryConfig(
                ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.BufferType.L1,
                ttnn.ShardSpec(cores, [1, words], ttnn.ShardOrientation.ROW_MAJOR),
            ),
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def request_input(self, requester: int):
        """A zeroed ``[1, 1, 1, rows * D]`` bf16 request row (one DRAM page, ROW_MAJOR) on every chip of the
        requester."""
        mesh = self.request_meshes[requester]
        return ttnn.from_torch(
            torch.zeros(1, 1, 1, self.hidden * self.rows),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def upload(self, requester: int, block: torch.Tensor, tensor=None):
        """``block`` ``[rows, D]`` (or ``[D]`` for one row) into the requester's request row."""
        flat = tile_rows(block.reshape(self.rows, self.hidden)) if self.rows > 1 else block.reshape(-1)
        host = ttnn.from_torch(
            flat.reshape(1, 1, 1, -1),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.request_meshes[requester]),
        )
        ttnn.copy_host_to_device_tensor(host, self.inputs[requester] if tensor is None else tensor)

    def request(self, requester: int, layer: int, tensor=None):
        """Dispatches ``requester``'s request for ``layer`` without waiting: returns the reduced block, ``[1, 1, 1,
        rows * D]`` in ``tensor``'s spec (``(rows x 32)`` tiles for several rows), on every requester chip."""
        return self._send(requester, self.table_rows[layer], tensor)

    def _send(self, requester: int, row: int, tensor=None):
        return ttnn.experimental.deepseek.moe.persistent_moe_request(
            self.inputs[requester] if tensor is None else tensor,
            layer=row,
            request_socket=self.request_tx[requester],
            partials=self.partials[requester],
        )

    def block_of(self, out) -> torch.Tensor:
        """``out`` on the host as ``[rows, D]`` (every requester chip must hold the same)."""
        copies = [ttnn.to_torch(t).reshape(-1) for t in ttnn.get_device_tensors(out)]
        bad = [c for c, copy in enumerate(copies) if not torch.equal(copy, copies[0])]
        assert not bad, f"request chips {bad} got a different response than chip 0"
        flat = copies[0]
        return untile_rows(flat, self.rows) if self.rows > 1 else flat.reshape(1, -1)

    def stop(self):
        """Ends the kernels: a stop request from every requester, then waits for every mesh. Idempotent."""
        if self.stopped:
            return
        self.stopped = True
        for j in range(len(self.request_meshes)):
            ttnn.deallocate(self._send(j, STOP_LAYER))
        for mesh in self.request_meshes + [self.moe_mesh]:
            ttnn.synchronize_device(mesh)


def create_meshes(full_device, requester_rows: Sequence[int] = (REQUESTER_ROW,)):
    """``(moe_mesh, [request meshes])`` on the 8x4 Galaxy: the 3x4 MoE at row 5, a 1x4 requester per row."""
    if tuple(full_device.shape) != GALAXY_MESH:
        raise ValueError(f"the server's layout needs the {GALAXY_MESH} mesh, got {tuple(full_device.shape)}")
    moe_mesh = full_device.create_submesh(ttnn.MeshShape(*MOE_MESH_SHAPE), ttnn.MeshCoordinate(*MOE_MESH_OFFSET))
    cols = MOE_MESH_SHAPE[1]
    request_meshes = [
        full_device.create_submesh(ttnn.MeshShape(1, cols), ttnn.MeshCoordinate(r, 0)) for r in requester_rows
    ]
    return moe_mesh, request_meshes
