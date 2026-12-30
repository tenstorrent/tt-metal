# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Ergo prefill model on one Blackhole galaxy: embedding -> 64 decoder layers -> final norm -> LM head.

The 4x8 mesh runs TP=8 on the columns, SP=4 on the rows and EP=32 for the routed experts; the residual stream
is sharded on hidden over TP. A prompt is prefilled in chunks; each chunk is split evenly over the SP rows, every
layer writes its K/V into the block-cyclic SP cache, and the chunk attends to the cached prefix through the ring
SDPA. The chunk's slot and real-token range live in persistent device scalars (``ChunkMetadata``) the forward reads
on device, so the same forward runs eagerly or as one captured trace replayed for every chunk. Capture and replay go
through ``trace_controller``, which splits the trace wherever a MoE layer loads or clears its sub-devices: that
cannot happen inside a capture.

Weights convert once into a tensor cache keyed on the checkpoint fingerprint, the mesh, the expert dtype
and ``CACHE_VERSION``; a layer whose cache is complete is built from the cache alone, without reading the
checkpoint. Bump ``CACHE_VERSION`` whenever a weight transform changes.

``movable_experts`` lets experts change slots between chunks (see ``moe.py``). Everything a move touches exists
before a trace is captured: the label table, one scratch tensor per routed-expert tensor spec (up, down, gamma),
the spare slots and the two move semaphores. A swap of two experts moves their up, down and gamma through the scratch
tensor of each spec with ``move_expert_slot``; a replica copy moves them straight into a spare slot, which no label
names until the boundary's table write. The two slots of a move share a mesh row or column (1D fabric).
The label table is written once after all of a boundary's moves, all on the one command queue, so the next chunk
sees new weights and new labels together. ``warm_expert_moves`` builds every move program before capture: a program
built later would allocate its kernel binaries where a replay writes. Each forward ends with the MoE layers' per-label
counts concatenated into ``route_ledger``, one row per MoE layer, which a captured trace keeps writing.
A model without MoE layers has no experts to move and builds none of this.

The label table holds ``LABEL_SLICES`` rows per MoE layer, [MoE layers, slices, experts] on the host: token row t of
a chip uses slice t % LABEL_SLICES, so an expert whose slices cycle over several labels has its tokens dealt over
them. ``expert_replicas`` spare slots per chip are added to every MoE layer for such replicas (``moe.py``).

``moe_chunks`` > 1 adds a grouped forward (``prefill_forward_group``) over 2, 4, ... up to ``moe_chunks`` consecutive
chunks of the absolute chunk grid (``group_chunks``): each layer's attention runs per chunk in order, as chunk k+1
attends to the K/V chunk k wrote at the same layer, and its FFN runs once over all the chunks' rows, each chip's rows
chunk after chunk, so every MoE layer streams its expert weights once per group. Everything in the FFN is per token, so
each row gets what the per-chunk forward gives it up to the accumulation order of ops that block K by row count: the
routed expert op picks split-K per expert from its rows, and the shared expert's fused down plans its K blocks from M.
Each MoE layer gets one more ``ErgoMoE`` per group size on the same weights (``ErgoMoE.with_rows``), each replayed by
its size's trace controller, and one padding config shared by every size, which the host writes per group
(``write_group_padding``): the real rows of several chunks per chip are not one chunk's metadata. Dense layers run per
chunk. The group traces are captured after the one-chunk trace, smallest size first, so a trace's outputs and route
ledger may sit where an earlier-captured trace's replay writes: read them before the next replay of a smaller size.

Groups follow a fixed schedule on the absolute chunk grid. A group of s chunks starts only on a multiple of s and with
at least s chunks before it, pairs excepted: with ``moe_chunks`` 4, chunks 0-3 run as two pairs and the rest as quads,
so expert placement moves at the pairs' boundaries while it is still cold. The tail that does not fill a group runs as
the largest group that fits its grid, else alone. A prompt resumed on a group start of the full prompt therefore runs
the full prompt's groups and its MoE sums in the same order; a resume elsewhere runs smaller groups or single chunks up
to the next start of a larger group.

With ``config.drafter`` (Ergo-dspark) the model also builds ``ErgoDrafterPrefill``: both forwards fold each drafter tap
layer's output into a per-chunk fc sum as the layer finishes and write each chunk's drafter K/V after the last layer.
"""

from functools import partial
from pathlib import Path

import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.deepseek_v3_d_p.tt.mla.rope import ChunkMetadata
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import mesh_shard_dims
from models.demos.deepseek_v3_d_p.tt.moe.tt_moe_gate_prefill import padding_config_tensor
from models.demos.deepseek_v3_d_p.utils.sub_device_trace import SubDeviceTraceController
from models.demos.gpt_oss_d_p.tt.config import MeshConfig
from models.demos.gpt_oss_d_p.tt.rope import build_transformation_mat
from models.demos.gpt_oss_d_p.utils.general_utils import get_cache_file_name
from models.demos.minimax_m3.tt.packed_rows import packed_real_rows, packed_routed_pad_rows

from .drafter import DRAFTER_CACHE_VERSION, ErgoDrafterPrefill, dspark_tensors
from .expert_placement import COPIES_PER_LINK, copy_route
from .layer import ErgoDecoderLayer
from .moe import ErgoMoE, label_slot

CACHE_VERSION = 3
COMPLETE_MARKER = ".complete"
# Fabric links (lanes) per expert move, or per direction of a copy.
MOVE_LINKS = 2
# Label rows per MoE layer, dealt by token row.
LABEL_SLICES = 8


def weight_cache_dir(cache_root, config, mesh_shape, expert_dtype) -> Path:
    rows, cols = mesh_shape
    return Path(cache_root) / f"{config.fingerprint}-mesh{rows}x{cols}-{expert_dtype.name.lower()}-v{CACHE_VERSION}"


def allocate_chunk_metadata(mesh_device) -> ChunkMetadata:
    """Persistent device scalars for one chunk's slot and real-token range, rewritten per chunk."""

    def scalar():
        return ttnn.from_torch(
            torch.zeros(1, 1, 1, 1, dtype=torch.int32),
            device=mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

    return ChunkMetadata(slot_id=scalar(), actual_start=scalar(), actual_end=scalar())


def group_chunks(chunks: list[tuple[int, int]], moe_chunks: int, chunk_size: int) -> list[list[tuple[int, int]]]:
    """The ``(start, end)`` chunks of each forward, in order: at each chunk, the largest group of s <= ``moe_chunks``
    chunks (a power of two) whose first chunk is chunk i of the absolute grid with i % s == 0 and i >= s (pairs: any
    even i), whose chunks are consecutive and all but the last full; a chunk no group fits runs alone."""
    assert moe_chunks & (moe_chunks - 1) == 0, f"group sizes halve down to one chunk, got {moe_chunks}"
    groups = []
    while chunks:
        index, offset = divmod(chunks[0][0], chunk_size)
        size = moe_chunks
        while size > 1:
            group = chunks[:size]
            on_grid = not offset and index % size == 0 and (size == 2 or index >= size)
            full = all(end == start + chunk_size == nxt for (start, end), (nxt, _) in zip(group, group[1:]))
            if on_grid and len(group) == size and full:
                break
            size //= 2
        groups.append(chunks[:size])
        chunks = chunks[size:]
    return groups


def group_padding_rows(chunks: list[PrefillChunk], sp: int, chunk_local: int) -> list[list[int]]:
    """The [sp, 2] MoE padding config of a grouped forward: each chip's leading real rows, right padding."""
    assert not packed_routed_pad_rows(chunks, sp, chunk_local), "only a group's last chunk may hold pad rows"
    return [[rows, 0] for rows in packed_real_rows(chunks, sp, chunk_local)]


class ErgoModel:
    def __init__(
        self,
        mesh_device,
        config,
        checkpoint,
        ccl_manager,
        chunk_size,
        cache_root,
        layer_ids=None,
        with_embedding=True,
        with_head=True,
        expert_dtype=ttnn.bfloat4_b,
        movable_experts=True,
        expert_replicas=1,
        moe_chunks=1,
    ):
        assert movable_experts or not expert_replicas, "expert replicas need movable experts"
        self.mesh_device = mesh_device
        self.moe_chunks = moe_chunks
        self.config = config
        self.ccl = ccl_manager
        self.mesh_config = MeshConfig(mesh_device.shape, tp=mesh_device.shape[1])
        self.seq_len_per_chip = chunk_size // self.mesh_config.sp
        # Before any forward: trace capture must not allocate.
        ccl_manager.preallocate_fused_rmsnorm_resources(
            [1, 1, self.seq_len_per_chip, self.mesh_config.shard_size(config.hidden_size)],
            ttnn.bfloat16,
            self.mesh_config.tp_axis,
        )
        self.cache_dir = weight_cache_dir(cache_root, config, tuple(mesh_device.shape), expert_dtype)
        self.transformation_mat = build_transformation_mat(mesh_device)
        self.layer_ids = list(range(config.num_hidden_layers)) if layer_ids is None else list(layer_ids)
        self.cache_hits = []
        self.trace_controller = SubDeviceTraceController(mesh_device)
        self.expert_labels = None
        self.route_ledger = None
        labels_rows = {}
        self.spare_slots = int(expert_replicas)
        self.moe_layer_ids = [i for i in self.layer_ids if not config.is_dense(i)]
        movable_experts = movable_experts and bool(self.moe_layer_ids)
        if movable_experts:
            labels_rows = {layer_id: row * LABEL_SLICES for row, layer_id in enumerate(self.moe_layer_ids)}
            homes_per_chip = config.num_experts // mesh_device.get_num_devices()
            home = torch.arange(config.num_experts)
            home += home // homes_per_chip * self.spare_slots
            self.label_table = home.repeat(len(self.moe_layer_ids), LABEL_SLICES, 1)
            self.expert_labels = ttnn.from_torch(
                self.label_table.flatten(0, 1),
                device=mesh_device,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            )

        if with_embedding:
            state = self._state("embedding", lambda: checkpoint.tensors(["tok_embeddings.weight"]))
            table = state["tok_embeddings.weight"].to(torch.bfloat16)[None, None] if state else None
            del state
            self.embedding = ttnn.as_tensor(
                table,
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=self.mesh_config.column_parallel(mesh_device),
                cache_file_name=get_cache_file_name(self.cache_dir / "embedding", "table"),
            )
            del table
            self._mark_complete("embedding")
        if with_head:
            state = self._state("head", lambda: checkpoint.tensors(["norm.weight", "output.weight"]))
            norm = state["norm.weight"].float().reshape(1, 1, 1, -1) if state else None
            head = state["output.weight"].T.contiguous()[None, None] if state else None
            del state
            self.final_norm = ttnn.as_tensor(
                norm,
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
                cache_file_name=get_cache_file_name(self.cache_dir / "head", "final_norm"),
            )
            self.lm_head = ttnn.as_tensor(
                head,
                device=mesh_device,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=self.mesh_config.column_parallel(mesh_device),
                cache_file_name=get_cache_file_name(self.cache_dir / "head", "lm_head"),
            )
            del head
            self._mark_complete("head")

        self.drafter = None
        if config.drafter is not None:
            missing = set(config.drafter.target_layer_ids) - set(self.layer_ids)
            assert not missing, f"the drafter taps layers {sorted(missing)} this rank does not build"
            name = f"dspark-{config.drafter.fingerprint}-v{DRAFTER_CACHE_VERSION}"
            state = self._state(name, lambda: dspark_tensors(config.drafter))
            self.drafter = ErgoDrafterPrefill(
                mesh_device, config.drafter, config, ccl_manager, self.mesh_config, state, self.cache_dir / name
            )
            del state
            self._mark_complete(name)

        self.layers = []
        for layer_idx in self.layer_ids:
            name = f"layer_{layer_idx:02d}"
            state = self._state(name, lambda i=layer_idx: checkpoint.layer(i))
            self.layers.append(
                ErgoDecoderLayer(
                    mesh_device,
                    config,
                    state,
                    layer_idx,
                    ccl_manager,
                    self.mesh_config,
                    self.seq_len_per_chip,
                    self.cache_dir / name,
                    self.trace_controller,
                    expert_dtype=expert_dtype,
                    expert_labels=self.expert_labels,
                    labels_row=labels_rows.get(layer_idx, 0),
                    label_slices=LABEL_SLICES if movable_experts else 1,
                    spare_slots=self.spare_slots,
                )
            )
            del state
            self._mark_complete(name)
        assert moe_chunks & (moe_chunks - 1) == 0, f"group sizes halve down to one chunk, got {moe_chunks}"
        sizes = [2**k for k in range(1, moe_chunks.bit_length())]
        self.group_trace_controllers = {size: SubDeviceTraceController(mesh_device) for size in sizes}
        self.group_route_ledgers, self.group_moes = {}, {}
        if sizes:
            assert self.seq_len_per_chip % LABEL_SLICES == 0, "each chunk's rows must start on label slice 0"
            self.group_padding = padding_config_tensor(
                mesh_device, [[0, 0]] * self.mesh_config.sp, sp_axis=self.mesh_config.sp_axis
            )
        for size, controller in self.group_trace_controllers.items():
            group_rows = size * self.seq_len_per_chip
            ccl_manager.preallocate_fused_rmsnorm_resources(
                [1, 1, group_rows, self.mesh_config.shard_size(config.hidden_size)],
                ttnn.bfloat16,
                self.mesh_config.tp_axis,
            )
            self.group_moes[size] = [
                (
                    layer.ffn.with_rows(group_rows, controller, self.group_padding)
                    if isinstance(layer.ffn, ErgoMoE)
                    else None
                )
                for layer in self.layers
            ]
        self.head_compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        if movable_experts:
            self.moes = [layer.ffn for layer in self.layers if isinstance(layer.ffn, ErgoMoE)]
            grid = mesh_device.compute_with_storage_grid_size()
            cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
            ready, done = (ttnn.create_global_semaphore(mesh_device, cores, 0) for _ in range(2))
            slot = self._slot(self.moes[0], 0)
            links = {"ready_semaphore": ready, "done_semaphore": done, "num_links": MOVE_LINKS}
            topology = ttnn.get_usable_topology(slot[0], ccl_manager.topology, self.mesh_config.sp_axis)
            self.ring = topology == ttnn.Topology.Ring
            if self.spare_slots:
                self.copy_list = ttnn.from_torch(
                    self._copy_list([]),
                    device=mesh_device,
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(0, 1)),
                )
                self.copy = partial(
                    ttnn.experimental.deepseek_prefill.copy_expert_slots,
                    self.copy_list,
                    slot,
                    topology=topology,
                    **links,
                )
            else:
                self.move_temps = [ttnn.allocate_tensor_on_device(t.spec, mesh_device) for t in slot]
                self.move = partial(ttnn.experimental.deepseek_prefill.move_expert_slot, **links)

    def _state(self, name, read) -> dict:
        """The checkpoint tensors of ``name``, or {} when its cache is complete (load from cache only)."""
        hit = (self.cache_dir / name / COMPLETE_MARKER).exists()
        self.cache_hits.append((name, hit))
        logger.info(f"[ergo-pf] weight cache {'hit' if hit else 'miss'}: {self.cache_dir / name}")
        if hit:
            return {}
        (self.cache_dir / name).mkdir(parents=True, exist_ok=True)
        return read()

    def _mark_complete(self, name) -> None:
        (self.cache_dir / name / COMPLETE_MARKER).touch()

    def embed(self, tokens):
        """SP-sharded uint32 tokens [1, 1, chunk/SP] -> the bf16 residual stream [1, 1, chunk/SP, hidden/TP]."""
        x = ttnn.embedding(tokens, self.embedding, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16)
        return ttnn.unsqueeze_to_4D(x)

    def prefill_forward(
        self,
        x,
        rope_mats,
        kv_cache,
        metadata: ChunkMetadata,
        slot_start: tuple[int, int],
        skip_lm_head=True,
        on_layer_complete=None,
        drafter_slabs=None,
    ) -> ttnn.Tensor:
        """One chunk of the residual stream through every built layer, then the head unless skipped. With
        ``drafter_slabs`` the drafter's taps fold in as their layers finish and its K/V land in the slabs."""
        tapped = None
        for i, layer in enumerate(self.layers):
            out = layer(x, rope_mats, self.transformation_mat, kv_cache, metadata, i, slot_start)
            x.deallocate(True)
            x = out
            if drafter_slabs is not None and self.layer_ids[i] in self.drafter.fc:
                tapped = self.drafter.tap(self.layer_ids[i], x, tapped)
            if on_layer_complete is not None:
                on_layer_complete(i)
        if drafter_slabs is not None:
            self.drafter.write(tapped, drafter_slabs, rope_mats, self.transformation_mat, metadata)
        if self.expert_labels is not None:
            self.route_ledger = ttnn.concat(
                [moe.route_counts for moe in self.moes], dim=0, memory_config=ttnn.DRAM_MEMORY_CONFIG
            )
        if skip_lm_head:
            return x
        logits = self.head(x)
        x.deallocate(True)
        return logits

    def prefill_forward_group(
        self,
        xs: list[ttnn.Tensor],
        rope_mats,
        kv_cache,
        metadatas: list[ChunkMetadata],
        slot_starts: list[tuple[int, int]],
        on_layer_complete=None,
        drafter_slabs=None,
    ) -> list[ttnn.Tensor]:
        """A group of consecutive chunks, one of the built group sizes, through every built layer, each MoE once over
        all their rows; returns each chunk's residual stream. ``write_group_padding`` goes first;
        ``on_layer_complete(i)`` follows each layer of all the chunks. With ``drafter_slabs`` each chunk keeps its own
        fc sum and writes its drafter K/V with its own metadata after the last layer."""
        size = len(xs)
        assert size in self.group_moes, f"groups hold {list(self.group_moes)} chunks, got {size}"
        rows = self.seq_len_per_chip
        tapped = [None] * size
        for i, (layer, moe) in enumerate(zip(self.layers, self.group_moes[size])):
            outs = []
            for x, metadata, slot_start in zip(xs, metadatas, slot_starts, strict=True):
                if moe is None:
                    outs.append(layer(x, rope_mats, self.transformation_mat, kv_cache, metadata, i, slot_start))
                else:
                    outs.append(layer.attend(x, rope_mats, self.transformation_mat, kv_cache, metadata, i, slot_start))
                x.deallocate(True)
            if moe is not None:
                joined = ttnn.concat(outs, dim=2, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                for attended in outs:
                    attended.deallocate(True)
                out = layer.feed_forward(joined, None, moe)
                joined.deallocate(True)
                width = out.shape[-1]
                outs = [ttnn.slice(out, [0, 0, k * rows, 0], [1, 1, (k + 1) * rows, width]) for k in range(size)]
                out.deallocate(True)
            xs = outs
            if drafter_slabs is not None and self.layer_ids[i] in self.drafter.fc:
                tapped = [self.drafter.tap(self.layer_ids[i], x, total) for x, total in zip(xs, tapped)]
            if on_layer_complete is not None:
                on_layer_complete(i)
        if drafter_slabs is not None:
            for total, metadata in zip(tapped, metadatas, strict=True):
                self.drafter.write(total, drafter_slabs, rope_mats, self.transformation_mat, metadata)
        if self.expert_labels is not None:
            self.group_route_ledgers[size] = ttnn.concat(
                [moe.route_counts for moe in self.group_moes[size] if moe is not None],
                dim=0,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        return xs

    def write_group_padding(self, chunks: list[PrefillChunk]) -> None:
        """Writes the grouped MoE's padding config for the group ``chunks``."""
        rows = group_padding_rows(chunks, self.mesh_config.sp, self.seq_len_per_chip)
        host = ttnn.from_torch(
            torch.tensor(rows, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(
                self.mesh_device,
                dims=mesh_shard_dims(0, self.mesh_config.sp_axis),
                mesh_shape=self.mesh_device.shape,
            ),
        )
        ttnn.copy_host_to_device_tensor(host, self.group_padding)

    def head(self, x):
        """Final norm + LM head: [1, 1, chunk/SP, hidden/TP] -> logits [1, 1, chunk/SP, vocab/TP]."""
        full = self.mesh_config.allgather(x, self.ccl, axis=self.mesh_config.tp_axis, dim=3)
        normed = ttnn.rms_norm(
            full, weight=self.final_norm, epsilon=self.config.rms_norm_eps, compute_kernel_config=self.head_compute
        )
        full.deallocate(True)
        logits = ttnn.matmul(normed, self.lm_head, dtype=ttnn.bfloat16, compute_kernel_config=self.head_compute)
        normed.deallocate(True)
        return logits

    def _write_labels(self) -> None:
        """Copies the host label table into the device table every MoE gate reads."""
        host = ttnn.from_torch(
            self.label_table.flatten(0, 1),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )
        ttnn.copy_host_to_device_tensor(host, self.expert_labels)

    def warm_expert_moves(self) -> None:
        """Runs an empty copy list, or without spares every chip pair's move, so the programs precede capture."""
        if self.spare_slots:
            self.copy_experts([])
            return
        rows, cols = tuple(self.mesh_device.shape)
        coords = [ttnn.MeshCoordinate(r, c) for r in range(rows) for c in range(cols)]
        slot = self._slot(self.moes[0], 0)
        for src in coords:
            for dst in coords:
                if src[0] != dst[0] and src[1] != dst[1]:
                    continue
                for tensor, temp in zip(slot, self.move_temps):
                    self.move(tensor, temp, src, dst)

    @staticmethod
    def _slot(moe: ErgoMoE, local: int) -> list[ttnn.Tensor]:
        """The tensors that hold one expert slot on every chip."""
        return [moe.up[local], moe.down[local], moe.expert_norm[local]]

    def _copy_list(self, copies) -> torch.Tensor:
        """``copy_expert_slots``'s list for ``copies`` [rows, cols, directions, words], each routed by ``copy_route``."""
        rows, cols = tuple(self.mesh_device.shape)
        kinds = len(self._slot(self.moes[0], 0))
        lists, load = torch.zeros(rows, cols, 2, 1 + 4 * kinds * COPIES_PER_LINK, dtype=torch.int64), {}
        for source, target, source_chip, target_chip in copies:
            direction, hops, links = copy_route(source_chip, target_chip, rows, load, self.ring)
            for link in links:
                load[link] = load.get(link, 0) + 1
            words = lists[source_chip % rows, source_chip // rows, direction]
            for kind, (a, b) in enumerate(zip(source, target)):
                first = 1 + 4 * int(words[0])
                words[first : first + 4] = torch.tensor([hops, kind, a.buffer_address(), b.buffer_address()])
                words[0] += 1
        return lists

    def copy_experts(self, copies) -> None:
        """Runs all ``copies`` [(source slot tensors, target slot tensors, source chip, target chip)] at once."""
        host = ttnn.from_torch(
            self._copy_list(copies),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh_device, mesh_shape=tuple(self.mesh_device.shape), dims=(0, 1)),
        )
        ttnn.copy_host_to_device_tensor(host, self.copy_list)
        self.copy()

    def move_experts(self, moves, labels: torch.Tensor) -> None:
        """Runs slot moves [(layer id, "swap" or "copy", label a, label b)], then writes table ``labels``: swaps in order,
        on a model without spare slots, or copies all at once, on one with them."""
        shape, copies = tuple(self.mesh_device.shape), []
        for layer_id, kind, label_a, label_b in moves:
            moe = self.moes[self.moe_layer_ids.index(layer_id)]
            assert (kind == "copy") == bool(self.spare_slots), f"a {kind} with {self.spare_slots} spare slots"
            coord_a, local_a = label_slot(label_a, shape, moe.experts_per_chip)
            coord_b, local_b = label_slot(label_b, shape, moe.experts_per_chip)
            slots = self._slot(moe, local_a), self._slot(moe, local_b)
            if kind == "copy":
                copies.append((*slots, label_a // moe.experts_per_chip, label_b // moe.experts_per_chip))
                continue
            for slot_a, slot_b, temp in zip(*slots, self.move_temps):
                if coord_a == coord_b:
                    self.move(slot_a, temp, coord_a, coord_a)
                    self.move(slot_b, slot_a, coord_a, coord_a)
                    self.move(temp, slot_b, coord_a, coord_a)
                else:
                    self.move(slot_a, temp, coord_a, coord_b)
                    self.move(slot_b, temp, coord_b, coord_a)
                    self.move(temp, slot_b, coord_b, coord_b)
                    self.move(temp, slot_a, coord_a, coord_a)
        if copies:
            self.copy_experts(copies)
        self.label_table = labels.clone()
        self._write_labels()

    def place_experts(self, labels: torch.Tensor) -> None:
        """Places experts from the weight cache in label table ``labels``, then writes the table."""
        for row, moe in enumerate(self.moes):
            moe.place_experts(labels[row], self.label_table[row])
        self.label_table = labels.clone()
        self._write_labels()
