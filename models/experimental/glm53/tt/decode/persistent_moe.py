# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3's MoE as a persistent TP16 server on Wormhole: one ``fused_experts`` launch serving every MoE layer.

The port of DeepSeek V4.1's ``PersistentMoE`` (metal_2 ``deepseek_v41_flash/tt/decode/persistent_moe.py``) to GLM on a
Wormhole Galaxy. The MoE is the 4x4 submesh at mesh rows 4-7 of the 8x4 Galaxy (DeepSeek: 3x4, TP12), each layer's
weights TP16 on it (DRAM ND-sharded, one ``[D/4, 64]`` gate/up K piece and one ``[I/16, 64]`` down slice a shard, round
robin over the 12 banks), and a requester is a 1x4 submesh above it (row 3). The op is launched once, on the first layer's
tensors, and loops on the device: it takes ``[64-byte header | rows]`` pages from its requesters over D2D sockets, the
header naming a row of the layer table, routes the rows (its router is sharded by expert over the 16 chips: chip m
scores experts ``[32m, 32m + 32)``), runs the union of their top-8 and the shared expert, and every MoE chip sends its
partial straight to the requester, which sums the sixteen (``persistent_moe_request``).

What differs from DeepSeek, all for GLM's shapes on Wormhole's 8x9 worker grid:

* The op runs 4 expert groups (2 columns x 8 rows each) on the 8-wide grid, not 6; a group folds each of its 6 output
  slices per down core (D = 6144 is 96 shards over 16 down cores).
* The router row (y = 8) holds 4 K-split partial cores, the reducer and the route merge on x 0-5; the control/socket
  core is (7, 8) and the one fabric link's sender (6, 8). One link, not two.
* The router is GLM's: sigmoid scores plus the correction bias, ranked in fp32 (HiFi4 partials in an fp32 DEST,
  summed exactly, fp32 top-k), since GLM's 8th and 9th rankings sit ~2e-4 apart beside a ~35 bias. The bias goes in
  bf16 less its mean, as the TP8 single-op MoE does.
* TP16, not TP12: I = 2048 is 4 whole tiles a chip over 16 chips, so no expert is padded (over 12 chips it would
  have to be padded to 2304, a ninth of every read zeros).
* 256 experts are padded to 512 slots (the sharded router's 32 per chip): the 256 padding columns of the gate are
  zero and their bias -1e9, so they are never picked; their weights alias expert 0.
* The shared expert is laid out as DeepSeek's ``FusedSharedExpert`` (the op reads it with its own readers): bf8,
  gate/up in whole-K ``[D, 64]`` shards, down one tile row a shard; its 4 I-tiles go one to each of the 4 groups.
* Requests are blocks of 1, 2, 4 or 8 token rows (``rows``), each routed on its own, the union of their picks run once;
  a block travels as its ``(rows x 32)`` tiles (:func:`tile_rows`), and a verify step's ``[1, 1, rows, D]`` tensor in
  those tiles is a request as it is (:meth:`GLM53PersistentMoE.request`). The fp32 router has no native one-row mode, so a launch serves one block size
  (``DEEPSEEK_V41_MOE_NATIVE_ONE_ROW=0`` is set here, before the op reads it).

Once launched, the MoE mesh's cores belong to the op until :meth:`GLM53PersistentMoE.stop`.
"""

import functools
import os
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import torch
import ttnn

# The fp32 sigmoid router has no native one-row path (fused_experts' program factory refuses it); the C++ side reads
# this once per process, so set it before the first request op.
os.environ.setdefault("DEEPSEEK_V41_MOE_NATIVE_ONE_ROW", "0")

GALAXY_MESH = (8, 4)
MOE_MESH_SHAPE = (4, 4)
MOE_MESH_OFFSET = (4, 0)
TP_SIZE = MOE_MESH_SHAPE[0] * MOE_MESH_SHAPE[1]
REQUESTER_ROW = 3
STOP_LAYER = 0xFFFFFFFF
HEADER_BYTES = 64
TILE = 32
# The op's slot count: 32 experts a chip.
PADDED_EXPERTS = 32 * TP_SIZE
# gate/up K pieces per column shard (storage only; the readers span them): TP16's 4 column shards x 6 = 24 shards an
# expert, 2 on each of the 12 DRAM banks (x 4 = 16 would put 2 on banks 0-3 and 1 on the rest). Even, for the
# routed K-split's halves.
GATE_UP_K_SHARDS = int(os.environ.get("GLM53_PMOE_GU_K_SHARDS", "6"))
DRAM_BANKS = 12
# The expert grid's rows (Wormhole: 8 rows of 2-column groups); its output cores are group 0's 16 (x 0-1).
GRID_Y = 8
DOWN_CORES_PER_EXPERT = 2 * GRID_Y
ALL_REDUCE_AXES = (1, 0)
PAD_BIAS = -1.0e9
BLOCK_ROWS = (1, 2, 4, 8)  # the token rows a server can be launched for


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


def slice_banks() -> list[int] | None:
    """The op's slice-mode bank table (``TT_FUSED_EXPERTS_SLICE_BANKS``: 12 bank ids, 3 a gate/up column shard), or
    None for the plain round-robin placement."""
    spec = os.environ.get("TT_FUSED_EXPERTS_SLICE_BANKS", "")
    if not spec:
        return None
    banks = [int(b) for b in spec.split(",")]
    assert sorted(banks) == list(range(DRAM_BANKS)), f"slice banks must be a permutation of 0..11, got {banks}"
    return banks


def place_gate_up(gu: torch.Tensor, chips: int, banks: list[int]) -> torch.Tensor:
    """Each chip's ``[D, 2 s]`` gate/up re-blocked so K-piece k of column shard c lands on storage shard
    ``banks[3 c + k % 3] + 12 (k // 3)`` (round-robin shard i sits on bank i % 12): column shard c, which the slice
    mode's group c alone reads, stays on its 3 banks."""
    d = gu.shape[0] // chips
    cols = gu.shape[1] // (2 * TILE)
    k_shards = GATE_UP_K_SHARDS
    assert cols * k_shards == 2 * DRAM_BANKS and len(banks) == 3 * cols, "slice placement needs 4 x 6 shards"
    rows = d // k_shards
    blocks = gu.reshape(chips, k_shards, rows, cols, 2 * TILE)
    out = torch.empty_like(blocks)
    for k in range(k_shards):
        for c in range(cols):
            s = banks[3 * c + k % 3] + DRAM_BANKS * (k // 3)
            out[:, s // cols, :, s % cols] = blocks[:, k, :, c]
    return out.reshape(chips * d, cols * 2 * TILE)


def banked() -> bool:
    """The op's banked expert path (``TT_FUSED_EXPERTS_BANKED=1``): bank cores each multiplying only what their own
    DRAM bank holds (see the op's banked_reader.cpp), which needs the weights in :func:`bank_gate_up` /
    :func:`bank_down` order."""
    return os.environ.get("TT_FUSED_EXPERTS_BANKED", "0") == "1"


def _tiles(m: torch.Tensor) -> torch.Tensor:
    r, c = m.shape
    return m.reshape(r // TILE, TILE, c // TILE, TILE).permute(0, 2, 1, 3)


def _untiles(t: torch.Tensor) -> torch.Tensor:
    tr, tc = t.shape[:2]
    return t.permute(0, 2, 1, 3).reshape(tr * TILE, tc * TILE)


@functools.lru_cache(maxsize=None)
def _bank_gate_up_pages(kt: int, nt: int) -> torch.Tensor:
    """``[banks, tiles]``: the flat tile index, in the uploaded gate/up, of bank b's t-th tile (shards b and b + 12)."""
    rows = kt // GATE_UP_K_SHARDS
    t = torch.arange(16 * nt)
    sh = torch.arange(DRAM_BANKS)[:, None] + DRAM_BANKS * (t // (rows * 2))
    u = t % (rows * 2)
    return ((sh // 4) * rows + u // 2) * nt + (sh % 4) * 2 + u % 2


@functools.lru_cache(maxsize=None)
def _bank_down_pages(it: int, dt: int) -> torch.Tensor:
    """``[banks, tiles]``: the flat tile index, in the uploaded down, of bank b's t-th tile (shards b + 12j)."""
    t = torch.arange(it * 16)
    q = torch.arange(DRAM_BANKS)[:, None] + DRAM_BANKS * (t // 8)
    u = t % 8
    return (u // 2) * dt + 2 * q + u % 2


@functools.lru_cache(maxsize=None)
def _bank_gate_up_perm(kt: int, nt: int) -> torch.Tensor:
    """``out tile i = in tile perm[i]`` (flat row-major tile indices) for :func:`bank_gate_up`."""
    assert (kt, nt) == (16 * DRAM_BANKS, 8) and GATE_UP_K_SHARDS == 6, "banked gate/up needs [6144, 256], 6 K-shards"
    pages = _bank_gate_up_pages(kt, nt)
    perm = torch.empty(kt * nt, dtype=torch.long)
    for b in range(DRAM_BANKS):
        perm[pages[b]] = 16 * b * nt + torch.arange(16 * nt)
    return perm


@functools.lru_cache(maxsize=None)
def _bank_down_perm(it: int, dt: int) -> torch.Tensor:
    """``out tile i = in tile perm[i]`` for :func:`bank_down`."""
    assert (it, dt) == (4, 16 * DRAM_BANKS), "banked down needs [128, 6144]"
    pages = _bank_down_pages(it, dt)
    t = torch.arange(it * 16)
    perm = torch.empty(it * dt, dtype=torch.long)
    for b in range(DRAM_BANKS):
        perm[pages[b]] = (t // 16) * dt + 16 * b + t % 16
    return perm


def _permute_tiles(m: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    w = _tiles(m)
    kt, nt = w.shape[:2]
    return _untiles(w.reshape(kt * nt, TILE, TILE)[perm].reshape(kt, nt, TILE, TILE))


def bank_gate_up(gu: torch.Tensor) -> torch.Tensor:
    """One chip's ``[D, 2 s]`` gate/up, tiles moved so that bank b's run of the [D / 6, 64]-shard round robin (shards b
    and b + 12, 64 tiles each, row-major) is the row-major [16 x 8] tile block of K rows [16b, 16b + 16)."""
    return _permute_tiles(gu, _bank_gate_up_perm(gu.shape[0] // TILE, gu.shape[1] // TILE))


def bank_down(dn: torch.Tensor) -> torch.Tensor:
    """One chip's ``[s, D]`` down, tiles moved so that bank b's run of the [s, 64]-shard round robin (shards b + 12j,
    8 tiles each, row-major [4 x 2]) is the row-major [4 x 16] tile block of D columns [16b, 16b + 16)."""
    return _permute_tiles(dn, _bank_down_perm(dn.shape[0] // TILE, dn.shape[1] // TILE))


# A bank core's weight chunks (banked_reader.cpp: kRoutedChunk, kSharedChunk), and a block-float tile's exponent bytes.
ROUTED_CHUNK, SHARED_CHUNK = 32, 16
GATE_UP_BANK_COLS, DOWN_BANK_COLS = 8, 16  # tile columns of a bank's gate/up and down block
BFP_EXP_BYTES = 64


def _host_bytes(t: ttnn.Tensor) -> list[torch.Tensor]:
    """The storage bytes of a host mesh tensor's shards, in place."""
    origin = ttnn.MeshCoordinate(0, 0)
    return [torch.from_dlpack(s.host_buffer().get_shard(origin)) for s in ttnn.get_device_tensors(t)]


def bank_split() -> int:
    """The op's bank cores per DRAM bank (``TT_FUSED_EXPERTS_BANK_SPLIT``), each with a slice of its bank's columns."""
    col_router = os.environ.get("TT_FUSED_EXPERTS_COL_ROUTER", "0") == "1"
    return int(os.environ.get("TT_FUSED_EXPERTS_BANK_SPLIT", "1" if col_router else "2"))


def bank_chunks(
    src: ttnn.Tensor, pages: torch.Tensor, cols: int, chunk: int, dst: ttnn.Tensor | None = None
) -> ttnn.Tensor:
    """The banked weights as the bank cores read them, from plain tiles in :func:`bank_gate_up` / :func:`bank_down`
    order (``pages``: ``_bank_*_pages``; ``cols``: a bank block's tile columns, 8 or 16).

    Each bank's row-major block becomes one row-major block a bank core (:func:`bank_split` slices of its columns).
    Then every ``chunk`` tiles in a row become one exponents-first run, all the tiles' exponents and then all their
    mantissas, which the banked compute's unpacker steps through by itself (custom_mm_block_exps_first).

    ``src``: a packed block-float host mesh tensor, rewritten in place, or into ``dst`` (a tensor loaded from a file is
    a read-only mapping). The values no longer read back through ``ttnn.to_torch``."""
    split = bank_split()
    slices = torch.arange(pages.shape[1]).view(-1, split, cols // split).permute(1, 0, 2).reshape(-1)
    source, order = pages[:, slices].reshape(-1), pages.reshape(-1)
    for s, d in zip(_host_bytes(src), _host_bytes(src if dst is None else dst), strict=True):
        runs = s.view(order.numel(), -1)[source].view(order.numel() // chunk, chunk, -1)
        exps, mants = runs[:, :, :BFP_EXP_BYTES], runs[:, :, BFP_EXP_BYTES:]
        runs = torch.cat([exps.flatten(1), mants.flatten(1)], dim=1)
        d.view(order.numel(), -1)[order] = runs.view(order.numel(), -1)
    return src if dst is None else dst


def _as_int32(values):
    return torch.tensor([v - (1 << 32) if v >= 1 << 31 else v for v in values], dtype=torch.int32)


def tp_expert(gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor, tp: int = TP_SIZE):
    """One expert's tensor-parallel host slices in the op's layout: ``gate``/``up`` ``[D, I]`` (x @ gate), ``down``
    ``[I, D]``, I whole tiles a chip. Returns ``([tp * D, 2 s], [tp * s, D])``: chip c's gate/up ``[D, 2 s]`` (gate and
    up interleaved one 32-column tile at a time) and its down rows ``[s, D]``, stacked."""
    d, inter = gate.shape
    if inter % (tp * TILE):
        raise ValueError(f"I = {inter} is not whole tiles over {tp} chips")
    s = inter // tp
    t = s // TILE
    # [D, tp, t, 32] each -> [D, tp, t, 2, 32] -> chip-major [tp, D, 2 s]
    g = gate.reshape(d, tp, t, TILE)
    u = up.reshape(d, tp, t, TILE)
    gu = torch.stack([g, u], dim=3).reshape(d, tp, 2 * s).permute(1, 0, 2).reshape(tp * d, 2 * s)
    return gu.contiguous(), down.contiguous()


@dataclass
class ServerLayer:
    """One MoE layer's TP16 tensors on the MoE mesh. ``gate_up`` / ``down``: :data:`PADDED_EXPERTS` per-expert
    tensors (the padding experts alias expert 0); ``router_column``: chip m's ``[D, 32]`` gate column m (DRAM);
    ``bias``: the ``[1, 1, 1, 512]`` bf16 ranking bias (replicated)."""

    gate_up: list
    down: list
    shared_gate_up: ttnn.Tensor
    shared_down: ttnn.Tensor
    router_column: ttnn.Tensor
    bias: ttnn.Tensor
    hidden: int
    intermediate: int  # per chip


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
    routed: Sequence[tuple] | None = None,
) -> ServerLayer:
    """A layer's server tensors from host weights.

    ``gate`` ``[D, E]`` (scores = sigmoid(x @ gate)), ``bias`` ``[E]`` (the correction bias), ``expert(e)`` -> expert
    e's ``(gate [D, I], up [D, I], down [I, D])``, ``shared`` the shared expert's. ``distinct`` (tests) maps an expert
    to the expert whose tensors it shares (``{e: e % 16}``): only the distinct ones are built. ``routed`` (the cache,
    :func:`load_routed`) gives the routed experts' device ``(gate_up, down)`` instead; ``expert`` is then unused."""
    chips = moe_mesh.get_num_devices()
    assert chips == TP_SIZE, f"the server runs TP{TP_SIZE}, got a {chips}-chip mesh"
    d = gate.shape[0]
    shard = ttnn.ShardTensorToMesh(moe_mesh, dim=0)
    rep = ttnn.ReplicateTensorToMesh(moe_mesh)

    def upload(g, u, dn, shared=False):
        # The routed experts' gate/up K-split in GATE_UP_K_SHARDS pieces, their down [s, 64] shards; the shared
        # expert's as DeepSeek's FusedSharedExpert (its own readers): gate/up whole-K [D, 64] shards, down one tile
        # row [32, 64] a shard, in bfloat8_b.
        gu, dnp = tp_expert(g.float(), u.float(), dn.float())
        s = gu.shape[1] // 2
        if banked():
            gu = torch.cat([bank_gate_up(c) for c in gu.chunk(chips)])
            dnp = torch.cat([bank_down(c) for c in dnp.chunk(chips)])
        elif not shared and (banks := slice_banks()) is not None:
            gu = place_gate_up(gu, chips, banks)
        # Banked: the shared expert in the routed layout too (all 12 banks).
        routed_layout = not shared or banked()
        part_dtype = shared_dtype if shared else dtype

        def to_mesh(m, pages, cols, memory_config):
            # Banked: packed on the host, then its bytes put in the bank cores' order.
            t = ttnn.from_torch(
                m,
                dtype=part_dtype,
                layout=ttnn.TILE_LAYOUT,
                device=None if banked() else moe_mesh,
                mesh_mapper=shard,
                memory_config=None if banked() else memory_config,
            )
            if not banked():
                return t
            return bank_chunks(t, pages, cols, SHARED_CHUNK if shared else ROUTED_CHUNK).to(moe_mesh, memory_config)

        kt, st = d // TILE, s // TILE
        gu_t = to_mesh(
            gu,
            _bank_gate_up_pages(kt, 2 * st) if banked() else None,
            GATE_UP_BANK_COLS,
            _nd_dram(d // GATE_UP_K_SHARDS if routed_layout else d, 2 * s, 2 * TILE),
        )
        dn_t = to_mesh(
            dnp,
            _bank_down_pages(st, kt) if banked() else None,
            DOWN_BANK_COLS,
            _nd_dram(s if routed_layout else TILE, d, 2 * TILE),
        )
        return gu_t, dn_t, s

    built = {}
    gate_up, down = [], []
    for e in range(num_experts):
        if routed is not None:
            gate_up.append(routed[e][0])
            down.append(routed[e][1])
            continue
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
    if os.environ.get("TT_FUSED_EXPERTS_COL_ROUTER", "0") == "1":
        # Column router: chip m ranks the 128 experts of its mesh row group (4 reducers x 32).
        columns = torch.stack([gate_cols[:, 128 * (m // 4) : 128 * (m // 4) + 128] for m in range(chips)]).unsqueeze(1)
    else:
        columns = torch.stack([gate_cols[:, 32 * m : 32 * (m + 1)] for m in range(chips)]).unsqueeze(
            1
        )  # [chips,1,D,32]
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


def routed_memory_configs(hidden: int, inter_per_chip: int) -> tuple[ttnn.MemoryConfig, ttnn.MemoryConfig]:
    """The routed experts' gate/up and down DRAM specs (as :func:`build_layer` uploads them)."""
    return (
        _nd_dram(hidden // GATE_UP_K_SHARDS, 2 * inter_per_chip, 2 * TILE),
        _nd_dram(inter_per_chip, hidden, 2 * TILE),
    )


def load_routed(moe_mesh, cache_dir, layer: int, num_experts: int, hidden: int, inter: int) -> list[tuple]:
    """Layer ``layer``'s routed experts from the server cache (``tt/pmoe_cache.py``) onto ``moe_mesh``."""
    from models.experimental.glm53.tt import pmoe_cache

    assert banked(), "the server cache holds the banked layout (TT_FUSED_EXPERTS_BANKED=1)"
    gu_mc, dn_mc = routed_memory_configs(hidden, inter // TP_SIZE)
    shape = tuple(moe_mesh.shape)
    kt, st = hidden // TILE, inter // TP_SIZE // TILE
    gu_pages, dn_pages = _bank_gate_up_pages(kt, 2 * st), _bank_down_pages(st, kt)

    def load(path, pages, cols, memory_config):
        # The files hold plain tiles (tt/pmoe_cache.py).
        t = ttnn.load_tensor(path)
        host = ttnn.allocate_tensor_on_host(t.spec, moe_mesh)
        return bank_chunks(t, pages, cols, ROUTED_CHUNK, dst=host).to(moe_mesh, memory_config)

    out = []
    for e in range(num_experts):
        gu_p, dn_p = pmoe_cache.pmoe_paths(cache_dir, f"L{layer}", e, shape)
        out.append((load(gu_p, gu_pages, GATE_UP_BANK_COLS, gu_mc), load(dn_p, dn_pages, DOWN_BANK_COLS, dn_mc)))
    return out


class GLM53PersistentMoE:
    """The persistent op over ``layers`` (``{layer id: ServerLayer}``) on ``moe_mesh``, serving one requester per mesh
    of ``request_meshes``, every request a block of ``rows`` token rows.

    ``single_senders`` (per requester) has the requester's first chip send each request to all sixteen MoE chips (one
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
        num_links: int = 2,
    ):
        if rows not in BLOCK_ROWS:
            raise ValueError(f"a request block takes {BLOCK_ROWS} rows, got {rows}")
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
        # partials parts (the requester's sum cores, request_core and its left neighbours): at least 2, and a multiple
        # of the links (each link carries whole parts)
        self.parts = int(os.environ.get("GLM53_PMOE_PARTS", max(2, num_links)))
        self._single = list(single_senders) if single_senders is not None else [False] * len(self.request_meshes)

        moe_rows, moe_cols = tuple(moe_mesh.shape)
        self.request_tx, self.request_rx, self.partials, self.inputs = [], [], [], []
        for j, mesh in enumerate(self.request_meshes):
            shape = tuple(mesh.shape)
            single = self._single[j]
            if shape == (1, moe_cols):
                # A row above the MoE: chip c sends down MoE column c (or chip 0 to all, ``single``).
                pairs = [((0, 0 if single else c), (r, c)) for c in range(moe_cols) for r in range(moe_rows)]
            elif shape == (moe_rows, 1):
                # A column beside the MoE (a TP8 attention stage): chip r sends along MoE row r.
                pairs = [((r, 0), (r, c)) for r in range(moe_rows) for c in range(moe_cols)]
            else:
                raise ValueError(
                    f"a requester is a 1 x {moe_cols} row or a {moe_rows} x 1 column beside the MoE, got {shape}"
                )
            connections = [
                ttnn.SocketConnection(
                    ttnn.MeshCoreCoord(ttnn.MeshCoordinate(*src), self.request_core),
                    ttnn.MeshCoreCoord(ttnn.MeshCoordinate(*dst), self.socket_core),
                )
                for src, dst in pairs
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
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x - self.parts + 1, y), ttnn.CoreCoord(x, y))])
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
            # GLM53_PMOE_L1_IO=1: the row (and so each response, in its spec) in L1, as a decode activation is.
            memory_config=ttnn.L1_MEMORY_CONFIG
            if os.environ.get("GLM53_PMOE_L1_IO", "0") == "1"
            else ttnn.DRAM_MEMORY_CONFIG,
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

    def request(self, requester: int, layer: int, tensor=None, prefetch=None):
        """Dispatches ``requester``'s request for ``layer`` without waiting: returns the reduced block, ``[1, 1, 1,
        rows * D]`` in ``tensor``'s spec (``(rows x 32)`` tiles for several rows), on every requester chip. ``tensor`` may
        also be the block as ``[1, 1, rows, D]`` TILE in ``(rows x 32)`` tiles, in any memory; so is the result then.
        ``prefetch``: ``persistent_moe_request``'s ``prefetch_*`` arguments, copies the requester's idle cores make while
        the MoE runs."""
        return self._send(requester, self.table_rows[layer], tensor, prefetch)

    def _send(self, requester: int, row: int, tensor=None, prefetch=None):
        return ttnn.experimental.deepseek.moe.persistent_moe_request(
            self.inputs[requester] if tensor is None else tensor,
            layer=row,
            request_socket=self.request_tx[requester],
            partials=self.partials[requester],
            **(prefetch or {}),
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


# The column layout (a model Galaxy): the MoE the 8x2 block of mesh columns 1-2, the requesters the TP8 attention
# columns either side of it (0 and 3), each beside one MoE column.
COLS_MOE_SHAPE = (8, 2)
COLS_MOE_OFFSET = (0, 1)
COLS_REQUESTER_COLUMNS = (0, 3)


def create_column_meshes(full_device, requester_columns: Sequence[int] = COLS_REQUESTER_COLUMNS):
    """``(moe_mesh, [request meshes])`` on the 8x4 Galaxy in the column layout: the 8x2 MoE at columns 1-2, an 8x1
    requester per column of ``requester_columns``."""
    if tuple(full_device.shape) != GALAXY_MESH:
        raise ValueError(f"the server's layout needs the {GALAXY_MESH} mesh, got {tuple(full_device.shape)}")
    moe_mesh = full_device.create_submesh(ttnn.MeshShape(*COLS_MOE_SHAPE), ttnn.MeshCoordinate(*COLS_MOE_OFFSET))
    request_meshes = [
        full_device.create_submesh(ttnn.MeshShape(COLS_MOE_SHAPE[0], 1), ttnn.MeshCoordinate(0, c))
        for c in requester_columns
    ]
    return moe_mesh, request_meshes


def create_meshes(full_device, requester_rows: Sequence[int] = (REQUESTER_ROW,)):
    """``(moe_mesh, [request meshes])`` on the 8x4 Galaxy: the 4x4 MoE at row 4, a 1x4 requester per row
    (``GLM53_PMOE_LAYOUT=cols``: :func:`create_column_meshes` instead)."""
    if os.environ.get("GLM53_PMOE_LAYOUT", "rows") == "cols":
        return create_column_meshes(full_device)
    if tuple(full_device.shape) != GALAXY_MESH:
        raise ValueError(f"the server's layout needs the {GALAXY_MESH} mesh, got {tuple(full_device.shape)}")
    moe_mesh = full_device.create_submesh(ttnn.MeshShape(*MOE_MESH_SHAPE), ttnn.MeshCoordinate(*MOE_MESH_OFFSET))
    cols = MOE_MESH_SHAPE[1]
    request_meshes = [
        full_device.create_submesh(ttnn.MeshShape(1, cols), ttnn.MeshCoordinate(r, 0)) for r in requester_rows
    ]
    return moe_mesh, request_meshes


# The settings the TP16 server runs best at (test_moe_persistent_tp16's traced 1-row benchmark). The server's own
# (LAUNCH_ENV) are set only while it is built and launched: fused_experts reads them at every program build, and a
# MoE layer left in a stage (its single op, unbanked weights) must not see them. The request op's (REQUEST_ENV) stay
# set for the process. Neither overrides a value already set.
LAUNCH_ENV = {
    "TT_FUSED_EXPERTS_BANKED": "1",
    "TT_FUSED_EXPERTS_ROUTER_SLOTS": "8",
}
REQUEST_ENV = {
    "TT_FE_REQ_PARTNERS": "2",
    "TT_FE_REQ_MIN_PARTNER_PACKETS": "2",
}
SERVICE_LINKS = int(os.environ.get("GLM53_PMOE_LINKS", "4"))


class MoEService:
    """The persistent MoE server as the model's decode stages use it: the MoE layers ``layer_ids`` run on
    ``moe_mesh`` (8x2, the column layout), and decode stage ``k`` (on ``request_meshes[k]``, an 8x1 column beside it)
    requests them as requester ``k``. Built in two steps: the stages are built first (their served layers hold a
    :class:`ServedMoE`, no expert weights), then :meth:`launch` uploads the served layers and starts the op -- before
    the stages' warm-up, which runs the requests eagerly.

    ``rows``: the token rows of every request, the stages' tokens per step -- 1 for plain decode, T for a verify step of
    T tokens (2, 4 or 8). One launch serves one block size."""

    def __init__(self, moe_mesh, request_meshes: Sequence, layer_ids, rows: int = 1):
        if rows not in BLOCK_ROWS:
            raise ValueError(f"a request block takes {BLOCK_ROWS} rows, got {rows}")
        self.rows = rows
        for k, v in REQUEST_ENV.items():
            os.environ.setdefault(k, v)
        self.moe_mesh = moe_mesh
        self.request_meshes = list(request_meshes)
        self.layer_ids = sorted(layer_ids)
        self.server: GLM53PersistentMoE | None = None

    def serves(self, layer: int) -> bool:
        return layer in self.layer_ids

    def requester_of(self, mesh) -> int:
        for k, m in enumerate(self.request_meshes):
            if m is mesh:
                return k
        raise ValueError("a served stage must be on one of the service's request meshes")

    def launch(self, cfg, layer_src: Callable[[int], object], cache_dir) -> None:
        """Uploads every served layer (routed experts from the server cache, ``tools/fill_pmoe_cache.py``; router,
        bias and shared expert from ``layer_src(i)``) and launches the op."""
        added = [k for k in LAUNCH_ENV if k not in os.environ]
        os.environ.update({k: LAUNCH_ENV[k] for k in added})
        try:
            self._launch(cfg, layer_src, cache_dir)
        finally:
            for k in added:
                del os.environ[k]

    def _launch(self, cfg, layer_src, cache_dir) -> None:
        import time

        from loguru import logger

        E, D, I = cfg.n_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size
        layers = {}
        t0 = time.perf_counter()
        for i in self.layer_ids:
            src = layer_src(i)
            sh = "mlp.shared_experts"
            layers[i] = build_layer(
                self.moe_mesh,
                src["mlp.gate.weight"].t(),
                src["mlp.gate.e_score_correction_bias"],
                None,
                (
                    src[f"{sh}.gate_proj.weight"].t(),
                    src[f"{sh}.up_proj.weight"].t(),
                    src[f"{sh}.down_proj.weight"].t(),
                ),
                E,
                routed=load_routed(self.moe_mesh, cache_dir, i, E, D, I),
            )
            used = ttnn.get_memory_view(self.moe_mesh, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank * 12 / 1e9
            logger.info(f"MoE server: layer {i} up ({time.perf_counter() - t0:.0f} s), DRAM {used:.2f} GB / chip")
        self.server = GLM53PersistentMoE(
            self.moe_mesh,
            self.request_meshes,
            layers,
            top_k=cfg.num_experts_per_tok,
            routed_scaling_factor=cfg.routed_scaling_factor,
            swiglu_limit=cfg.swiglu_limit,
            rows=self.rows,
            single_senders=[False] * len(self.request_meshes),
            num_links=SERVICE_LINKS,
        )
        logger.info(f"MoE server: {len(layers)} layers launched in {time.perf_counter() - t0:.0f} s")

    def request(self, requester: int, layer: int, m: ttnn.Tensor, prefetch=None) -> ttnn.Tensor:
        assert self.server is not None, "MoEService.launch before the first request"
        return self.server.request(requester, layer, tensor=m, prefetch=prefetch)

    def stop(self) -> None:
        if self.server is not None:
            self.server.stop()


class ServedMoE:
    """A decoder layer's MoE on the :class:`MoEService`: ``decode_row(m)`` -> the whole MoE output (already summed
    over the server's chips), in ``m``'s spec; ``decode_rows(m)`` the same for a verify step's block of the service's
    ``rows`` rows."""

    served = True
    single_op = True

    def __init__(self, service: MoEService, requester: int, layer: int):
        self.service, self.requester, self.layer = service, requester, layer
        self.prefetch = None  # the next layer's attention weights to bring into L1 meanwhile (link_prefetch)

    def decode_row(self, m: ttnn.Tensor) -> ttnn.Tensor:
        return self.service.request(self.requester, self.layer, m)

    def decode_rows(self, m: ttnn.Tensor) -> ttnn.Tensor:
        """``m`` the normed rows ``[1, 1, T, D]`` in ``[T, 32]`` tiles."""
        assert m.shape[-2] == self.service.rows, f"{m.shape[-2]} rows to a server of {self.service.rows}-row blocks"
        return self.service.request(self.requester, self.layer, m, self.prefetch)


# GLM53_PMOE_PREFETCH=0: every attention reads its projections from DRAM. Default: on for steps of up to 2 tokens (an
# 8-token step's attention leaves no L1 for the slots).
PREFETCH = os.environ.get("GLM53_PMOE_PREFETCH", "")


def link_prefetch(layers: Sequence) -> int:
    """``layers``: a stage's decoder layers in the order every verify step runs them. Each one that follows a served
    MoE gets its attention weights from L1, brought in from DRAM while that MoE runs on the server
    (:meth:`~.attention.GLM53MLADecode.init_prefetch`). Returns how many."""
    n = 0
    for prev, nxt in zip(layers, layers[1:]):
        if not getattr(prev.mlp, "served", False) or not nxt.attn.verify:
            continue
        if PREFETCH == "0" or (PREFETCH == "" and prev.mlp.service.rows > 2):
            continue
        nxt.attn.init_prefetch()
        prev.mlp.prefetch = nxt.attn.prefetch_args
        n += 1
    return n
