# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1-Flash decode model: V4's traced TP pipeline around V4.1 layers.

The deployment is TP4 across ``DEEPSEEK_V4_NUM_STAGES`` stages (default 8: a 32-chip mesh opened
as ``(8, 4)``). Each stage is a 1x4 submesh; with the profile's pipeline group size of 1 it owns
one contiguous run of layers.
What V4 already does is reused: the H2D packet, on-device RoPE, D2D sockets, trace variants, the
replay thread and the DRISC prefetch rings. This file only replaces the parts V4.1 changed.

* Several sessions stay resident. Each owns a slot of every sliding ring and compressor window and a
  row of every compressed-KV page table, over block pools all sessions share. The packet
  ``[token | ring row | pos | slot | slot's ring base | slot's window base]`` names the step's slot,
  so switching sessions is free: no device work and no wait for the steps in flight.

* Layers exchange ``(streams [B, 1, hc, D], pre_mix [B, 1, 1, hc])``. The first ``pre_mix`` is the
  one-hot ``[1, 0, 0, 0]``; the last one collapses the streams (there is no ``hc_head``).
* Engram layers (1 and 14) take their rows on a per-rank H2D socket. The host writes them in
  :meth:`_write_packet`, before the step that receives them.
* A compressed group shares a tiled ``[ring | selected]`` buffer (``sel_tile``); stages with an
  index source of the group also keep ``sel_kv``, ``comp_kv`` and ``idx_key_cache``. A pipeline
  edge sends ``sel_tile`` of each group the two stages share and, when a stage without the
  group's kv source selects from it, the one compressed-KV row and index key the source wrote
  this step -- not the whole caches, which grow with the context.
* Past ``candidate_topk_blocks * candidate_block_size`` entries the select is two-level (see
  :mod:`.decode.attention`), a variant of its own. The candidate source's blocks and pool count
  cross the edges of its group, and the first consumer on each stage builds that stage's pool.
* Whether an index source splits its keys over the TP ranks is a variant too: a split select only wins
  past ~45k keys (~31k for the candidate source), so a step before that runs the unsplit trace even when
  ``max_seq`` would take the layer past it (:meth:`DeepSeekV41Model._split_layers`).
* With ``image_rows``, every variant has an image twin, in which the learned routers rank image-span tokens
  with ``bias_vl``. A step's tokens choose it when the step is posted (:meth:`DeepSeekV41Model.replay_traced`),
  so the text trace, the one generation runs, carries no image mask and no per-layer bias gather.
  With ``vision_stage`` too, the model opens the :class:`~.vision.ImageSockets` (``image_sockets``) a vision tower
  on that stage and an :class:`~.vision.EmbeddingRowWriter` take their traced transfers on, beside the Engram
  sockets and before any ring, so they sit clear of what a prefill replay overwrites.

Prefill (:meth:`DeepSeekV41Model.build_prefill`) builds a
:class:`~.prefill.model.DeepSeekV41PrefillModel` on the decode stages, sharing the routed experts,
embedding, ``lm_head`` and Engram lookup, and :meth:`DeepSeekV41Model.commit_prefill_state` writes
its per-layer state into the decode caches. The prefill stages are the decode stages, so give the
decode model a contiguous ``layer_submesh_ids`` (e.g. ``plan_layer_placement(n, stages, 1)``).
"""

from __future__ import annotations

import collections
import math
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch
import ttnn
from loguru import logger
from tqdm import tqdm

from models.experimental.deepseek_v4_flash.demo.overhead import OVERHEAD
from models.experimental.deepseek_v41_flash.tt.config import (
    decoder_layer_weights,
    dequantized,
    expert_provider,
    load_vision_config,
    pipeline_stage_count,
)
from models.experimental.deepseek_v41_flash.tt.decode.attention import (
    _SELECT_KV_RATE,
    CANDIDATE_SOURCE_KEY_SPLIT_CROSSOVER_KEYS,
    DENSE_SELECT,
    fused_qkv_step,
    KEY_SPLIT_CROSSOVER_KEYS,
    DeepSeekV41LayerCache,
    _rows_on_one_core,
    candidate_buffers,
    key_split_layers,
    uses_candidate_pool,
)
from models.experimental.deepseek_v41_flash.tt.decode.decode_prefetch import SHARED_RING_PAGES, make_prefetch_buffers
from models.experimental.deepseek_v41_flash.tt.decode.decoder_layer import (
    _gain_block,
    DeepSeekV41DecoderLayer,
    DeepSeekV41PersistentMoeDecoderLayer,
)
from models.experimental.deepseek_v41_flash.tt.decode.engram import open_rows_sockets, rows_page_bytes
from models.experimental.deepseek_v41_flash.tt.config import DRAFTER
from models.experimental.deepseek_v41_flash.tt.decode.dfly2 import DFLY2_TARGET_LAYERS, DeepSeekV41DFly2
from models.experimental.deepseek_v41_flash.tt.decode.dspark import (
    DSPARK_BLOCK,
    DSPARK_SERVER_MOE,
    DeepSeekV41DSpark,
    host_to_device,
)
from models.experimental.deepseek_v41_flash.tt.decode.moe import DeepSeekV41PreloadedExperts
from models.experimental.deepseek_v41_flash.tt.decode.step_context import StepContextBuilder, rope_table, term
from models.experimental.deepseek_v41_flash.tt.decode import persistent_moe as pmoe
from models.experimental.deepseek_v41_flash.tt.prefill.persistent_moe import PersistentPrefillMoE
from models.experimental.deepseek_v41_flash.tt import host_rs
from models.experimental.deepseek_v41_flash.tt.engram_lookup import (
    ENGRAM_RAM_MARGIN,
    STAGE_DIR,
    EngramHostLookup,
    engram_ram_needed,
    engram_table_nbytes,
    load_engram_table,
    stage_engram_tables,
    staged_copy,
    staged_packed_copy,
)
from models.experimental.deepseek_v41_flash.tt.lm_head import DeepSeekV41DeviceSampler, DeepSeekV41LMHead
from models.experimental.deepseek_v41_flash.tt.prefill.model import DeepSeekV41PrefillModel
from models.experimental.deepseek_v41_flash.tt.vision import (
    ImageSockets,
    extend_embedding,
    image_mask,
    open_image_sockets,
)
from models.experimental.deepseek_v4_flash.tt import common as v4_common
from models.experimental.deepseek_v4_flash.tt.common import (
    CCL_TOPOLOGY,
    _MASK_NEG,
    _profile,
    _region,
    _trace_capture_guard,
    _traced_decode_enabled,
    width_sharded_l1_config,
)
from models.experimental.deepseek_v4_flash.tt.decode.attention import (
    CSA_INDEX_BLOCK_SIZE,
    _index_key_pool,
    _one_row_per_user,
    _update_cache_at,
    make_rope_table,
)
from models.experimental.deepseek_v4_flash.tt.decode.hyperconnection import _HC_COLLAPSE_CORES
from models.experimental.deepseek_v4_flash.tt.decode.paged_cache import (
    ZERO_BLOCK,
    PagedCacheFull,
    PagedGroup,
    PagedKVManager,
    plan_pool_blocks,
)
from models.experimental.deepseek_v4_flash.tt.embedding import DeepSeekV4Embedding
from models.experimental.deepseek_v4_flash.tt.layers import DeepSeekV4RMSNorm
from models.experimental.deepseek_v4_flash.tt.model import (
    DeepSeekV4Model,
    _OUT_SOCKET_CORE,
    _PKT_SOCKET_CORE,
    plan_layer_placement,
)
from models.experimental.deepseek_v4_flash.tt.prefill.attention import ALIGNMENT, PrefillAttentionState
from models.experimental.deepseek_v4_flash.tt.system_config import load_system_config, set_active_system_config
from models.experimental.deepseek_v4_flash.tt.weight_cache import WeightCache, _as_cache
from models.experimental.deepseek_v4_flash.tt.weight_loader import DeepseekV4WeightLoader

# Host RAM kept free above the Engram tables, matching the decoder-layer test.
_ROW_NAMES = ("new_kv_row", "new_key_row")
_CANDIDATE_NAMES = ("cand_blocks", "pool_count")
# Rows of a session slot in the shared compressor windows: one tile, so a slot starts on a tile row.
_WIN_SLOT_ROWS = ttnn.TILE_SIZE
# Width of a spec fixup's rejected ring rows (one tile, more than a round's drafts).
_FIX_ROWS = ttnn.TILE_SIZE
# One spec_ring_fixup program restores and snapshots every ring of a stage (else ~5 eltwise ops per layer).
_FUSED_FIXUP = os.environ.get("DEEPSEEK_V41_FUSED_FIXUP", "1") == "1"
# The fused fixup's info row: span start, span rows, then _FIX_ROWS rejected rows (-1 padded), to a 64 B multiple.
_FIX_INFO_W = 48
# Tokens past the current position a session's blocks are grown for (when the pool can spare them), so
# the device page tables are rewritten every 16 ratio-1 blocks instead of on every block.
_GROW_AHEAD_TOKENS = 16 * CSA_INDEX_BLOCK_SIZE
# A one-user step builds its token, positions, SDPA bounds and RoPE rows with one ``decode_step_context`` program
# (RoPE from per-stage Q28 angle-sum tables) instead of ~70 one-tile ops. ``DEEPSEEK_V41_FUSED_STEP_CONTEXT=0``: the
# op chain. The tables cover at least the model's 1M-token context.
FUSED_STEP_CONTEXT = os.environ.get("DEEPSEEK_V41_FUSED_STEP_CONTEXT", "1") not in ("0", "", "false", "False")
_ROPE_TABLE_MIN_POSITIONS = 1 << 20


def _host_mem_available() -> int:
    """Bytes of host RAM ``MemAvailable`` currently reports."""
    with open("/proc/meminfo") as meminfo:
        return next(int(line.split()[1]) * 1024 for line in meminfo if line.startswith("MemAvailable:"))


# Row width of the logits pages a decode step sends the drafter: the base model's D2H staging width, whose
# untilize fits beside the prefetcher rings; it divides the 129280-wide vocab.
_LOGIT_PAGE = 2020


def _device_zeros(shape, device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) -> ttnn.Tensor:
    """An all-zero DRAM tensor. ``from_torch`` takes fp32 for bf16 and int32 for the integer dtypes."""
    host_dtype = {ttnn.bfloat16: torch.float32, ttnn.float32: torch.float32, ttnn.int32: torch.int32}[dtype]
    return ttnn.from_torch(
        torch.zeros(shape, dtype=host_dtype),
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _replica_rows(tensor: ttnn.Tensor) -> torch.Tensor:
    """A replicated device ``tensor`` read back from its first chip, leading dims folded: ``[rows, width]``."""
    host = ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])
    return host.reshape(-1, host.shape[-1])


@dataclass(eq=False)
class SessionSnapshot:
    """One session's decode state in host memory, from :meth:`DeepSeekV41Model.export_session`.

    ``rings``: layer -> its ring slot ``[sliding_window, head_dim]``. ``windows``: ratio > 1 kv source -> its
    compressor window slot ``(kv, gate)``, ``[_WIN_SLOT_ROWS, head_dim]`` each (the whole ``[ratio, head_dim]``
    windows with one session). ``entries``: kv source -> its first ``pos // ratio`` compressed entries
    ``[n, head_dim]`` and index keys ``[n, index_head_dim]``. ``engram``: the compressed-token history ``[1, pos]``.
    """

    pos: int
    rings: dict[int, torch.Tensor]
    windows: dict[int, tuple[torch.Tensor, torch.Tensor]]
    entries: dict[int, tuple[torch.Tensor, torch.Tensor]]
    engram: Optional[torch.Tensor]
    dspark_rings: Optional[list[torch.Tensor]] = None

    @property
    def nbytes(self) -> int:
        """Host RAM the snapshot holds (the server's host tier counts it against ``--host-cache-gb``)."""
        tensors = [*self.rings.values()]
        tensors += [t for pair in (*self.windows.values(), *self.entries.values()) for t in pair]
        if self.engram is not None:
            tensors.append(self.engram)
        if self.dspark_rings is not None:
            tensors.extend(self.dspark_rings)
        return sum(t.numel() * t.element_size() for t in tensors)


@dataclass(eq=False)
class DeviceParkedSnapshot:
    """One session's slot-local state plus detached page-table rows, while its KV cache blocks remain in device RAM."""

    pos: int
    rings: dict[int, torch.Tensor]
    windows: dict[int, tuple[torch.Tensor, torch.Tensor]]
    rows: dict[str, list[int]]
    engram: Optional[torch.Tensor]
    dspark_rings: Optional[list[torch.Tensor]] = None

    @property
    def nbytes(self) -> int:
        """Host RAM the snapshot holds: its slot-local state (its KV blocks stay in device RAM)."""
        tensors = [*self.rings.values()]
        tensors += [t for pair in (*self.windows.values(),) for t in pair]
        if self.engram is not None:
            tensors.append(self.engram)
        if self.dspark_rings is not None:
            tensors.extend(self.dspark_rings)
        return sum(t.numel() * t.element_size() for t in tensors)


def _l1_report(device) -> str:
    """The stage's persistent L1: bytes allocated per bank, the number of buffers, and the lowest address any of them
    starts at -- where every program's statically allocated circular buffers have to end."""
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    blocks = [(int(b["address"]), int(b["size"])) for b in view.block_table if b["allocated"] == "yes"]
    lowest = min((a for a, _ in blocks), default=None)
    return (
        f"L1 {view.total_bytes_allocated_per_bank / 1024:.1f} KiB allocated per bank in {len(blocks)} buffers, "
        f"lowest at {lowest}"
    )


# The block verify's Engram lookup: before the dispatch (1), or on the feed thread after the packet (0).
ENGRAM_BEFORE_DISPATCH = os.environ.get("DEEPSEEK_V41_VERIFY_ENGRAM_EARLY", "1") not in ("0", "", "false", "False")

# Also capture KV-only block traces (layers 0 .. last kv source, no head, no drafter taps) for prompt replay of
# positions older than the last sliding window (decode_verify_block(kv_only=True)). DEEPSEEK_V41_KV_ONLY_BLOCKS=0: off.
KV_ONLY_BLOCKS = os.environ.get("DEEPSEEK_V41_KV_ONLY_BLOCKS", "1") not in ("0", "", "false", "False")


# Once a model's traces are captured, leave a mixed persistent MoE's default request rows alone
# (DEEPSEEK_V41_FREEZE_SERVER_ROWS=0 switches them per step again, as before several instances shared the server).
_FREEZE_SERVER_ROWS = os.environ.get("DEEPSEEK_V41_FREEZE_SERVER_ROWS", "1") not in ("0", "", "false", "False")


def load_engram_tables(loader, layer_ids) -> dict:
    """Map each Engram layer's n-gram table once: ``{layer_id: (weight, scale)}``.

    The tensors are read-only. Several model instances pass this same dict to
    :meth:`DeepSeekV41Model.prepare_static_decode` (``engram_tables=``) so each keeps its own session histories
    while every lookup reads the one mapping (~203 GB) instead of mapping a copy per instance.
    """
    ids = list(layer_ids)
    if not ids:
        return {}
    total = sum(engram_table_nbytes(loader, i) for i in ids)
    staged = all(
        staged_packed_copy(loader, i)
        or staged_copy(loader.shard_of(f"layers.{i}.engram.embed.weight", translate=False))
        for i in ids
    )
    source = f"mapped from {STAGE_DIR}" if staged else "read from the checkpoint"
    t0 = time.perf_counter()
    # Drawn on a terminal only (disable=None); a log file gets the summary line below.
    with tqdm(
        total=total, unit="B", unit_scale=True, desc=f"Engram tables {ids}", mininterval=0.5, disable=None
    ) as bar:
        lock = threading.Lock()

        def advance(n: int) -> None:  # the table readers are 16 threads
            with lock:
                bar.update(n)

        tables = {}
        for layer_idx in ids:
            bar.set_postfix_str(f"layer {layer_idx}")
            tables[layer_idx] = load_engram_table(loader, layer_idx, progress=advance)
    seconds = time.perf_counter() - t0
    logger.info(
        f"Engram tables of layers {ids} {source}: {total / 1e9:.0f} GB in {seconds:.0f}s "
        f"({total / 1e9 / max(seconds, 1e-9):.1f} GB/s)"
    )
    return tables


class DeepSeekV41Model(DeepSeekV4Model):
    """V4.1 decode stack on V4's traced pipeline.

    ``tp_size`` defaults to 4 and ``num_stages`` to :func:`pipeline_stage_count`
    (``DEEPSEEK_V4_NUM_STAGES``, default 8), so a 32-chip mesh runs one 1x4 stage per row.
    ``use_submeshes`` stays on: traced decode sends the packet and the residual over sockets.
    ``weight_dtype`` is the attention and routed-expert dtype (bfloat4_b in the demo); the shared
    expert stays bfloat8_b and the Engram, norms and hyper-connections stay at their own defaults.
    ``layer_submesh_ids`` (one non-decreasing stage index per built layer) overrides V4's even
    :func:`plan_layer_placement`, e.g. with the prefill placement when a prefill model shares the stages.

    ``prefill_layer_submesh_ids`` (opt-in; one non-decreasing stage index per layer of a KV-only prefill, i.e.
    layers ``0 .. max(kv_source_layer_ids)``) places :meth:`build_prefill`'s ``kv_only`` model on stages of its own
    instead of the decode layers' ones, e.g. ``plan_layer_placement(21, 8, 1)`` to spread layers 0-20 over all eight
    stages. A layer whose prefill stage is not its decode stage gets a second copy of its routed experts on the
    prefill stage (built with the decode ones, same dtype and layout), and an Engram layer its own rows sockets there
    (opened with decode's, before the rings); the prefill state then moves between the stages through the host
    (:meth:`commit_prefill_state`, :meth:`seed_prefill`). ``None`` (the default) keeps every prefill layer on its
    decode layer's stage.

    ``num_prefetch_pages`` is the shared decode ring's depth, :data:`~.decode.decode_prefetch.SHARED_RING_PAGES` by
    default rather than the system profile's (V4's) depth.

    ``verify_rows > 1`` builds every layer for DSpark's parallel verify (:meth:`decode_verify`), one step
    over ``verify_rows`` consecutive positions.

    ``balance_dram_banks`` (on by default) builds the routed experts with K-split gate_up shards that cover every
    DRAM bank (see :class:`~.decode.moe.DeepSeekV41PreloadedExperts`); the decode and prefill expert ops both read
    that layout.

    ``persistent_moe`` runs every layer's MoE on one persistent TP12 ``fused_experts`` launch
    (:class:`~.decode.persistent_moe.PersistentMoE`, :attr:`moe_server`) on the 3x4 submesh at row 5 of the 8x4
    Galaxy, and everything else -- embedding, every layer's Engram, attention, hyper-connections and norms, the
    final norm and ``lm_head`` -- on one TP4 stage, the 1x4 submesh at row 4 right above it (unless ``submeshes``
    gives that stage), which is the server's only requester. Each layer's FFN step is one
    ``persistent_moe_request`` in the stage's trace (:class:`~.decode.decoder_layer.DeepSeekV41PersistentMoeDecoderLayer`).
    The layers must all be on that one stage (``num_stages=1``). Steps are one decode row, or with ``verify_rows=4``
    DSpark's 4-row verify blocks (:meth:`decode_verify_block`, the drafter on row 3); no image tokens or vision.
    :meth:`build_prefill` builds an eager prefill model on the stage whose MoE runs on the persistent TP12 prefill MoE
    (:class:`~.prefill.persistent_moe.PersistentPrefillMoE`, over the server's own blocks), stopping the decode server
    for each prompt (no traced prefill). :meth:`shutdown` stops the server's kernels, which must happen before the mesh
    closes.

    ``moe_server`` (implies ``persistent_moe``) shares an already launched server among several models instead: this
    model is its requester ``moe_requester``, on that requester's mesh unless ``submeshes`` gives it, and the server
    must serve layers ``0 .. num_layers - 1``. The server takes its requesters in any order (each model steps on its
    own), and :meth:`shutdown` leaves it running: whoever launched it stops it once every model is done
    (:func:`~.decode.persistent_moe.launch_instances_server` launches one for several instances).

    ``drafter_on_stage`` puts the DSpark drafter (:meth:`prepare_spec_decode`) on the model's own stage instead of a
    row of its own, so a model on one mesh row is a whole instance: the decode and verify steps write their taps into
    the drafter's rings inside their own traces (no D2D link, no drafter-side receive traces), the drafter reads its
    weights from DRAM (no prefetcher rings of its own beside the stage's), shares the stage's ``lm_head`` and sends its
    block FFNs to ``moe_server`` as this model's own requester (its requests and the stage's never overlap: a draft
    follows the verify whose output the host has read). It drafts greedily only (no on-row routed experts).

    Do not call :meth:`DeepSeekV4Model.__init__`. It builds V4 layers, reads ``compress_rates`` and
    ``mlp_layer_types``, and constructs ``hc_head``, none of which exist on this checkpoint.
    """

    make_prefetch_buffers = staticmethod(make_prefetch_buffers)

    def __init__(
        self,
        config,
        loader: DeepseekV4WeightLoader,
        full_device: ttnn.MeshDevice,
        cache: Optional[WeightCache] = None,
        cache_dir: Optional[str] = None,
        weight_dtype: Optional[ttnn.DataType] = None,
        max_layers: Optional[int] = None,
        use_submeshes: bool = True,
        require_cache: bool = False,
        pipeline_group_size: Optional[int] = None,
        num_prefetch_pages: Optional[int] = None,
        system_config=None,
        tp_size: int = 4,
        num_stages: Optional[int] = None,
        submeshes: Optional[Sequence[ttnn.MeshDevice]] = None,
        use_prefetcher: Optional[bool] = None,
        layer_submesh_ids: Optional[Sequence[int]] = None,
        image_rows: int = 0,
        vision_stage: Optional[int] = None,
        verify_rows: int = 1,
        balance_dram_banks: bool = True,
        prefill_layer_submesh_ids: Optional[Sequence[int]] = None,
        persistent_moe: bool = False,
        moe_server: Optional[pmoe.PersistentMoE] = None,
        moe_requester: int = 0,
        drafter_on_stage: bool = False,
        batch_block: bool = False,
    ):
        self.config = config
        if DRAFTER == "dfly2" and (persistent_moe or moe_server is not None):
            # DFly2 reads the target's caches in place: it can only draft on the stage holding them.
            drafter_on_stage = True
        self.drafter_on_stage = drafter_on_stage
        # The verify_rows-row block steps are B=2 or B=4 batch steps: row j one token of its own session
        # (decode_batch_block).
        self.batch_block = batch_block
        if batch_block and (not (persistent_moe or moe_server is not None) or verify_rows not in (2, 4)):
            raise ValueError(
                "batch_block steps 2 or 4 sessions as one block on the persistent stage: persistent_moe, "
                f"verify_rows 2 or 4 (got {verify_rows})"
            )
        if drafter_on_stage and not (persistent_moe or moe_server is not None):
            raise ValueError("drafter_on_stage sends the drafter's FFNs to the persistent MoE: needs persistent_moe")
        if moe_server is not None:
            persistent_moe = True
        self.persistent_moe = persistent_moe
        self.moe_server: Optional[pmoe.PersistentMoE] = moe_server
        self.moe_requester = moe_requester
        self._owns_moe_server = moe_server is None
        self._server_moes: dict = {}  # layer -> its TP12 block on the server (_launch_moe_server)
        self._prefill_moe: Optional[PersistentPrefillMoE] = None  # build_prefill under persistent_moe
        self.moe_mesh: Optional[ttnn.MeshDevice] = None if moe_server is None else moe_server.moe_mesh
        if persistent_moe:
            if tuple(full_device.shape) != pmoe.GALAXY_MESH:
                raise ValueError(f"persistent_moe needs the {pmoe.GALAXY_MESH} mesh, got {tuple(full_device.shape)}")
            if tp_size != 4:
                raise ValueError(f"persistent_moe runs everything but the MoE at TP4, got TP{tp_size}")
            if num_stages is None:
                num_stages = 1
            if num_stages != 1:
                raise ValueError(
                    f"persistent_moe serves one requester stage (its requests go in strict turn), got {num_stages}"
                )
            unsupported = {
                # A verify block runs every layer as (verify_rows, 32)-tiled block ops (decode_verify); a B=2 batch
                # step (batch_block) is a 2-row one.
                "verify_rows other than 1 or 4 (or 2 with batch_block)": verify_rows
                not in ((1, 2, 4) if batch_block else (1, 4)),
                # The one stage holds the embedding table, so an image tower goes there too (vision_stage 0).
                "vision_stage other than 0": vision_stage not in (None, 0),
                "prefill_layer_submesh_ids": prefill_layer_submesh_ids is not None,
            }
            if any(unsupported.values()):
                raise NotImplementedError(
                    f"persistent_moe decodes on one stage; unsupported: {[k for k, v in unsupported.items() if v]}"
                )
            if submeshes is None and moe_server is not None:
                submeshes = [moe_server.request_meshes[moe_requester]]
            elif submeshes is None:
                submeshes = [
                    full_device.create_submesh(ttnn.MeshShape(1, tp_size), ttnn.MeshCoordinate(pmoe.REQUESTER_ROW, 0))
                ]
            if moe_server is None:
                self.moe_mesh = full_device.create_submesh(
                    ttnn.MeshShape(*pmoe.MOE_MESH_SHAPE), ttnn.MeshCoordinate(*pmoe.MOE_MESH_OFFSET)
                )
        self.image_rows = image_rows
        self.verify_rows = verify_rows
        # The persistent stage's verify: one traced step of every layer's block ops (_block_verify_stage).
        self._block_verify = persistent_moe and verify_rows > 1
        # The KV-only block traces are captured (decode_verify_block(kv_only=True)).
        self.kv_only_blocks = False
        self.balance_dram_banks = balance_dram_banks
        self.loader = loader
        self.device = full_device
        if tp_size < 1:
            raise ValueError(f"tp_size must be >= 1, got {tp_size}")
        if not use_submeshes:
            raise NotImplementedError("V4.1 traced decode runs on 1xTP submeshes")
        if full_device.get_num_devices() % tp_size:
            raise ValueError(
                f"mesh device count {full_device.get_num_devices()} must be divisible by tp_size {tp_size}"
            )
        self.tp_size = tp_size
        if system_config is None:
            system_config = load_system_config(mesh_device=full_device).log()
        self.system_config = system_config
        set_active_system_config(system_config)

        self.weight_dtype = weight_dtype if weight_dtype is not None else system_config.decode.ttnn_weight_dtype
        weight_dtype = self.weight_dtype
        self.use_prefetcher = True if use_prefetcher is None else bool(use_prefetcher)
        if num_prefetch_pages is None:
            num_prefetch_pages = SHARED_RING_PAGES
        self._prefetch_buffers_by_device: dict[int, tuple] = {}
        self._gcb_headroom: dict[int, ttnn.Tensor] = {}
        self._prefetch_released = False
        self._released_pipes: list = []
        self._evicted_l1: list = []
        self._l1_holders: list = []
        self._pre_release = None
        self._resident_snapshot: list = []
        if cache is None and cache_dir is not None:
            cache = WeightCache(cache_dir)
        cache = _as_cache(cache)
        if require_cache:
            if not cache.path:
                raise ValueError("require_cache=True needs a populated cache; pass cache= or cache_dir=")
            cache = cache.require(True)
        self.cache = cache

        self.use_submeshes = True
        self.mesh_devices = full_device.get_num_devices()
        pipeline_devices = system_config.pipeline.resolve_num_devices(self.mesh_devices)
        if num_stages is None:
            num_stages = pipeline_stage_count()
        if num_stages < 1 or num_stages * tp_size > pipeline_devices:
            raise ValueError(
                f"num_stages={num_stages} x TP{tp_size} does not fit the {pipeline_devices} pipeline devices"
            )
        pipeline_devices = num_stages * tp_size
        self.pipeline_devices = pipeline_devices
        self.num_submeshes = pipeline_devices // tp_size

        n = config.num_hidden_layers if max_layers is None else min(max_layers, config.num_hidden_layers)
        self.num_layers = n
        self._kv_source_of = {
            li: max(s for s in config.kv_source_layer_ids if s <= li) for li in range(n) if config.compress_ratios[li]
        }
        if pipeline_group_size is None:
            pipeline_group_size = max(0, system_config.pipeline.group_size)
        if layer_submesh_ids is None:
            self.layer_submesh_ids = plan_layer_placement(self.num_layers, self.num_submeshes, pipeline_group_size)
        else:
            self.layer_submesh_ids = list(layer_submesh_ids)
            if len(self.layer_submesh_ids) != n:
                raise ValueError(f"got {len(self.layer_submesh_ids)} layer placements for {n} layers")
            if self.layer_submesh_ids != sorted(self.layer_submesh_ids) or not all(
                0 <= s < self.num_submeshes for s in self.layer_submesh_ids
            ):
                raise ValueError(
                    f"layer placement {self.layer_submesh_ids} must be non-decreasing stage indices below "
                    f"{self.num_submeshes}"
                )
        self.pipeline_submesh_ids = list(dict.fromkeys(self.layer_submesh_ids))
        self.pipeline_stages = len(self.pipeline_submesh_ids)
        self.pipeline_edges = list(
            dict.fromkeys(
                (self.layer_submesh_ids[li - 1], self.layer_submesh_ids[li])
                for li in range(1, self.num_layers)
                if self.layer_submesh_ids[li - 1] != self.layer_submesh_ids[li]
            )
        )
        idle = self.mesh_devices - self.pipeline_devices
        logger.info(
            f"Using submeshes: {self.num_submeshes} x TP{tp_size} over {self.pipeline_devices} of "
            f"{self.mesh_devices} chips"
            f"{f' ({idle} left idle)' if idle else ''} (pipeline group size "
            f"{pipeline_group_size or self.num_submeshes}, {self.pipeline_stages} populated)"
        )
        if submeshes is not None:
            if len(submeshes) != self.num_submeshes:
                raise ValueError(f"got {len(submeshes)} submeshes for {self.num_submeshes} pipeline stages")
            self.submeshes = list(submeshes)
        else:
            full_device.reshape(ttnn.MeshShape(self.mesh_devices // tp_size, tp_size))
            self.submeshes = [
                full_device.create_submesh(ttnn.MeshShape(1, tp_size), ttnn.MeshCoordinate(i, 0))
                for i in range(self.num_submeshes)
            ]
        self.first_device = self.submeshes[0]
        self.last_device = self.submeshes[-1]
        self.submesh_socket_pairs = {
            (src, dst): self._create_socket_pair(self.submeshes[src], self.submeshes[dst])
            for src, dst in self.pipeline_edges
        }
        self._stage_by_ids = {tuple(sm.get_device_ids()): idx for idx, sm in enumerate(self.submeshes)}
        self._migration_sockets: dict[tuple[int, int], tuple] = {}
        # V4.1 has 40 layers, so an 8-stage mesh has no idle row left for a DSpark tap.
        self.mtp_submesh = None
        self._mtp_sender = None
        self._mtp_receiver = None
        self._mtp_pack = None
        self._mtp_hiddens = None

        if persistent_moe and moe_server is None:
            self._launch_moe_server(n)

        self._stage_and_require_engram_ram()
        # A verify block's rows outnumber a socket's pages, so decode_verify writes them from a second thread.
        engram_sockets = {
            li: open_rows_sockets(self.submeshes[self.layer_submesh_ids[li]], rows_page_bytes(config, tp_size))
            for li in config.engram_layer_ids
            if li < n
        }
        # The KV-only prefill's own placement, when given (see the class docstring): the layers it moves off their
        # decode stage, and the rows sockets of the Engram layers among them.
        self.prefill_layer_submesh_ids: Optional[list[int]] = None
        self._prefill_engram_sockets: dict[int, list] = {}
        prefill_experts_of: dict[int, list[int]] = {}  # prefill stage -> layers whose expert copy it builds
        if prefill_layer_submesh_ids is not None:
            kv_layers = max(i for i in config.kv_source_layer_ids if i < n) + 1
            placement = list(prefill_layer_submesh_ids)
            if len(placement) != kv_layers:
                raise ValueError(
                    f"got {len(placement)} prefill layer placements for the {kv_layers} layers of a KV-only prefill"
                )
            if placement != sorted(placement) or not all(0 <= s < self.num_submeshes for s in placement):
                raise ValueError(
                    f"prefill layer placement {placement} must be non-decreasing stage indices below "
                    f"{self.num_submeshes}"
                )
            self.prefill_layer_submesh_ids = placement
            for li in range(kv_layers):
                if placement[li] != self.layer_submesh_ids[li]:
                    prefill_experts_of.setdefault(placement[li], []).append(li)
            rows_stages = {self.layer_submesh_ids[li] for li in engram_sockets}
            for li in sorted(i for i in engram_sockets if i < kv_layers):
                stage = placement[li]
                if stage == self.layer_submesh_ids[li]:
                    continue
                if stage in rows_stages:
                    raise NotImplementedError(
                        f"Engram layer {li}'s prefill stage {stage} already holds an Engram layer's rows sockets"
                    )
                rows_stages.add(stage)
                self._prefill_engram_sockets[li] = open_rows_sockets(self.submeshes[stage], rows_page_bytes(config))
        if self.pipeline_stages > 1 and ttnn.get_fabric_config() != ttnn.FabricConfig.DISABLED:
            self._init_migration_sockets(n)
        self.image_sockets: Optional[ImageSockets] = None
        if vision_stage is not None:
            if not image_rows:
                raise ValueError("a vision stage writes image rows: pass image_rows too")
            if not 0 <= vision_stage < self.num_submeshes:
                raise ValueError(f"vision stage {vision_stage} is past the {self.num_submeshes} pipeline stages")
            # The row writes ride on stage 0's Engram rows sockets (written only between steps), so the table's stage,
            # whose L1 decode fills, takes no new FIFO; stage 0 opens its own only if no Engram layer is there.
            table_sockets = next(
                (sockets for li, sockets in engram_sockets.items() if self.layer_submesh_ids[li] == 0),
                None,
            )
            if table_sockets is None:
                table_sockets = open_rows_sockets(self.first_device, rows_page_bytes(config, tp_size))
            self.image_sockets = open_image_sockets(
                load_vision_config(loader.snapshot_dir), self.submeshes[vision_stage], table_sockets
            )
        self.embed_tokens = DeepSeekV4Embedding(loader, self.first_device, cache=cache)
        if image_rows:
            # Image spans embed as ids past the vocabulary (see :mod:`.vision`), rows filled by
            # :func:`.vision.write_embedding_rows`. Prefill and decode read the one table.
            self.embed_tokens.embedding_weight = extend_embedding(
                self.embed_tokens.embedding_weight, image_rows, config.vocab_size
            )
        self.layer_devices: list[ttnn.MeshDevice] = [self.submeshes[s] for s in self.layer_submesh_ids[:n]]

        self.layers: list[DeepSeekV41DecoderLayer] = [None] * n
        # Layer -> the copy of its routed experts on its prefill stage (prefill_layer_submesh_ids only).
        self._prefill_experts: dict[int, DeepSeekV41PreloadedExperts] = {}

        def build_stage(layer_ids: list[int], prefill_layer_ids: list[int]) -> None:
            for li in layer_ids:
                current_device = self.layer_devices[li]
                logger.debug(f"Layer {li} is on device {self.layer_submesh_ids[li]}")
                start = time.perf_counter()
                who = f"requester {self.moe_requester}: " if self.moe_server is not None else ""
                layer_cache = cache.sub(f"layers.{li}")
                prefetch_buffers = (
                    self._prefetch_buffers_for(current_device, weight_dtype, num_prefetch_pages)
                    if self.use_prefetcher
                    else None
                )
                if self.moe_server is not None:
                    self.layers[li] = DeepSeekV41PersistentMoeDecoderLayer(
                        config,
                        li,
                        decoder_layer_weights(loader, li, config),
                        current_device,
                        self.moe_server,
                        requester=self.moe_requester,
                        cache=layer_cache,
                        weight_dtype=weight_dtype,
                        tp_size=tp_size,
                        use_prefetcher=self.use_prefetcher,
                        prefetch_buffers=prefetch_buffers,
                        engram_sockets=engram_sockets.get(li),
                        verify_rows=verify_rows,
                    )
                    _profile(current_device)
                    logger.info(f"{who}layer {li} built in {time.perf_counter() - start:.1f}s ({li + 1}/{n})")
                    logger.debug(f"Layer {li} built: {_l1_report(current_device)}")
                    continue
                experts = DeepSeekV41PreloadedExperts(
                    config,
                    expert_provider(loader, li),
                    current_device,
                    dtype=weight_dtype,
                    cache=layer_cache.sub("ffn"),
                    tp_size=tp_size,
                    balance_dram_banks=balance_dram_banks,
                )
                self.layers[li] = DeepSeekV41DecoderLayer(
                    config,
                    li,
                    decoder_layer_weights(loader, li, config),
                    current_device,
                    experts,
                    cache=layer_cache,
                    weight_dtype=weight_dtype,
                    tp_size=tp_size,
                    use_prefetcher=self.use_prefetcher,
                    prefetch_buffers=prefetch_buffers,
                    engram_sockets=engram_sockets.get(li),
                    verify_rows=verify_rows,
                )
                _profile(current_device)
                logger.info(f"layer {li} built in {time.perf_counter() - start:.1f}s ({li + 1}/{n})")
            # After the stage's decode layers, so their allocations land where they do without the copies.
            for li in prefill_layer_ids:
                prefill_device = self.submeshes[self.prefill_layer_submesh_ids[li]]
                logger.info(f"Layer {li}'s prefill experts are on device {self.prefill_layer_submesh_ids[li]}")
                self._prefill_experts[li] = DeepSeekV41PreloadedExperts(
                    config,
                    expert_provider(loader, li),
                    prefill_device,
                    dtype=weight_dtype,
                    cache=cache.sub(f"layers.{li}").sub("ffn"),
                    tp_size=tp_size,
                    balance_dram_banks=balance_dram_banks,
                )
                _profile(prefill_device)

        # Stages are disjoint submeshes (own allocator and command queues), so each builds on its own thread; a
        # stage's layers stay in order, keeping every device's allocation order (and addresses) as when serial.
        stage_layers: dict[int, list[int]] = {}
        for li in range(n):
            stage_layers.setdefault(self.layer_submesh_ids[li], []).append(li)
        for stage in prefill_experts_of:
            stage_layers.setdefault(stage, [])
        with ThreadPoolExecutor(max_workers=max(1, len(stage_layers)), thread_name_prefix="decode-build") as pool:
            for stage in [
                pool.submit(build_stage, ids, prefill_experts_of.get(s, [])) for s, ids in stage_layers.items()
            ]:
                stage.result()
        if self.layer_devices:
            self.last_device = self.layer_devices[-1]

        self.sliding_window = config.sliding_window
        self.hc_head = None
        self.norm = DeepSeekV4RMSNorm(
            dequantized(loader, "norm.weight"),
            config.rms_norm_eps,
            self.last_device,
            cache.file("norm"),
            sharded=True,
        )
        self._engram_layers = [(layer.layer_idx, layer.engram) for layer in self.layers if layer.engram is not None]
        self._engram_lookup = None
        self._decode_max_seq = None
        self._context_limit = None
        self._candidate_group = None
        self._candidate_layers = set()
        self._pool_builders = set()
        # Index source -> the first position its traced select splits its keys (see _split_layers).
        self._split_from: dict[int, int] = {}
        self._csa_entries_copied = False
        self._paged = None
        self._traced_captured = False
        self._traces_compiled = False
        self._eager_decode = not _traced_decode_enabled()
        self._eager_pending: collections.deque = collections.deque()
        self._eager_outs: list = []
        self._replay_queue: queue.Queue = queue.Queue()
        self._replay_thread: Optional[threading.Thread] = None
        self._pkt_socket = None
        self._out_socket = None
        self._out_plan = None
        self._out_torch_dtype = None
        self.device_sampler: Optional[DeepSeekV41DeviceSampler] = None
        self._resident: list[Optional[int]] = []
        self._session_pos: dict[int, int] = {}
        self._max_sessions = 1
        self._slot_of: dict[int, int] = {}
        self._paged_ratios: dict[int, PagedGroup] = {}
        self._packet_sids: collections.deque = collections.deque()
        self._packet_slot = 0
        # Held by whoever touches the pools' book-keeping or queues work on cq 0: the replay thread and
        # the posting thread both do.
        self._cq_lock = threading.RLock()
        # Held while ensure_session_capacity reads or grows a session's blocks and publishes its page tables,
        # so a capacity check on one thread never sees blocks whose page table is not queued yet. Taken after
        # _cq_lock, never before it.
        self._paged_lock = threading.Lock()
        # Per session, the furthest position known to have its blocks (ensure_session_capacity); a session
        # only loses blocks to close / reset / truncate, which drop it.
        self._covered_to: dict[int, int] = {}
        # Sessions whose pages a remote prefill server is writing over TT-Fabric (remote_commit_targets until
        # finish_remote_commit): session -> (start, total, layers whose rings it writes).
        self._remote_commits: dict[int, tuple[int, int, frozenset]] = {}
        # Per stage submesh, its chips' fabric nodes and DRAM bank tables (remote_commit_targets).
        self._fabric_chips: dict[int, list[dict]] = {}
        self._decode_batch = 1
        self._cache_handoff: dict[tuple[int, int], tuple[list, list]] = {}
        # Depth of the ratio > 1 compressor windows under speculative decode (None before prepare_spec_decode).
        self.spec_window_rows: Optional[int] = None
        self.dspark: Optional[DeepSeekV41DSpark] = None
        # Steps posted while set leave the drafter's receive of their row to spec_release_writes.
        self._spec_hold_writes = False
        # What the stages' fix_slot and fix_rows hold (spec_fixup uploads them only when they change).
        self._fix_sel_slot: Optional[int] = None
        self._fix_rows_held: tuple = ()
        self._fix_info_held: Optional[tuple] = None
        # Session slots that verified since their last spec_fixup, whose ring rows may hold rejected rows.
        self._spec_dirty: set[int] = set()
        # Outputs of dispatched steps nobody wants (a streamed round's rows past its first reject), read and
        # dropped ahead of the next read_decoded_output.
        self._stale_outputs = 0
        # A streamed verify's outputs, read off the socket on a thread of their own (_spec_reader): one ticket per
        # step dispatched, its output (or the read's exception) in _spec_outs, _spec_expected of them not yet taken.
        self._spec_tickets: queue.Queue = queue.Queue()
        self._spec_outs: queue.Queue = queue.Queue()
        self._spec_expected = 0
        self._spec_reader: Optional[threading.Thread] = None
        # The Rust host runtime (start_host_runtime), and its index of each trace variant.
        self._host = None
        self._host_variants: dict = {}

    def _engram_ids(self) -> list[int]:
        return [i for i in self.config.engram_layer_ids if i < self.num_layers]

    def _stage_and_require_engram_ram(self) -> None:
        """Stage the tables in :data:`~.engram_lookup.STAGE_DIR` (unless already staged or turned off), then refuse
        to build when what is left to read or map, plus the same headroom the tests use, does not fit.

        Staging is what lets a second process -- or a second run -- share the one copy of the ~203 GB instead of
        reading its own: the files it copies are mapped by :func:`load_engram_table` and need no RAM of their own.
        """
        ids = self._engram_ids()
        if not ids:
            return
        _, copied = stage_engram_tables(self.loader, ids)
        if copied:
            logger.info(f"Engram tables of layers {ids} staged in {STAGE_DIR}: {copied / 1e9:.0f} GB copied")
        need = engram_ram_needed(self.loader, ids)
        available = _host_mem_available()
        if available < ENGRAM_RAM_MARGIN * need:
            raise MemoryError(
                f"Engram tables for layers {ids} need {ENGRAM_RAM_MARGIN * need / 1e9:.0f} GB with headroom; "
                f"{available / 1e9:.0f} GB is available. Stage them in {STAGE_DIR} to share one copy between runs "
                f"(python models/experimental/deepseek_v41_flash/tools/stage_engram_tables.py)"
            )

    @property
    def paged(self) -> bool:
        """True once :meth:`prepare_static_decode` has built the shared compressed-KV pools.

        Up to ``num_sessions`` sessions share them. The index-key and compressed-KV pools are paged in
        ``CSA_INDEX_BLOCK_SIZE``-row blocks, sized for ``total_tokens`` across all sessions; each session
        owns a slot of every sliding ring and compressor window.
        """
        return self._decode_max_seq is not None

    @property
    def _slotted(self) -> bool:
        """Whether rings and windows hold several session slots (read through the ``*_view`` copies)."""
        return self._max_sessions > 1

    def prepare_static_decode(
        self,
        rope: dict,
        max_seq: int,
        lm_head=None,
        num_sessions: int = 1,
        total_tokens: int | None = None,
        block_size: int = 32,
        batch: int = 1,
        device_sampling: bool = False,
        engram_tables: dict | None = None,
    ) -> None:
        """Allocate the traced-decode buffers.

        ``rope["main"]`` and ``rope["compress"]`` are ``(cos_half, sin_half)`` tables ``[max_seq, Rd/2]``
        from the checkpoint's ``precompute_freqs_cis`` (sliding: no YaRN; compressed: YaRN). The device
        rebuilds one row per step from them. ``block_size`` is accepted so the V4 demo call works; the
        index pools use :data:`CSA_INDEX_BLOCK_SIZE`.

        ``num_sessions`` sessions can be open at once, each up to ``max_seq`` tokens, sharing index-key and
        compressed-KV pools sized for ``total_tokens`` (default ``num_sessions * max_seq``, at least
        ``max_seq``). ``batch`` is 1: a step decodes one session. Switching sessions costs no device work:
        every session has its own ring and window slot and its own row of each page table, and the
        step's packet names the slot.

        ``device_sampling`` picks each step's token on the output stage (:attr:`device_sampler`, greedy until its
        ``set_sampling``): :meth:`read_decoded_output` then returns ``[1, 1, words]`` int32, the token first, and no
        logits leave the stage.

        ``engram_tables`` (from :func:`load_engram_tables`) is the one host mapping of the n-gram tables. Several
        instances pass the same dict: each lookup keeps its own session histories and only the table bytes are shared.
        ``None`` loads them here.
        """
        if batch != 1:
            raise NotImplementedError(f"V4.1 decode supports batch 1, got batch={batch}")
        # The RoPE tables, for a drafter built later (DFly2 rotates with the compressed layers' table).
        self._spec_rope = rope
        if device_sampling and lm_head is None:
            raise ValueError("device_sampling samples from the folded-in lm_head; pass lm_head")
        if device_sampling and self.verify_rows > 1 and not self._block_verify:
            raise NotImplementedError("the verify blocks read their rows' logits off the decode socket")
        if num_sessions < 1:
            raise ValueError(f"num_sessions must be at least 1, got {num_sessions}")
        if max_seq < 2:
            raise ValueError(f"max_seq must be at least 2 so RoPE can be recovered from row 1, got {max_seq}")
        total_tokens = num_sessions * max_seq if total_tokens is None else total_tokens
        if total_tokens < max_seq:
            raise ValueError(f"total_tokens ({total_tokens}) must hold one max_seq ({max_seq}) session")
        cfg = self.config
        ratios = {int(r) for r in cfg.compress_ratios[: self.num_layers] if int(r)}
        self._context_limit = None
        for ratio in ratios:
            if max_seq % ratio:
                raise ValueError(f"max_seq ({max_seq}) must be a multiple of compress ratio {ratio}")
        self._decode_batch = batch
        self._lm_head_traced = lm_head
        self.device_sampler = None
        if device_sampling:
            self.device_sampler = DeepSeekV41DeviceSampler(
                lm_head.device, lm_head.weight.shape[-1], self.system_config.pipeline.pcie_alignment
            )
        self._decode_max_seq = max_seq
        self._max_sessions = num_sessions
        # One page-table geometry per ratio: every group of a ratio, on every stage, maps a session's
        # entries the same way, so one allocation serves all of them.
        self._paged_ratios = {
            r: PagedGroup(
                layer_type=f"ratio {r}",
                block_size=CSA_INDEX_BLOCK_SIZE,
                sliding_window=0,
                max_seq=max_seq,
                compress_rate=r,
            )
            for r in sorted(ratios)
        }
        groups = {g.layer_type: g for g in self._paged_ratios.values()}
        # Uncapped: a conversation parked in device RAM (export_device_park) keeps its blocks with no page-table
        # row, so the pool can usefully hold more than the open sessions can address.
        self._pool_blocks = plan_pool_blocks(groups, num_sessions, total_tokens, cap_to_sessions=False)
        self._paged = PagedKVManager(groups, self._pool_blocks)
        self._slot_of = {}
        self._session_pos = {}
        self._resident = []
        self._packet_sids.clear()
        # Variant axis 1 is the r=2 pool phase. Stages with no r=2 source ignore it.
        has_r2 = 2 in ratios
        self._pool_crs = [2] if has_r2 else []
        self._pool_phases = [(False,), (True,)] if has_r2 else [()]
        logger.info(
            f"V4.1 traced decode: {num_sessions} session(s) of up to {max_seq} tokens sharing {total_tokens}, "
            f"index blocks of {CSA_INDEX_BLOCK_SIZE} (pool blocks {self._pool_blocks}; prepare "
            f"block_size={block_size} is unused)"
        )

        self._rope_halves = {family: rope[family] for family in ("main", "compress")}
        rope_gen = {}
        for family in ("main", "compress"):
            cos_h, sin_h = rope[family]
            scaling = float(cos_h[0, 0].item())
            inv_freq = torch.atan2(sin_h[1].float(), cos_h[1].float()).repeat_interleave(2)
            rope_gen[family] = (inv_freq.reshape(1, 1, 1, -1), scaling)

        alignment = self.system_config.pipeline.pcie_alignment
        # [token | ring row | pos | slot | slot's first ring row | slot's first window row | drafter ring row],
        # see _build_packet.
        self._pkt_int_prefix = 7
        # A verify block's packet (_verify_packet) shares the socket, so the page holds the larger of the two.
        t = self.verify_rows
        self._verify_fields = {}
        # A batch step's packet (_batch_packet) shares the socket too, laid out apart from the verify block's: one
        # model takes both (DSpark rounds under light load, batch steps under heavy load).
        self._batch_fields = {}
        if self.batch_block:
            # _batch_packet: per row its token, position, session slot and what decode_step_context's terms cannot
            # derive from those (see _batch_packet).
            sizes = {"token": t, "pos": t, "slot": t, "win_start2": t}
            for r in sorted(ratios):
                sizes.update({f"entry{r}": t, f"dense{r}": t, f"index_pos{r}": t})
            offset = 0
            for name, size in sizes.items():
                self._batch_fields[name] = (offset, size)
                offset += size
        if self._block_verify:
            # _block_verify_packet: the block's tokens, positions, the starts of the ratio-2 groups it closes, the
            # drafter ring rows and the session's slot; every other per-row integer is a decode_step_context term of
            # these.
            offset = 0
            for name, size in {"token": t, "pos": t, "start2": t // 2, "dspark_slot": t, "slot": 1}.items():
                self._verify_fields[name] = (offset, size)
                offset += size
        elif t > 1:
            sizes = {"token": t, "pos": t, "sliding_pos": t, "ring_rows": t * t, "sliding_curpos": t}
            sizes.update(win_prev=1, stash_slot=t, dspark_slot=t)
            for r in sorted(ratios):
                sizes.update(
                    {f"{name}{r}": t for name in ("win_slot", "entry", "start", "index_pos", "curpos", "dense_entry")}
                )
            offset = 0
            for name, size in sizes.items():
                self._verify_fields[name] = (offset, size)
                offset += size
        packet_ints = max(
            [self._pkt_int_prefix]
            + [o + n for fields in (self._verify_fields, self._batch_fields) for o, n in fields.values()]
        )
        self._pkt_page_bytes = math.ceil(packet_ints * 4 / alignment) * alignment
        self._pkt_w = self._pkt_page_bytes // 4

        hc, hidden, window = cfg.hc_mult, cfg.hidden_size, self.sliding_window
        ids = self.layer_submesh_ids
        self._kv_source_of = {
            li: max(s for s in cfg.kv_source_layer_ids if s <= li)
            for li in range(self.num_layers)
            if cfg.compress_ratios[li]
        }
        # The first index source of a group on each stage that lacks the group's kv source
        # writes the rows that source sent.
        self._row_writers = set()
        for li in range(self.num_layers):
            src = self._kv_source_of.get(li)
            if src is None or li == src or li not in cfg.index_source_layer_ids or ids[li] == ids[src]:
                continue
            if not any((ids[w], self._kv_source_of[w]) == (ids[li], src) for w in self._row_writers):
                self._row_writers.add(li)
        self._row_groups = {self._kv_source_of[li] for li in self._row_writers}
        # A dense step attends the group's dense_kv in place on a stage whose first index source of the group has
        # written this step's entry there; that layer and the group's later ones there are its dense readers.
        first_select = {}
        for li in sorted(cfg.index_source_layer_ids):
            if li < self.num_layers:
                first_select.setdefault((ids[li], self._kv_source_of[li]), li)
        self._dense_readers = {
            li for li, src in self._kv_source_of.items() if li >= first_select.get((ids[li], src), self.num_layers)
        }
        # The group's other layers attend the sel_tile their stage received, so the first index source on the
        # stage before copies every entry into it, when the next stage of the group has such a layer.
        self._dense_fillers = set()
        for (stage, src), li in first_select.items():
            later = [w for w, s in self._kv_source_of.items() if s == src and ids[w] > stage]
            if later and any(w not in self._dense_readers for w in later if ids[w] == ids[later[0]]):
                self._dense_fillers.add(li)
        # Past the candidate pool, the candidate source's blocks reach every stage of its group and the
        # first consumer on each stage builds that stage's pool.
        source = cfg.candidate_source_layer_id
        self._candidate_group = None
        self._candidate_layers = set()
        self._pool_builders = set()
        if 0 <= source < self.num_layers and uses_candidate_pool(cfg, max_seq):
            self._candidate_group = self._kv_source_of[source]
            self._candidate_layers = {source}
            for li in range(source + 1, self.num_layers):
                if li not in cfg.index_source_layer_ids:
                    continue
                if self._kv_source_of[li] != self._candidate_group:
                    raise NotImplementedError(f"candidate consumer {li} reads another group than layer {source}")
                self._candidate_layers.add(li)
                if not any(ids[w] == ids[li] for w in self._pool_builders):
                    self._pool_builders.add(li)
            logger.info(
                f"two-level select past {cfg.candidate_topk_blocks * cfg.candidate_block_size} entries: "
                f"source {source}, pool builders {sorted(self._pool_builders)}"
            )
        # The traced decode picks the split per position (_variant_key); this fixed choice is the indexers'
        # default, for the steps that do not (the verify block and decode_inputs callers).
        split_layers = key_split_layers(cfg, range(self.num_layers), max_seq) if self.tp_size > 1 else set()
        for layer in self.layers:
            if layer.self_attn.is_index_source:
                layer.self_attn.indexer.split_keys = layer.layer_idx in split_layers
        self._split_from = {}
        if self.tp_size > 1:
            # Membership only grows with the position and changes only at a variant start.
            for start in self._variant_starts():
                for li in key_split_layers(
                    cfg,
                    range(self.num_layers),
                    start + 1,
                    KEY_SPLIT_CROSSOVER_KEYS,
                    CANDIDATE_SOURCE_KEY_SPLIT_CROSSOVER_KEYS,
                ):
                    self._split_from.setdefault(li, start)
        split_from = ", ".join(f"layer {li} from pos {p}" for li, p in sorted(self._split_from.items())) or "none"
        logger.info(f"key-split selects: traced decode {split_from}; fixed (verify) layers {sorted(split_layers)}")
        # An unsplit select over a layer's own page table runs only below the position where the layer switches to
        # the key split (a fixed-split layer; the decode picks the split from _split_from on) or, for a candidate
        # consumer, to the candidate pool: bound its keys there, so the select's per-core buffers are sized by that
        # rather than by max_seq (at 1M a 4-row block's would not fit L1).
        pool_from = None
        if self._candidate_group is not None:
            g = int(cfg.compress_ratios[self._candidate_group])
            pool_from = (cfg.candidate_topk_blocks * cfg.candidate_block_size + 1) * g - 1
        bounds = {}
        for layer in self.layers:
            if not layer.self_attn.is_index_source:
                continue
            li, indexer = layer.layer_idx, layer.self_attn.indexer
            ends = []
            if li in split_layers and li in self._split_from:
                ends.append(self._split_from[li])
            if pool_from is not None and li in self._candidate_layers and not indexer.is_candidate_source:
                ends.append(pool_from)
            # The last unsplit row: a block starting just below the switch reaches verify_rows - 1 further.
            ratio = int(cfg.compress_ratios[li])
            indexer.unsplit_max_keys = (min(ends) + self.verify_rows + 1) // ratio + 1 if ends else 0
            if indexer.unsplit_max_keys:
                bounds[li] = indexer.unsplit_max_keys
        logger.info(f"unsplit selects bounded to keys {bounds or 'none'}")
        self.submeshes_io = []
        for stage in self.pipeline_submesh_ids:
            device = self.submeshes[stage]
            layers_here = [li for li in range(self.num_layers) if ids[li] == stage]
            stage_ratios = sorted({int(cfg.compress_ratios[li]) for li in layers_here if cfg.compress_ratios[li]})
            kv_ratios = sorted({int(cfg.compress_ratios[li]) for li in layers_here if li in cfg.kv_source_layer_ids})
            index_ratios = sorted(
                {int(cfg.compress_ratios[li]) for li in layers_here if li in cfg.index_source_layer_ids}
            )
            row_ratios = sorted({int(cfg.compress_ratios[li]) for li in layers_here if li in self._row_writers})
            sm = {
                "device": device,
                "index": stage,
                "layers": layers_here,
                # The decode streams [B, 1, hc, D]: ROW_MAJOR, width-sharded over the hyperconnection's
                # collapse cores, the layout engram and every hyperconnection consume in place.
                "streams_memory_config": width_sharded_l1_config(
                    batch * hc, hidden, device, num_cores=_HC_COLLAPSE_CORES, tile_height=1
                ),
                "rope_invfreq": {},
                "scaches": {},
                "ratios": stage_ratios,
                "kv_ratios": kv_ratios,
                "index_ratios": index_ratios,
                "row_ratios": row_ratios,
                "has_sliding": any(cfg.compress_ratios[li] == 0 for li in layers_here),
                "has_compressed": bool(stage_ratios),
                "has_r2_pool": 2 in kv_ratios or 2 in row_ratios,
                "has_r2_select": 2 in index_ratios,
                "has_candidates": any(li in self._candidate_layers for li in layers_here),
                # A hash-routed MoE takes no ranking bias, so only a learned router tells image tokens apart. The
                # persistent MoE ranks an image token on its layer's image twin row (PersistentMoE(image_bias=True)),
                # where every layer's router is learned.
                "routes_images": (
                    self.moe_server.routes_images
                    if self.moe_server is not None
                    else any(not self.layers[li].mlp.is_hash for li in layers_here)
                ),
                "traces": {},
                "tids": {},
                "outputs": {},
            }
            families = set()
            if sm["has_sliding"]:
                families.add("main")
            if stage_ratios:
                families.add("compress")
            for family in families:
                inv_freq, scaling = rope_gen[family]
                sm["rope_invfreq"][family] = (
                    ttnn.from_torch(inv_freq, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device),
                    scaling,
                )
                if FUSED_STEP_CONTEXT:
                    sm.setdefault("rope_tables", {})[family] = ttnn.from_torch(
                        rope_table(inv_freq, scaling, max(max_seq, _ROPE_TABLE_MIN_POSITIONS)),
                        dtype=ttnn.int32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    )
            if stage_ratios:
                mask_idx = torch.arange(window + cfg.index_topk, dtype=torch.float32).reshape(1, 1, 1, -1)
                sm["mask_idx"] = ttnn.from_torch(mask_idx, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)
            if 0 in layers_here:
                sm["pkt"] = _device_zeros([1, 1, 1, self._pkt_w], device, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
                one_hot = torch.zeros(1, 1, 1, hc, dtype=torch.float32)
                one_hot[0, 0, 0, 0] = 1
                sm["pre_mix_init"] = ttnn.from_torch(
                    one_hot, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
                )
                if self._pkt_socket is None:
                    self._drop_gcb_headroom(device)
                    self._pkt_socket = ttnn.H2DSocket(
                        device,
                        ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, 0), ttnn.CoreCoord(*_PKT_SOCKET_CORE)),
                        ttnn.BufferType.L1,
                        # Whole packets: a verify-sized page need not divide the configured size.
                        self.system_config.pipeline.h2d_fifo_bytes // self._pkt_page_bytes * self._pkt_page_bytes,
                        ttnn.H2DMode.HOST_PUSH,
                    )
                    self._pkt_socket.set_page_size(self._pkt_page_bytes)
            if any(li > 0 and ids[li - 1] != stage for li in layers_here):
                sm["streams_in"] = _device_zeros([batch, 1, hc, hidden], device, layout=ttnn.ROW_MAJOR_LAYOUT)
                sm["pkt_in"] = _device_zeros([1, 1, 1, self._pkt_w], device, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
                sm["pre_mix_in"] = _device_zeros([batch, 1, 1, hc], device)
            self.submeshes_io.append(sm)

        self._allocate_shared_caches()
        if self.moe_server is not None:
            logger.info(f"decode caches and step buffers allocated: {_l1_report(self.submeshes[0])}")
        self._output_sm_index = self.pipeline_submesh_ids.index(ids[self.num_layers - 1])
        self._traced_captured = False
        self._traces_compiled = False
        if self._out_socket is None:
            out_device = self.submeshes_io[self._output_sm_index]["device"]
            self._drop_gcb_headroom(out_device)
            self._out_socket = ttnn.D2HSocket(
                out_device,
                ttnn.MeshCoreCoord(ttnn.MeshCoordinate(0, 0), ttnn.CoreCoord(*_OUT_SOCKET_CORE)),
                self.system_config.pipeline.d2h_fifo_bytes,
            )
        if self._engram_layers:
            ids = [layer_idx for layer_idx, _ in self._engram_layers]
            if engram_tables is None:
                tables = load_engram_tables(self.loader, ids)
            else:
                missing = [i for i in ids if i not in engram_tables]
                if missing:
                    raise ValueError(f"shared Engram tables are missing layers {missing}")
                tables = engram_tables
                logger.info(
                    f"Engram tables of layers {ids} shared "
                    f"({sum(engram_table_nbytes(self.loader, i) for i in ids) / 1e9:.0f} GB, one copy)"
                )
            lookup_cls = host_rs.RustEngramLookup if host_rs.engram_enabled() else EngramHostLookup
            self._engram_lookup = lookup_cls(
                cfg, self.loader.snapshot_dir, tables, batch=batch, max_seq=max_seq, sessions=num_sessions
            )
            logger.info(f"Engram host lookup ({lookup_cls.__name__}): layers {ids}")

    def _allocate_shared_caches(self) -> None:
        """Per-stage KV. A group is aliased inside a stage and handed over across a pipeline edge.

        ``win_kv`` / ``win_gate`` stay on the stage that owns the kv source. Every stage of the
        group gets ``sel_tile``; a stage with an index source of the group also gets ``sel_kv``,
        ``comp_kv``, ``idx_key_cache`` and the stage's page table of the group's ratio. Groups some
        stage selects from without holding their source carry ``new_kv_row`` / ``new_key_row`` on every
        stage. With a two-level select, every stage of the candidate source's group carries its
        ``cand_blocks`` / ``pool_count``, and a stage with a pool builder also gets the pool.

        With several sessions every ring is ``[1, 1, N * window, Dh]`` and every window
        ``[1, 1, N * 32, Dh]``, read through one ``ring_view`` / ``win_view_*`` per stage (see
        :class:`DeepSeekV41LayerCache`). ``comp_kv`` / ``idx_key_cache`` hold the ratio's
        ``plan_pool_blocks`` blocks, and ``sm["page_tables"][ratio]`` (INT32 ``[N, L]``) maps slot
        ``s``'s logical blocks to them; :meth:`_write_page_tables` refreshes it.
        """
        cfg = self.config
        window, head_dim = self.sliding_window, cfg.head_dim
        rows = window + cfg.index_topk
        slots = self._max_sessions
        slotted = self._slotted
        by_stage: dict[int, dict[int, dict]] = {}
        for sm in self.submeshes_io:
            stage = sm["index"]
            device = sm["device"]
            shared_here: dict[int, dict] = {}
            sm["page_tables"] = {}
            views = {}
            if slotted and sm["has_sliding"]:
                views["ring_view"] = _device_zeros((1, 1, window, head_dim), device)
            if slotted and any(
                li in cfg.kv_source_layer_ids and int(cfg.compress_ratios[li]) > 1 for li in sm["layers"]
            ):
                views["win_view_kv"] = _device_zeros((1, 1, _WIN_SLOT_ROWS, head_dim), device)
                views["win_view_gate"] = _device_zeros((1, 1, _WIN_SLOT_ROWS, head_dim), device)
            for li in sm["layers"]:
                ratio = int(cfg.compress_ratios[li])
                ring = _device_zeros((1, 1, slots * window, head_dim), device)
                if not ratio:
                    sm["scaches"][li] = DeepSeekV41LayerCache(kv=ring, ring_view=views.get("ring_view"))
                    continue
                src = self._kv_source_of[li]
                if src not in shared_here:
                    owns_window = src in sm["layers"] and ratio > 1
                    win_rows = slots * _WIN_SLOT_ROWS if slotted else ratio
                    group = {
                        "win_kv": _device_zeros((1, 1, win_rows, head_dim), device) if owns_window else None,
                        "win_gate": _device_zeros((1, 1, win_rows, head_dim), device) if owns_window else None,
                        "sel_tile": _device_zeros((1, 1, rows, head_dim), device),
                    }
                    if owns_window:
                        group["win_view_kv"] = views.get("win_view_kv")
                        group["win_view_gate"] = views.get("win_view_gate")
                    if src in self._row_groups:
                        group["new_kv_row"] = _device_zeros((1, 1, 1, head_dim), device, layout=ttnn.ROW_MAJOR_LAYOUT)
                        group["new_key_row"] = _device_zeros(
                            (1, 1, 1, cfg.index_head_dim), device, layout=ttnn.ROW_MAJOR_LAYOUT
                        )
                    selects_here = any(
                        w in cfg.index_source_layer_ids and self._kv_source_of.get(w) == src for w in sm["layers"]
                    )
                    if selects_here:
                        paged = self._paged_ratios[ratio]
                        blocks = self._pool_blocks[paged.layer_type]
                        if ratio not in sm["page_tables"]:
                            sm["page_tables"][ratio] = _device_zeros(
                                (slots, paged.logical_blocks), device, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT
                            )
                        group.update(
                            idx_key_cache=_index_key_pool(device, blocks, CSA_INDEX_BLOCK_SIZE, cfg.index_head_dim),
                            # Filled on device: a pool sized for the shared budget is tens of GB per chip,
                            # which zeros built on the host take minutes to write.
                            comp_kv=ttnn.moreh_full(
                                [blocks, 1, CSA_INDEX_BLOCK_SIZE, head_dim],
                                0.0,
                                device,
                                dtype=ttnn.bfloat16,
                                layout=ttnn.ROW_MAJOR_LAYOUT,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            ),
                            idx_page_table=sm["page_tables"][ratio],
                            sel_kv=_device_zeros((1, 1, rows, head_dim), device, layout=ttnn.ROW_MAJOR_LAYOUT),
                            dense_kv=_device_zeros((1, 1, slots * cfg.index_topk, head_dim), device),
                        )
                    if src == self._candidate_group:
                        builds_pool = any(w in self._pool_builders for w in sm["layers"])
                        group.update(candidate_buffers(device, cfg, with_pool=builds_pool))
                    shared_here[src] = group
                sm["scaches"][li] = DeepSeekV41LayerCache(kv=ring, **shared_here[src])
            by_stage[stage] = shared_here
        self._cache_handoff = {}
        for src_stage, dst_stage in self.pipeline_edges:
            common = sorted(set(by_stage[src_stage]) & set(by_stage[dst_stage]))
            send, recv = [], []
            for src in common:
                names = ("sel_tile",) + (_ROW_NAMES if src in self._row_groups else ())
                names += _CANDIDATE_NAMES if src == self._candidate_group else ()
                for name in names:
                    send.append(by_stage[src_stage][src][name])
                    recv.append(by_stage[dst_stage][src][name])
            self._cache_handoff[(src_stage, dst_stage)] = (send, recv)
            if common:
                logger.info(f"shared KV {src_stage} -> {dst_stage}: groups {common}")

    def _two_level(self, pos: int) -> bool:
        """Whether the candidate source's group has outgrown the candidate pool at ``pos``."""
        if self._candidate_group is None:
            return False
        ratio = int(self.config.compress_ratios[self._candidate_group])
        return (pos + 1) // ratio > self.config.candidate_topk_blocks * self.config.candidate_block_size

    @property
    def _causal_variants(self) -> bool:
        """Whether steps past the window bound SDPA with ``cur_pos``; a one-user step's ``sdpa_lengths``
        bounds every position the same way."""
        return self._SDPA_CAUSAL and self._decode_batch > 1

    def _split_layers(self, pos: int) -> frozenset[int]:
        """The index sources whose select at ``pos`` splits its keys over the TP ranks: those past the
        step crossover (:data:`~.decode.attention.KEY_SPLIT_CROSSOVER_KEYS`), from :attr:`_split_from`."""
        return frozenset(li for li, start in self._split_from.items() if pos >= start)

    def _variant_starts(self) -> list[int]:
        """The positions below ``max_seq`` from which :meth:`_variant_key` can change other than by the r=2
        phase: 0, the r=2 select at 1, causal at ``sliding_window - 1``, the two-level select, and where
        an index source's key count passes a split crossover. Some may change nothing."""
        cfg = self.config
        starts = {0, 1, self.sliding_window - 1}
        if self._candidate_group is not None:
            ratio = int(cfg.compress_ratios[self._candidate_group])
            starts.add((cfg.candidate_topk_blocks * cfg.candidate_block_size + 1) * ratio - 1)
        for li in cfg.index_source_layer_ids:
            if li >= self.num_layers:
                continue
            ratio = int(cfg.compress_ratios[li])
            for keys in (KEY_SPLIT_CROSSOVER_KEYS, CANDIDATE_SOURCE_KEY_SPLIT_CROSSOVER_KEYS, cfg.index_topk):
                # The first position with more than ``keys`` keys: (pos + 1) // ratio > keys.
                starts.add((keys + 1) * ratio - 1)
        return sorted(p for p in starts if p < self._decode_max_seq)

    def _dense_ratios(self, pos: int) -> frozenset[int]:
        """The ratios whose index sources select densely at ``pos``: at most ``index_topk`` closed groups, all of
        which the select keeps (see :data:`~.decode.attention.DENSE_SELECT`)."""
        if not DENSE_SELECT:
            return frozenset()
        cfg = self.config
        ratios = {int(cfg.compress_ratios[li]) for li in cfg.index_source_layer_ids if li < self.num_layers}
        return frozenset(r for r in ratios if (pos + 1) // r <= cfg.index_topk)

    def _variant_key(
        self, pos: int, image: bool = False
    ) -> tuple[bool, int, tuple[int, frozenset[int], bool, frozenset[int]]]:
        """``(causal, r=2 pool phase, (select mode, split layers, image, dense ratios))`` for absolute ``pos``.

        Causal starts at ``sliding_window - 1`` when the profile asks for it and the step has several
        users (:attr:`_causal_variants`). An r=2 group pools on odd positions (``(pos + 1) % 2 == 0``)
        and selects once ``pos >= 1``. Ratio 1 pools and
        selects on every step, so it is not a variant bit. The select mode is 0 before the r=2
        select, 1 after it and 2 once the select is two-level (:meth:`_two_level`). The split layers
        (:meth:`_split_layers`) are the index sources whose select at ``pos`` splits its keys.

        ``image`` (only with ``image_rows``) is the twin whose routers rank an image-span token with ``bias_vl``:
        it derives the token's ``image_mask`` and gathers each router's bias row from it. The text trace adds
        the resident bias and has neither, so a step is posted with the image trace only when it is fed an image
        token (:meth:`replay_traced`).

        The dense ratios (:meth:`_dense_ratios`) are those whose index sources copy every entry instead of scoring.
        """
        causal = self._causal_variants and pos >= self.sliding_window - 1
        split = self._split_layers(pos)
        image = bool(image and self.image_rows)
        dense = self._dense_ratios(pos)
        if self._two_level(pos):
            return (causal, int(bool(self._pool_crs) and (pos + 1) % 2 == 0), (2, split, image, dense))
        if not self._pool_crs:
            return (causal, 0, (0, split, image, dense))
        return (causal, int((pos + 1) % 2 == 0), (int(pos >= 1), split, image, dense))

    def _reachable_variants(self) -> list[tuple[bool, int, tuple[int, frozenset[int], bool, frozenset[int]]]]:
        """The variants some position below ``max_seq`` asks for: :meth:`_variant_key` at each of
        :meth:`_variant_starts` and the position after it, which has the other r=2 phase, each with its image
        twin when the model takes images."""
        positions = [p for start in self._variant_starts() for p in (start, start + 1) if p < self._decode_max_seq]
        images = (False, True) if self.image_rows else (False,)
        return list(dict.fromkeys(self._variant_key(p, image) for image in images for p in positions))

    @staticmethod
    def _sm_pool_key(
        sm: dict, pool_flags: dict, causal: bool, index_sparse: tuple = (0, frozenset(), False, frozenset())
    ) -> tuple:
        """Drop variant bits this submesh's layers do not branch on.

        ``index_sparse`` is the ``(select mode, split layers, image, dense ratios)`` of :meth:`_variant_key`. A
        sliding-only stage collapses to one trace per image bit; a ratio-1 stage keeps only the causal bit, the
        two-level bit if it holds the candidate source or a consumer, the split of its own index sources and
        whether they select densely. A stage of hash-routed MoE layers only ignores the image bit.
        """
        mode, split, image, dense = index_sparse
        return (
            causal and sm["has_compressed"],
            bool(pool_flags.get(2, False)) and sm["has_r2_pool"],
            bool(mode) and sm["has_r2_select"],
            mode == 2 and sm["has_candidates"],
            split.intersection(sm["layers"]),
            image and sm["routes_images"],
            dense.intersection(sm["index_ratios"]),
        )

    def _capture_packet_pos(self, pos: int, causal: bool, index_sparse: tuple) -> int:
        """A position the dry run can execute. Replay reads the real one from the packet.

        The phase is not an argument: a pool trace may be compiled at a non-pool position, and
        the cache row it dirties is overwritten once prefill runs from 0. The select dry run stays
        at or above position 1 so the index is not negative, and a causal dry run stays inside the
        sliding window.
        """
        if not index_sparse[0]:
            packet_pos = 0
        elif not causal:
            packet_pos = 1
        else:
            packet_pos = self.sliding_window - 1
        if self._decode_max_seq:
            packet_pos = min(packet_pos, self._decode_max_seq - 1)
        return max(packet_pos, 0)

    def _copy_dense_csa_entries(self) -> None:
        """No-op. V4 copies dense CSA rows into ``comp_kv`` when its indexer turns on; V4.1 writes
        ``comp_kv`` from the select itself, and ``variant[2]`` here means "r=2 select", not that copy.
        """
        return

    def _build_packet(self, token_id, pos: int) -> torch.Tensor:
        """One INT32 socket page ``[1, 1, 1, _pkt_w]``: ``[token | slot * W + pos % W | pos | slot |
        slot * W | slot * 32 | slot * R + pos % R]`` for session slot ``_packet_slot`` (``R`` the drafter's
        ring rows), then padding.

        The slot fields are what makes a session switch free: the traces read the slot's ring rows,
        window rows and page-table row from here, so nothing on device changes between sessions. The
        drafter's ring row (0 without a drafter), in the slot's rows of its rings, is where
        :meth:`_spec_write_step` writes the step's row.
        """
        w, slot = self.sliding_window, self._packet_slot
        drafter_row = self.dspark.ring_row(slot, pos) if self.dspark is not None else 0
        values = self._step_tokens(token_id) + [slot * w + pos % w, pos, slot, slot * w, slot * _WIN_SLOT_ROWS]
        values.append(drafter_row)
        packet = torch.zeros(1, 1, 1, self._pkt_w, dtype=torch.int32)
        packet[0, 0, 0, : len(values)] = torch.tensor(values, dtype=torch.int32)
        return packet

    def _write_packet(self, token_id, pos: int, sid: Optional[int] = None) -> None:
        """The packet of session ``sid`` (the resident one when ``None``, as in the compile runs), then each
        Engram layer's rows in layer order. Compile runs push zeros and do not advance the hash.

        The packet goes first so layer 0 can start while the host looks up the first Engram layer's rows;
        each later layer's lookup runs only after the earlier layer's rows are on their socket.
        """
        if sid is None:
            sid = self._resident[0] if self._resident and self._resident[0] is not None else None
        self._packet_slot = self._slot_of.get(sid, 0)
        if self._host is not None:
            # The host runtime's packet thread builds the same page, then its Engram threads write the rows.
            self._host.write_step(self._step_tokens(token_id), int(pos), self._packet_slot)
            return
        DeepSeekV4Model._write_packet(self, token_id, pos)
        self._write_engram_rows(token_id, pos, self._packet_slot)

    def _write_engram_rows(self, token_id, pos: int, slot: int = 0) -> None:
        if not self._engram_layers:
            return
        if self._eager_decode or self._traces_compiled:
            ids = torch.tensor(self._step_tokens(token_id), dtype=torch.long).reshape(-1, 1)
            lookup = self._engram_lookup
            hashes = lookup.hash_session(slot, ids, pos)  # [B, 1, n_engram_layers, n_hash_cols]
            image = (ids >= self.config.vocab_size).unsqueeze(-1)  # an image-span token: no Engram contribution
            for layer_idx, engram in self._engram_layers:
                ids_of_layer = hashes[:, :, lookup.layout.layer_ids.index(layer_idx)]
                rows = lookup.gather(layer_idx, ids_of_layer).flatten(-2)
                engram.write_rows(rows.masked_fill(image, 0) if bool(image.any()) else rows)
        else:
            for _, engram in self._engram_layers:
                engram.write_rows(torch.zeros(engram.batch, engram.kin, dtype=torch.bfloat16))

    # -- sessions: slots of the rings and windows, rows of the shared block pools' page tables -- #
    def open_session(self) -> int:
        """Claim the lowest free session slot and return the session's id.

        Host-only. The slot's ring and window rows are the session's own, and its compressed blocks are
        handed out as its windows close (:meth:`ensure_session_capacity`). Nothing needs zeroing: as
        :meth:`reset_session` explains, a sequence reads only rows it wrote itself.
        """
        paged = self._require_paged()
        free = sorted(set(range(self._max_sessions)) - set(self._slot_of.values()))
        if not free:
            raise PagedCacheFull(f"all {self._max_sessions} session slots are in use")
        sid = paged.open_session()
        self._covered_to.pop(sid, None)
        self._slot_of[sid] = free[0]
        self._session_pos[sid] = 0
        return sid

    def close_session(self, sid: int) -> None:
        """Return session ``sid``'s blocks to the pools and free its slot."""
        paged = self._require_paged()
        if sid not in self._slot_of:
            raise KeyError(f"no such session {sid}")
        if sid in self._remote_commits:
            raise RuntimeError(f"session {sid} has a remote commit in flight: finish or abort it first")
        self._wait_replays_dispatched()
        if sid in self._resident:
            self._resident[self._resident.index(sid)] = None
        paged.close_session(sid)
        self._covered_to.pop(sid, None)
        self._spec_dirty.discard(self._slot_of[sid])
        del self._slot_of[sid]
        self._session_pos.pop(sid, None)
        self._write_page_tables()

    def activate_session(self, sid: int) -> None:
        self.activate_sessions([sid])

    def activate_sessions(self, sids) -> None:
        """Make ``sids`` (one session) the one the next posted steps and the next prefill belong to.

        Host-only and free: the device is not touched and nothing waits for the steps in flight. Each
        posted step carries its session (see :meth:`replay_traced`), and its packet names that session's
        slot. The Engram lookup switches to the session's token history for the prefill.
        """
        sids = list(sids)
        if len(sids) != self._decode_batch:
            raise ValueError(f"batch decodes {self._decode_batch} users at a time, got {len(sids)} sessions")
        for sid in sids:
            if sid not in self._slot_of:
                raise KeyError(f"no such session {sid}")
        self._resident = sids
        if self._engram_lookup is not None:
            self._engram_lookup.use_session(self._slot_of[sids[0]])

    def _resident_slot(self) -> int:
        """The resident session's slot; 0 with none (one session, or a compile run)."""
        sid = self._resident[0] if self._resident else None
        return self._slot_of.get(sid, 0)

    def ensure_session_capacity(self, pos: int, sid: Optional[int] = None) -> None:
        """Give session ``sid`` (the resident one when ``None``) blocks for every entry a step at ``pos``
        writes, growing ahead by up to :data:`_GROW_AHEAD_TOKENS` when the pools can spare it, and
        refresh the page tables whose rows changed.

        Raises :class:`PagedCacheFull` past ``max_seq`` or when a pool runs out.
        """
        paged = self._require_paged()
        if sid is None:
            if not self._resident or None in self._resident:
                raise RuntimeError("call activate_sessions() before decoding")
            sid = self._resident[0]
        if pos >= self._decode_max_seq:
            raise PagedCacheFull(f"position {pos} is past max_seq {self._decode_max_seq}")
        # Nearly every step is already covered (blocks are grown ahead), and then the command queue is not
        # needed: taking _cq_lock would wait for the replay thread to finish issuing another step's traces.
        # PagedKVManager.covers scans the session's page rows, too slow for every step.
        with self._paged_lock:
            if pos <= self._covered_to.get(sid, -1):
                return
            if paged.covers(sid, pos):
                self._covered_to[sid] = pos
                return
        with self._cq_lock, self._paged_lock:
            ahead = min(pos + _GROW_AHEAD_TOKENS, self._decode_max_seq - 1)
            try:
                changed = paged.ensure_capacity(sid, ahead)
            except PagedCacheFull:
                if ahead == pos:
                    raise
                # The failed attempt may have grown some groups before running out.
                paged.ensure_capacity(sid, pos)
                changed = [g.layer_type for g in self._paged_ratios.values()]
                ahead = pos
            self._covered_to[sid] = ahead
            if changed:
                self._write_page_tables(changed)

    def _write_page_tables(self, groups=None) -> None:
        """Copy every open session's page-table row into slot ``slot``'s row of the INT32 ``[N, L]``
        device tables of ``groups`` (all when ``None``), on every stage that has one. Free slots map to
        ``ZERO_BLOCK``.

        Rows of other sessions are rewritten with their unchanged contents. The write is queued on the
        command queue the traces run on, so it lands between steps: after every step dispatched before
        it and before every step dispatched after it.
        """
        paged = self._require_paged()
        with self._cq_lock:
            if self._host is not None:
                # Every replay posted so far must be on the queues before the write that follows them.
                self._host.drain()
            for ratio, group in self._paged_ratios.items():
                if groups is not None and group.layer_type not in groups:
                    continue
                table = torch.full((self._max_sessions, group.logical_blocks), ZERO_BLOCK, dtype=torch.int32)
                for sid, slot in self._slot_of.items():
                    table[slot] = paged.page_row(sid, group.layer_type)[0]
                host = ttnn.from_torch(table, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
                for sm in self.submeshes_io:
                    device_table = sm["page_tables"].get(ratio)
                    if device_table is not None:
                        ttnn.copy_host_to_device_tensor(host, device_table)

    def session_usage(self) -> dict:
        """``"ratio r" -> (blocks in use, blocks in pool)`` of the shared ``comp_kv`` / ``idx_key_cache``
        pools of each ratio (the zero block counts as used)."""
        return self._require_paged().usage()

    def session_tokens_left(self) -> int:
        """Tokens the tightest ratio's pool can still admit across all open sessions."""
        return self._require_paged().tokens_left()

    def reset_static_caches(self) -> None:
        """No-op: as :meth:`reset_session` explains, a fresh sequence reads only rows it wrote itself."""
        return

    def reset_session(self, sid: int) -> None:
        """Rewind session ``sid`` to position 0 and return its compressed blocks to the pools.

        Nothing on device needs clearing: every row a step reads was written earlier in the same
        sequence (the ring is masked below ``sliding_window``, a select scores only the groups closed
        so far, a ratio-2 window slot is written before its group pools, and the Engram history is
        rewritten from position 0).
        """
        paged = self._require_paged()
        if sid not in self._slot_of:
            raise KeyError(f"no such session {sid}")
        if sid in self._remote_commits:
            raise RuntimeError(f"session {sid} has a remote commit in flight: finish or abort it first")
        self._wait_replays_dispatched()
        paged.reset_session(sid)
        self._covered_to.pop(sid, None)
        self._session_pos[sid] = 0
        self._spec_dirty.discard(self._slot_of[sid])
        self._write_page_tables()

    def end_session_at(self, sid: int, pos: int) -> None:
        """Put session ``sid`` back at ``pos`` after the steps it had posted past ``pos`` were each fed the packet
        of ``pos - 1`` instead of their own (the server's early stop of its decode lookahead).

        Rerunning the session's newest position rewrites every row it reads as it was: its ring and window rows,
        and the entries of the groups closed so far, which is all a select scores. A pool trace run at a
        non-pool position also writes the open group's entry, which the step that closes that group rewrites.
        Those steps' replays recorded their own positions, so this waits for them to be dispatched first.
        """
        if sid not in self._slot_of:
            raise KeyError(f"no such session {sid}")
        self._wait_replays_dispatched()
        if not 0 < pos <= self._session_pos[sid]:
            raise ValueError(f"session {sid} is at {self._session_pos[sid]}, cannot end it at {pos}")
        self._session_pos[sid] = pos

    def truncate_session(self, sid: int, pos: int) -> None:
        """Rewind session ``sid`` to position ``pos`` (at most its current one), keeping the compressed entries
        of the positions before ``pos`` and returning the blocks past them to the pools.

        The ring is left stale: it holds the window before the old position. Only a prefill that rebuilds the
        window (:meth:`seed_prefill` with ``tails=False``, then :meth:`commit_prefill_state` from ``pos``) may
        follow, not a decode step."""
        paged = self._require_paged()
        if sid not in self._slot_of:
            raise KeyError(f"no such session {sid}")
        if not 0 <= pos <= self._session_pos[sid]:
            raise ValueError(f"cannot truncate session {sid} at {self._session_pos[sid]} to {pos}")
        self._wait_replays_dispatched()
        # The block the new end falls part-way through is written again: one a stored prefix shares
        # (capture_device_prefix) becomes the session's own copy first.
        copies = []
        for ratio, group in self._paged_ratios.items():
            whole, part = divmod(pos // ratio, group.block_size)
            if part:
                with self._paged_lock:
                    moved = paged.unshare_block(sid, group.layer_type, whole)
                if moved is not None:
                    copies.append((group.layer_type, *moved))
        self._copy_paged_blocks(copies)
        paged.truncate_session(sid, pos)
        self._covered_to.pop(sid, None)
        self._session_pos[sid] = pos
        # The prefill that must follow rebuilds the ring rows.
        self._spec_dirty.discard(self._slot_of[sid])
        self._write_page_tables()

    @property
    def prefix_alignment(self) -> int:
        """:meth:`attach_session_prefix` shares prefixes in multiples of this: whole blocks of every ratio's entries."""
        return math.lcm(*(ratio * CSA_INDEX_BLOCK_SIZE for ratio in self._paged_ratios))

    def attach_session_prefix(self, sid: int, donor: int, pos: int) -> None:
        """Start session ``sid`` (at position 0) from session ``donor``'s first ``pos`` positions, at ``pos``: its
        page-table rows map the blocks of ``donor``'s compressed entries before ``pos``, which the two sessions then
        share (:meth:`PagedKVManager.attach`), and its Engram history is a copy of ``donor``'s.

        Neither session writes a shared block again: ``pos`` is a multiple of :attr:`prefix_alignment`, so each
        appends past them, and before ``donor``'s position, so the rerun of its newest step
        (:meth:`end_session_at`) is past them too. Like :meth:`truncate_session` it leaves ``sid``'s ring and
        windows stale: only a prefill that rebuilds the window (:meth:`seed_prefill` with ``tails=False``, then
        :meth:`commit_prefill_state` from ``pos``) may follow. Call it with no step in flight.
        """
        paged = self._require_paged()
        for s in (sid, donor):
            if s not in self._slot_of:
                raise KeyError(f"no such session {s}")
        if sid == donor or self._session_pos[sid]:
            raise ValueError(f"session {sid} must be at position 0 to start from session {donor}")
        if pos <= 0 or pos % self.prefix_alignment or pos >= self._session_pos[donor]:
            raise ValueError(
                f"cannot share {pos} positions of session {donor} (at {self._session_pos[donor]}): a positive "
                f"multiple of {self.prefix_alignment} before its position"
            )
        self._wait_replays_dispatched()
        with self._cq_lock:
            with self._paged_lock:
                paged.attach(sid, donor, pos)
            self._write_page_tables()
        if self._engram_lookup is not None:
            history = self._engram_lookup.export_history(self._slot_of[donor], pos)
            self._engram_lookup.import_history(self._slot_of[sid], history)
        self._session_pos[sid] = pos

    def export_session(self, sid: int) -> SessionSnapshot:
        """Copy session ``sid``'s decode state at its position ``P`` into host memory, for :meth:`import_session`.

        A session's state is its slot of every ring and compressor window, the first ``P // ratio`` entries of each
        group's paged pools and its Engram history; everything else a step reads, it writes first (see
        :meth:`reset_session`). The pools are read from one stage per group, since every stage holding a group keeps
        the same entries. Reads only: the session can go on, or be reset. Call it with no step in flight.
        """
        self._require_paged()
        if sid not in self._slot_of:
            raise KeyError(f"no such session {sid}")
        self._wait_replays_dispatched()
        pos, slot, w = self._session_pos[sid], self._slot_of[sid], self.sliding_window

        def slot_rows(t: ttnn.Tensor, start: int, n: int) -> torch.Tensor:
            part = ttnn.slice(t, [0, 0, start, 0], [1, 1, start + n, t.shape[3]])
            rows = _replica_rows(part)
            if part.buffer_address() != t.buffer_address():  # a slice of all of ``t`` is ``t`` itself
                ttnn.deallocate(part)
            return rows

        rings, windows, entries = {}, {}, {}
        for sm in self.submeshes_io:
            for li in sm["layers"]:
                scache = sm["scaches"][li]
                rings[li] = slot_rows(scache.kv, slot * w, w)
                src = self._kv_source_of.get(li)
                if li == src and scache.win_kv is not None:
                    win_rows = _WIN_SLOT_ROWS if self._slotted else scache.win_kv.shape[2]
                    windows[li] = tuple(
                        slot_rows(t, slot * win_rows, win_rows) for t in (scache.win_kv, scache.win_gate)
                    )
                if src is None or src in entries or scache.comp_kv is None:
                    continue
                ratio = int(self.config.compress_ratios[src])
                if pos // ratio == 0:
                    continue
                kv, keys = self._gather_paged_entries(scache, self._paged_ratios[ratio].layer_type, sid, pos // ratio)
                entries[src] = (_replica_rows(kv), _replica_rows(keys))
                ttnn.deallocate(kv)
                ttnn.deallocate(keys)
        engram = self._engram_lookup.export_history(slot, pos) if self._engram_lookup is not None else None
        dspark_rings = None
        if self.dspark is not None:
            r_rows = self.dspark.ring_rows
            dspark_rings = [slot_rows(stage.ring, slot * r_rows, r_rows) for stage in self.dspark.stages]
        return SessionSnapshot(pos, rings, windows, entries, engram, dspark_rings)

    def import_session(self, sid: int, snapshot: SessionSnapshot) -> None:
        """Load ``snapshot`` (:meth:`export_session` of this model, from any session) into session ``sid``, which must
        be at position 0 (opened or reset), and move the session to the snapshot's position.

        Raises :class:`PagedCacheFull` when the pools cannot hold the snapshot's entries; the session keeps whatever
        blocks it grew, so reset it then. Call it with no step in flight.
        """
        self._require_paged()
        if sid not in self._slot_of:
            raise KeyError(f"no such session {sid}")
        if self._session_pos[sid]:
            raise ValueError(f"session {sid} is at {self._session_pos[sid]}: import into a session at position 0")
        pos = snapshot.pos
        if pos >= self._decode_max_seq:
            raise PagedCacheFull(f"a {pos}-token snapshot is past max_seq {self._decode_max_seq}")
        self._wait_replays_dispatched()
        if pos:
            self.ensure_session_capacity(pos - 1, sid)
        slot, w = self._slot_of[sid], self.sliding_window
        for sm in self.submeshes_io:
            device = sm["device"]
            mapper = ttnn.ReplicateTensorToMesh(device) if device.get_num_devices() > 1 else None

            def write_rows(dst: ttnn.Tensor, rows: torch.Tensor, start: int) -> None:
                if rows.shape[0] == dst.shape[2]:
                    host_to_device(rows.reshape(tuple(dst.shape)).float(), dst)
                    return
                src_rows = ttnn.from_torch(
                    rows.reshape(1, 1, *rows.shape).float(),
                    dtype=dst.dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=mapper,
                )
                ttnn.fill_cache(dst, src_rows, 0, update_idx=start)
                ttnn.deallocate(src_rows)

            written = set()
            for li in sm["layers"]:
                scache = sm["scaches"][li]
                write_rows(scache.kv, snapshot.rings[li], slot * w)
                src = self._kv_source_of.get(li)
                if li == src and scache.win_kv is not None:
                    for dst, rows in zip((scache.win_kv, scache.win_gate), snapshot.windows[li]):
                        write_rows(dst, rows, slot * rows.shape[0])
                if src is None or src in written or scache.comp_kv is None or src not in snapshot.entries:
                    continue
                written.add(src)
                ratio = int(self.config.compress_ratios[src])
                layer_type = self._paged_ratios[ratio].layer_type
                kv_host, keys_host = snapshot.entries[src]
                chunk_entries = 512 * CSA_INDEX_BLOCK_SIZE
                for start_entry in range(0, kv_host.shape[0], chunk_entries):
                    end_entry = min(start_entry + chunk_entries, kv_host.shape[0])
                    kv, keys = (
                        ttnn.from_torch(
                            rows[start_entry:end_entry]
                            .reshape(1, 1, end_entry - start_entry, rows.shape[-1])
                            .to(torch.bfloat16)
                            .contiguous(),
                            dtype=ttnn.bfloat16,
                            layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=device,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=mapper,
                        )
                        for rows in (kv_host, keys_host)
                    )
                    self._commit_paged_entries(scache, layer_type, sid, kv, keys, entry_offset=start_entry)
                    ttnn.deallocate(kv)
                    ttnn.deallocate(keys)
        self._session_pos[sid] = pos
        self._sync_dense_entries(sid)
        for sm in self.submeshes_io:
            ttnn.synchronize_device(sm["device"])
        if snapshot.dspark_rings is not None and self.dspark is not None:
            r_rows = self.dspark.ring_rows
            d_dev = self.dspark.device
            d_mapper = ttnn.ReplicateTensorToMesh(d_dev) if d_dev.get_num_devices() > 1 else None
            for stage, rows_t in zip(self.dspark.stages, snapshot.dspark_rings):
                if rows_t.shape[0] == stage.ring.shape[2]:
                    host_to_device(rows_t.reshape(tuple(stage.ring.shape)).float(), stage.ring)
                else:
                    src_rows = ttnn.from_torch(
                        rows_t.reshape(1, 1, *rows_t.shape).float(),
                        dtype=stage.ring.dtype,
                        layout=ttnn.TILE_LAYOUT,
                        device=d_dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=d_mapper,
                    )
                    ttnn.fill_cache(stage.ring, src_rows, 0, update_idx=slot * r_rows)
                    ttnn.deallocate(src_rows)
            ttnn.synchronize_device(d_dev)
        if snapshot.engram is not None and self._engram_lookup is not None:
            self._engram_lookup.import_history(slot, snapshot.engram)

    def _read_slot_state(self, sid: int):
        """``sid``'s slot-local state as host tensors: ``(rings, windows, engram, dspark_rings)`` of a snapshot at
        its position (the rows a session keeps outside the paged pools)."""
        pos, slot, w = self._session_pos[sid], self._slot_of[sid], self.sliding_window

        def slot_rows(t: ttnn.Tensor, start: int, n: int) -> torch.Tensor:
            part = ttnn.slice(t, [0, 0, start, 0], [1, 1, start + n, t.shape[3]])
            rows = _replica_rows(part)
            if part.buffer_address() != t.buffer_address():
                ttnn.deallocate(part)
            return rows

        rings, windows = {}, {}
        for sm in self.submeshes_io:
            for li in sm["layers"]:
                scache = sm["scaches"][li]
                rings[li] = slot_rows(scache.kv, slot * w, w)
                src = self._kv_source_of.get(li)
                if li == src and scache.win_kv is not None:
                    win_rows = _WIN_SLOT_ROWS if self._slotted else scache.win_kv.shape[2]
                    windows[li] = tuple(
                        slot_rows(t, slot * win_rows, win_rows) for t in (scache.win_kv, scache.win_gate)
                    )
        engram = self._engram_lookup.export_history(slot, pos) if self._engram_lookup is not None else None
        dspark_rings = None
        if self.dspark is not None:
            r_rows = self.dspark.ring_rows
            dspark_rings = [slot_rows(stage.ring, slot * r_rows, r_rows) for stage in self.dspark.stages]
        return rings, windows, engram, dspark_rings

    def _write_slot_state(self, sid: int, snapshot: DeviceParkedSnapshot) -> None:
        """Write ``snapshot``'s slot-local state into ``sid``'s slot and move the session to the snapshot's
        position; its page rows must already map the snapshot's blocks."""
        slot, w = self._slot_of[sid], self.sliding_window
        for sm in self.submeshes_io:
            device = sm["device"]
            mapper = ttnn.ReplicateTensorToMesh(device) if device.get_num_devices() > 1 else None

            def write_rows(dst: ttnn.Tensor, rows: torch.Tensor, start: int) -> None:
                if rows.shape[0] == dst.shape[2]:
                    host_to_device(rows.reshape(tuple(dst.shape)).float(), dst)
                    return
                src_rows = ttnn.from_torch(
                    rows.reshape(1, 1, *rows.shape).float(),
                    dtype=dst.dtype,
                    layout=ttnn.TILE_LAYOUT,
                    device=device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=mapper,
                )
                ttnn.fill_cache(dst, src_rows, 0, update_idx=start)
                ttnn.deallocate(src_rows)

            for li in sm["layers"]:
                scache = sm["scaches"][li]
                write_rows(scache.kv, snapshot.rings[li], slot * w)
                src = self._kv_source_of.get(li)
                if li == src and scache.win_kv is not None:
                    for dst, rows in zip((scache.win_kv, scache.win_gate), snapshot.windows[li]):
                        write_rows(dst, rows, slot * rows.shape[0])
        self._session_pos[sid] = snapshot.pos
        self._sync_dense_entries(sid)
        for sm in self.submeshes_io:
            ttnn.synchronize_device(sm["device"])
        if snapshot.dspark_rings is not None and self.dspark is not None:
            r_rows = self.dspark.ring_rows
            d_dev = self.dspark.device
            d_mapper = ttnn.ReplicateTensorToMesh(d_dev) if d_dev.get_num_devices() > 1 else None
            for stage, rows_t in zip(self.dspark.stages, snapshot.dspark_rings):
                if rows_t.shape[0] == stage.ring.shape[2]:
                    host_to_device(rows_t.reshape(tuple(stage.ring.shape)).float(), stage.ring)
                else:
                    src_rows = ttnn.from_torch(
                        rows_t.reshape(1, 1, *rows_t.shape).float(),
                        dtype=stage.ring.dtype,
                        layout=ttnn.TILE_LAYOUT,
                        device=d_dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=d_mapper,
                    )
                    ttnn.fill_cache(stage.ring, src_rows, 0, update_idx=slot * r_rows)
                    ttnn.deallocate(src_rows)
            ttnn.synchronize_device(d_dev)
        if snapshot.engram is not None and self._engram_lookup is not None:
            self._engram_lookup.import_history(slot, snapshot.engram)

    def _copy_paged_blocks(self, copies: list[tuple[str, int, int]]) -> None:
        """Copy physical block ``a`` into block ``b`` of every pool of ``group`` (compressed entries and index
        keys, on every stage holding the group), for each ``(group, a, b)`` of ``copies``."""
        if not copies:
            return
        block = CSA_INDEX_BLOCK_SIZE
        layer_types = {ratio: g.layer_type for ratio, g in self._paged_ratios.items()}
        for sm in self.submeshes_io:
            copied = set()
            for li in sm["layers"]:
                scache = sm["scaches"][li]
                src = self._kv_source_of.get(li)
                if src is None or src in copied or scache.comp_kv is None:
                    continue
                copied.add(src)
                group = layer_types[int(self.config.compress_ratios[src])]
                device = scache.idx_key_cache.device()
                dh, key_dim = scache.comp_kv.shape[3], scache.idx_key_cache.shape[3]
                for name, a, b in copies:
                    if name != group:
                        continue
                    kv = ttnn.slice(scache.comp_kv, [a, 0, 0, 0], [a + 1, 1, block, dh])
                    ttnn.experimental.slice_write(kv, scache.comp_kv, [b, 0, 0, 0], [b + 1, 1, block, dh], [1, 1, 1, 1])
                    ttnn.deallocate(kv)
                    keys = ttnn.slice(scache.idx_key_cache, [a, 0, 0, 0], [a + 1, 1, block, key_dim])
                    table = ttnn.from_torch(
                        torch.tensor([[b] + [0] * 7], dtype=torch.int32),
                        dtype=ttnn.int32,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(device) if device.get_num_devices() > 1 else None,
                    )
                    ttnn.experimental.paged_fill_cache(scache.idx_key_cache, keys, table, batch_idx=0)
                    ttnn.deallocate(table)
                    ttnn.deallocate(keys)

    def evict_session_to_device_park(self, sid: int) -> DeviceParkedSnapshot:
        """Evict ``sid`` from its slot and page table without freeing its KV cache blocks from device RAM."""
        paged = self._require_paged()
        if sid not in self._slot_of:
            raise KeyError(f"no such session {sid}")
        self._wait_replays_dispatched()
        pos = self._session_pos[sid]
        rings, windows, engram, dspark_rings = self._read_slot_state(sid)
        rows = paged.detach_session_rows(sid)
        self._covered_to.pop(sid, None)
        self._session_pos[sid] = 0
        self._spec_dirty.discard(self._slot_of[sid])
        self._write_page_tables()
        return DeviceParkedSnapshot(pos, rings, windows, rows, engram, dspark_rings)

    def reload_session_from_device_park(self, sid: int, snapshot: DeviceParkedSnapshot) -> None:
        """Reload a :class:`DeviceParkedSnapshot` into ``sid`` (which must be at position 0)."""
        paged = self._require_paged()
        if sid not in self._slot_of:
            raise KeyError(f"no such session {sid}")
        if self._session_pos[sid]:
            raise ValueError(f"session {sid} is at {self._session_pos[sid]}: reload into a session at position 0")
        self._wait_replays_dispatched()
        paged.attach_session_rows(sid, snapshot.rows)
        self._write_page_tables()
        self._write_slot_state(sid, snapshot)

    def capture_device_prefix(self, sid: int) -> DeviceParkedSnapshot:
        """Session ``sid``'s state at its position as a :class:`DeviceParkedSnapshot` that stays in device RAM: it
        shares the session's whole KV blocks and holds a copy of the block its entries end part-way through, so
        the session goes on (or is reset) while the snapshot keeps the prefix. Only the slot-local state (rings,
        windows, Engram history) is read to the host. :meth:`import_device_prefix` starts a session from it,
        :meth:`export_device_park` moves it to host RAM, :meth:`free_device_park` drops it. Raises
        :class:`PagedCacheFull` when the pools cannot spare the copied blocks. Call it with no step in flight."""
        paged = self._require_paged()
        if sid not in self._slot_of:
            raise KeyError(f"no such session {sid}")
        self._wait_replays_dispatched()
        pos = self._session_pos[sid]
        with self._paged_lock:
            rows, copies = paged.share_prefix_rows(sid, pos)
        try:
            self._copy_paged_blocks(copies)
            rings, windows, engram, dspark_rings = self._read_slot_state(sid)
        except BaseException:
            paged.free_detached_rows(rows)
            raise
        return DeviceParkedSnapshot(pos, rings, windows, rows, engram, dspark_rings)

    def import_device_prefix(self, sid: int, snapshot: DeviceParkedSnapshot) -> None:
        """Start session ``sid`` (at position 0) from a :meth:`capture_device_prefix` snapshot, which stays valid:
        ``sid`` shares its whole blocks and appends to a copy of its part-filled one. Raises
        :class:`PagedCacheFull` when the pools cannot spare that copy. Call it with no step in flight."""
        paged = self._require_paged()
        if sid not in self._slot_of:
            raise KeyError(f"no such session {sid}")
        if self._session_pos[sid]:
            raise ValueError(f"session {sid} is at {self._session_pos[sid]}: import into a session at position 0")
        if snapshot.pos >= self._decode_max_seq:
            raise PagedCacheFull(f"a {snapshot.pos}-token prefix is past max_seq {self._decode_max_seq}")
        self._wait_replays_dispatched()
        with self._cq_lock:
            with self._paged_lock:
                copies = paged.attach_prefix_rows(sid, snapshot.rows, snapshot.pos)
            self._covered_to.pop(sid, None)
            self._write_page_tables()
        self._copy_paged_blocks(copies)
        self._write_slot_state(sid, snapshot)

    def free_device_park(self, snapshot: DeviceParkedSnapshot) -> None:
        """Free the KV cache blocks held by a :class:`DeviceParkedSnapshot`."""
        self._require_paged().free_detached_rows(snapshot.rows)

    def export_device_park(self, snapshot: DeviceParkedSnapshot) -> SessionSnapshot:
        """Gather a :class:`DeviceParkedSnapshot`'s paged KV blocks to host RAM as a :class:`SessionSnapshot`
        and free its device KV blocks."""
        self._require_paged()
        self._wait_replays_dispatched()
        pos = snapshot.pos
        entries = {}
        for sm in self.submeshes_io:
            for li in sm["layers"]:
                scache = sm["scaches"][li]
                src = self._kv_source_of.get(li)
                if src is None or src in entries or scache.comp_kv is None:
                    continue
                ratio = int(self.config.compress_ratios[src])
                if pos // ratio == 0:
                    continue
                group = self._paged_ratios[ratio].layer_type
                page_row = snapshot.rows[group]
                kv, keys = self._gather_paged_entries_from_rows(scache, group, page_row, pos // ratio)
                entries[src] = (_replica_rows(kv), _replica_rows(keys))
                ttnn.deallocate(kv)
                ttnn.deallocate(keys)
        self.free_device_park(snapshot)
        return SessionSnapshot(pos, snapshot.rings, snapshot.windows, entries, snapshot.engram, snapshot.dspark_rings)

    # -- replay: every posted step is bound to the session resident when it was posted -- #
    def _has_image_token(self, token_id) -> bool:
        """Whether the step's tokens include an image-span row (an id past the vocabulary)."""
        return bool(self.image_rows) and any(t >= self.config.vocab_size for t in self._step_tokens(token_id))

    def replay_traced(self, pos: int, token_id=None) -> None:
        """V4's :meth:`~DeepSeekV4Model.replay_traced` for the resident session, which the step keeps:
        its packet (:meth:`write_step_packet`) and its capacity / position book-keeping
        (:meth:`_execute_traces`) are for that session even if another is activated meanwhile.

        The trace is chosen here, before the packet: the image one if ``token_id`` (what the step will be fed)
        holds an image token, else the text one. A step posted without its token, as a generated one is, cannot
        be fed an image token."""
        if not self._resident or None in self._resident:
            raise RuntimeError("call activate_sessions() before decoding")
        sid = self._resident[0]
        image = token_id is not None and self._has_image_token(token_id)
        if self._block_verify:
            self._use_server_rows(1)
        if self._eager_decode:
            self._packet_sids.append((sid, image))
            self._eager_pending.append((pos, sid))
            return
        if not self._traced_captured:
            raise RuntimeError("call decode_traced() once to capture the traces before replay_traced()")
        self._packet_sids.append((sid, image))
        if self._host is not None:
            # Book-keeping here; the host runtime's stage threads issue the replays.
            self._execute_traces((pos, sid, self._spec_hold_writes, image))
            return
        self._ensure_replay_thread()
        self._replay_queue.put((pos, sid, self._spec_hold_writes, image))

    def write_step_packet(self, token_id, pos: int) -> None:
        """Push the packet of the oldest posted step, in its session's slot (eager: then run it). An image token
        in a step posted with the text trace still gets its packet, as every posted step must, then raises."""
        sid, image = self._packet_sids.popleft()
        self._write_packet(token_id, pos, sid)
        if self._eager_decode:
            posted = self._eager_pending.popleft()
            assert posted == (pos, sid), f"eager decode: packet for {(pos, sid)}, but {posted} was posted next"
            self._execute_traces((pos, sid, False, self._has_image_token(token_id)))
        elif not image and self._has_image_token(token_id):
            raise RuntimeError(
                f"image token {token_id} at pos {pos} went to a step posted with the text trace, which ranks it with "
                "the text bias: pass the step's tokens to replay_traced / replay_traced_ahead"
            )

    def _execute_traces(self, step) -> None:
        """Replay the variant of ``step`` = ``(pos, sid, held, image)`` on every submesh, after growing that
        session's blocks for it (normally already done when it was posted). With a drafter, the drafter's
        receive of the step's row follows unless ``held`` (:meth:`spec_release_writes` queues it then)."""
        pos, sid, held, image = step
        self.ensure_session_capacity(pos, sid)
        self._session_pos[sid] = pos + 1
        variant = self._variant_key(pos, image)
        if self._eager_decode:
            self._run_eager_step(variant)
            return
        # A drafter on its own row receives each step's row in a trace of its own; one on the stage needs none.
        receives = self.dspark is not None and self.dspark.link is not None and not held
        if receives and "write_step" not in self._spec_tids:
            raise RuntimeError("the decode step sends the drafter its row: call capture_spec_traces() first")
        if self._host is not None:
            self._host.dispatch(self._host_variants[variant])
            if receives:
                # The drafter's row is no stage's: its queue is this thread's, as for spec_release_writes.
                with self._cq_lock:
                    ttnn.execute_trace(self.dspark.device, self._spec_tids["write_step"], cq_id=0, blocking=False)
            return
        with self._cq_lock:
            for sm in self.submeshes_io:
                ttnn.execute_trace(sm["device"], sm["tids"][variant], cq_id=0, blocking=False)
            if receives:
                ttnn.execute_trace(self.dspark.device, self._spec_tids["write_step"], cq_id=0, blocking=False)

    def _step_context(
        self,
        sm: dict,
        pkt: ttnn.Tensor,
        causal: bool,
        r2_pool: bool,
        r2_select: bool,
        image: bool = False,
        dense: frozenset[int] = frozenset(),
    ) -> dict:
        """Token, positions, RoPE rows and the SDPA bounds for one step: per-ratio ``sdpa_lengths`` with one
        user, else the per-ratio mask or ``cur_pos``.

        Pool and select tensors are built only for the ratios this variant actually runs, so a
        stage that ignores the r=2 bits has one op sequence across those variants. A ``dense`` ratio's select
        takes the slot's first ``dense_kv`` row (``dense_offset``, ``None`` with one slot) and the ``dense_kv`` row
        of the entry it writes (``dense_entry``) instead of ``index_pos``; with several slots its dense readers'
        ``sdpa_lengths`` carry ``dense_offset`` too (``dense_lengths``).
        """
        b = self._decode_batch
        if b == 1 and "rope_tables" in sm:
            return self._step_context_fused(sm, pkt, r2_pool, r2_select, image, dense)

        def field(i: int) -> ttnn.Tensor:  # packet int i as INT32 ROW_MAJOR [1]
            return ttnn.reshape(ttnn.slice(pkt, [0, 0, 0, i], [1, 1, 1, i + 1]), [1])

        token = ttnn.typecast(ttnn.reshape(ttnn.slice(pkt, [0, 0, 0, 0], [1, 1, 1, b]), [1, b]), ttnn.uint32)
        sliding_pos = field(1)
        compress_pos = field(2)
        pos_f = ttnn.typecast(ttnn.to_layout(ttnn.reshape(compress_pos, [1, 1, 1, b]), ttnn.TILE_LAYOUT), ttnn.float32)
        rope = {family: self._device_rope(inv, scale, pos_f) for family, (inv, scale) in sm["rope_invfreq"].items()}
        ctx = {
            "token": token,
            "sliding_pos": sliding_pos,
            "rope": rope,
            "sliding_curpos": None,
            "mask": {},
            "curpos": {},
            "win_slot": {},
            "win_prev": {},
            "win_rope": {},
            "entry": {},
            "index_pos": {},
            "dense_entry": {},
            "dense_offset": None,
            "dense_lengths": {},
            # Even one session's page table is not the identity (block 0 is ZERO_BLOCK), so the paged
            # ops always read the slot's row.
            "page_row": field(3),
            "ring_offset": None,
            "win_offset": None,
            # Image-span tokens (ids past the vocabulary) rank their experts with ``bias_vl``.
            "image_mask": self._step_image_mask(token, image),
        }
        win_base_f = None
        if self._slotted:
            ctx["ring_offset"], ctx["win_offset"] = field(4), field(5)
            if any(r > 1 for r in sm["kv_ratios"]):
                win_base_f = ttnn.typecast(
                    ttnn.to_layout(ttnn.reshape(ctx["win_offset"], [1, 1, 1, 1]), ttnn.TILE_LAYOUT), ttnn.float32
                )
        if b == 1:
            ctx["sdpa_lengths"] = {
                ratio: self._sdpa_lengths(pos_f, ratio, ctx["ring_offset"])
                for ratio in ([0] if sm["has_sliding"] else []) + list(sm["ratios"])
            }
        else:
            if sm["has_sliding"]:
                ctx["sliding_curpos"] = self._device_index(ttnn.clamp(pos_f, max=float(self.sliding_window - 1)))
            for ratio in sm["ratios"]:
                if causal:
                    ctx["curpos"][ratio] = self._compressed_curpos(pos_f, ratio)
                else:
                    ctx["mask"][ratio] = self._compressed_mask(sm["mask_idx"], pos_f, ratio)
        win_rows = self.spec_window_rows
        for ratio in sm["kv_ratios"]:
            if ratio > 1:
                ctx["win_slot"][ratio] = self._win_slot(pos_f, win_rows or ratio, base_f=win_base_f)
                if win_base_f is not None:
                    # The session's window slot of pos - 1, which compress_pool_decode pairs with.
                    rows_r = win_rows or ratio
                    ctx.setdefault("prev_slot", {})[ratio] = self._win_slot(
                        ttnn.add(pos_f, float(rows_r - 1)), rows_r, base_f=win_base_f
                    )
            if ratio > 1 and win_rows and r2_pool:
                prev = ttnn.add(pos_f, float(win_rows - 1))
                prev = ttnn.subtract(
                    prev, ttnn.multiply(ttnn.floor(ttnn.multiply(prev, 1.0 / win_rows)), float(win_rows))
                )
                ctx["win_prev"][ratio] = ttnn.typecast(ttnn.eq(sm["win_cols"], prev), ttnn.bfloat16)
            if ratio == 1 or (ratio == 2 and r2_pool):
                if ratio == 1 and "compress" in rope:
                    # The window row sits at pos itself: the compress family's rows of this step.
                    cos_win, sin_win, _ = rope["compress"]
                else:
                    win_pos = ttnn.add(pos_f, float(1 - ratio))
                    inv, scale = sm["rope_invfreq"]["compress"]
                    cos_win, sin_win, _ = self._device_rope(inv, scale, win_pos)
                ctx["win_rope"][ratio] = (cos_win, sin_win)
                ctx["entry"][ratio] = self._entry_index(pos_f, ratio)
        for ratio in sm["row_ratios"]:
            if ratio not in ctx["entry"] and (ratio == 1 or (ratio == 2 and r2_pool)):
                ctx["entry"][ratio] = self._entry_index(pos_f, ratio)
        dense_base_f = None
        if dense and self._slotted:
            slot_f = ttnn.typecast(
                ttnn.to_layout(ttnn.reshape(ctx["page_row"], [1, 1, 1, 1]), ttnn.TILE_LAYOUT), ttnn.float32
            )
            dense_base_f = ttnn.multiply(slot_f, float(self.config.index_topk))
            ctx["dense_offset"] = self._device_index(dense_base_f)
            if b == 1:
                offset = ttnn.reshape(ctx["dense_offset"], [1, 1, 1, 1])
                ctx["dense_lengths"] = {
                    ratio: ttnn.concat([ctx["sdpa_lengths"][ratio], offset], dim=-1) for ratio in dense
                }
        for ratio in sm["index_ratios"]:
            if ratio in dense:
                if ratio in ctx["entry"]:
                    ctx["dense_entry"][ratio] = (
                        ctx["entry"][ratio]
                        if dense_base_f is None
                        else self._device_index(ttnn.add(ttnn.floor(ttnn.multiply(pos_f, 1.0 / ratio)), dense_base_f))
                    )
            elif ratio == 1 or (ratio == 2 and r2_select):
                ctx["index_pos"][ratio] = self._index_position(pos_f, ratio)
        if sm.get("taps"):
            ctx["stash_slot"] = self._win_slot(pos_f, self.dspark.stash_rows)
        return ctx

    def _step_context_fused(
        self,
        sm: dict,
        pkt: ttnn.Tensor,
        r2_pool: bool,
        r2_select: bool,
        image: bool,
        dense: frozenset[int],
    ) -> dict:
        """:meth:`_step_context` of one user from one ``decode_step_context`` program: the same tensors, as the
        packet's integer terms (fields 0 token, 1 sliding pos, 2 pos, 3 page row, 4 ring offset, 5 window offset)
        and the stage's RoPE tables. Only the speculative window's ``win_prev`` one-hot still runs as device ops."""
        window, topk = self.sliding_window, self.config.index_topk
        slotted = self._slotted
        sb = StepContextBuilder(pkt, sm["rope_tables"])
        sb.add_int("token", [1, 1], [term(0)], ttnn.uint32)
        sb.add_int("sliding_pos", [1], [term(1)])
        sb.add_int("page_row", [1], [term(3)])
        if slotted:
            sb.add_int("ring_offset", [1], [term(4)])
            sb.add_int("win_offset", [1], [term(5)])
        for family in sm["rope_tables"]:
            sb.add_rope(("rope", family), family, 2)

        def lengths_terms(ratio: int) -> list:
            selected = term(2, pre_add=1, mode="div", div=ratio, clamp_max=topk) if ratio else term(-1, mul=0)
            return [term(2, pre_add=1, clamp_max=window), selected] + ([term(4)] if slotted else [])

        length_ratios = ([0] if sm["has_sliding"] else []) + list(sm["ratios"])
        for ratio in length_ratios:
            t = lengths_terms(ratio)
            sb.add_int(("lengths", ratio), [1, 1, 1, len(t)], t)
        win_rows = self.spec_window_rows
        win_base = slotted and any(r > 1 for r in sm["kv_ratios"])
        entry_ratios = []
        win_prev_ratios = []
        for ratio in sm["kv_ratios"]:
            if ratio > 1:
                sb.add_int(
                    ("win_slot", ratio),
                    [1],
                    [term(2, mode="mod", div=win_rows or ratio, add_field=5 if win_base else -1)],
                )
                if win_rows or win_base:
                    # The window slot of pos - 1 (a speculative window's, or in the session's slot), which
                    # compress_pool_decode pairs with.
                    rows_r = win_rows or ratio
                    sb.add_int(
                        ("prev_slot", ratio),
                        [1],
                        [term(2, pre_add=rows_r - 1, mode="mod", div=rows_r, add_field=5 if win_base else -1)],
                    )
            if ratio > 1 and win_rows and r2_pool and win_base:
                win_prev_ratios.append(ratio)
            if ratio == 1 or (ratio == 2 and r2_pool):
                if ratio != 1:
                    sb.add_rope(("win_rope", ratio), "compress", 2, 1 - ratio)
                entry_ratios.append(ratio)
        for ratio in sm["row_ratios"]:
            if ratio not in entry_ratios and (ratio == 1 or (ratio == 2 and r2_pool)):
                entry_ratios.append(ratio)
        for ratio in entry_ratios:
            sb.add_int(("entry", ratio), [1], [term(2, mode="div", div=ratio)])
        dense_slotted = bool(dense) and slotted
        if dense_slotted:
            sb.add_int("dense_offset", [1], [term(3, mul=topk)])
            for ratio in dense:
                t = lengths_terms(ratio) + [term(3, mul=topk)]
                sb.add_int(("dense_lengths", ratio), [1, 1, 1, len(t)], t)
        for ratio in sm["index_ratios"]:
            if ratio in dense:
                if ratio in entry_ratios and dense_slotted:
                    sb.add_int(("dense_entry", ratio), [1], [term(2, mode="div", div=ratio, add_field=3, add_mul=topk)])
            elif ratio == 1 or (ratio == 2 and r2_select):
                sb.add_int(
                    ("index_pos", ratio),
                    [1],
                    [term(2, pre_add=1, mode="div", div=ratio, mul=_SELECT_KV_RATE, post_add=-1)],
                )
        if sm.get("taps"):
            sb.add_int("stash_slot", [1], [term(2, mode="mod", div=self.dspark.stash_rows)])
        out = sb.run()

        ctx = {
            "token": out["token"],
            "sliding_pos": out["sliding_pos"],
            "rope": {family: out[("rope", family)] for family in sm["rope_tables"]},
            "sliding_curpos": None,
            "mask": {},
            "curpos": {},
            "win_slot": {r: out[("win_slot", r)] for r in sm["kv_ratios"] if r > 1},
            "prev_slot": {r: out[("prev_slot", r)] for r in sm["kv_ratios"] if ("prev_slot", r) in out},
            "win_prev": {},
            "win_rope": {},
            "entry": {r: out[("entry", r)] for r in entry_ratios},
            "index_pos": {},
            "dense_entry": {},
            "dense_offset": out.get("dense_offset"),
            "dense_lengths": {},
            "page_row": out["page_row"],
            "ring_offset": out.get("ring_offset"),
            "win_offset": out.get("win_offset"),
            "image_mask": self._step_image_mask(out["token"], image),
            "sdpa_lengths": {ratio: out[("lengths", ratio)] for ratio in length_ratios},
        }
        for ratio in sm["kv_ratios"]:
            if ratio == 1 or (ratio == 2 and r2_pool):
                cos, sin, _ = out[("rope", "compress")] if ratio == 1 else out[("win_rope", ratio)]
                ctx["win_rope"][ratio] = (cos, sin)
        if dense_slotted:
            ctx["dense_lengths"] = {ratio: out[("dense_lengths", ratio)] for ratio in dense}
        for ratio in sm["index_ratios"]:
            if ratio in dense:
                if ratio in entry_ratios:
                    ctx["dense_entry"][ratio] = out[("dense_entry", ratio)] if dense_slotted else ctx["entry"][ratio]
            elif ratio == 1 or (ratio == 2 and r2_select):
                ctx["index_pos"][ratio] = out[("index_pos", ratio)]
        if sm.get("taps"):
            ctx["stash_slot"] = out["stash_slot"]
        if win_prev_ratios:
            pos = ttnn.reshape(ttnn.slice(pkt, [0, 0, 0, 2], [1, 1, 1, 3]), [1, 1, 1, 1])
            pos_f = ttnn.typecast(ttnn.to_layout(pos, ttnn.TILE_LAYOUT), ttnn.float32)
            for ratio in win_prev_ratios:
                prev = ttnn.add(pos_f, float(win_rows - 1))
                prev = ttnn.subtract(
                    prev, ttnn.multiply(ttnn.floor(ttnn.multiply(prev, 1.0 / win_rows)), float(win_rows))
                )
                ctx["win_prev"][ratio] = ttnn.typecast(ttnn.eq(sm["win_cols"], prev), ttnn.bfloat16)
        return ctx

    def _compressed_mask(self, idx: ttnn.Tensor, pos_f: ttnn.Tensor, ratio: int) -> ttnn.Tensor:
        """Additive mask ``[1, 1, 1, window + index_topk]``: valid on ``[0, pos]`` and on the selected rows."""
        selected = ttnn.clamp(self._group_count(pos_f, ratio), max=float(self.config.index_topk))
        window = float(self.sliding_window)
        ring_hole = ttnn.multiply(ttnn.gt(idx, pos_f), ttnn.lt(idx, window))
        past = ttnn.ge(idx, ttnn.add(window, selected))
        return ttnn.typecast(ttnn.multiply(ttnn.add(ring_hole, past), _MASK_NEG), ttnn.bfloat16)

    def _sdpa_lengths(self, pos_f: ttnn.Tensor, ratio: int, ring_offset: Optional[ttnn.Tensor]) -> ttnn.Tensor:
        """INT32 ROW_MAJOR ``[1, 1, 1, 2 or 3]``: ``flash_mqa_decode``'s valid ring rows and selected rows, then
        ``ring_offset`` (the session slot's first ring row) when given."""
        ring = ttnn.clamp(ttnn.add(pos_f, 1.0), max=float(self.sliding_window))
        if ratio:
            selected = ttnn.clamp(self._group_count(pos_f, ratio), max=float(self.config.index_topk))
        else:
            selected = ttnn.multiply(pos_f, 0.0)
        parts = [ttnn.to_layout(ttnn.typecast(t, ttnn.int32), ttnn.ROW_MAJOR_LAYOUT) for t in (ring, selected)]
        if ring_offset is not None:
            parts.append(ttnn.reshape(ring_offset, [1, 1, 1, 1]))
        return ttnn.concat(parts, dim=-1)

    def _compressed_curpos(self, pos_f: ttnn.Tensor, ratio: int) -> ttnn.Tensor:
        selected = ttnn.clamp(self._group_count(pos_f, ratio), max=float(self.config.index_topk))
        return self._device_index(ttnn.add(selected, float(self.sliding_window - 1)))

    def _group_count(self, pos_f: ttnn.Tensor, ratio: int) -> ttnn.Tensor:
        """``(pos + 1) // ratio``, the closed groups at this position."""
        return ttnn.floor(ttnn.multiply(ttnn.add(pos_f, 1.0), 1.0 / ratio))

    def _entry_index(self, pos_f: ttnn.Tensor, ratio: int) -> ttnn.Tensor:
        return self._device_index(ttnn.floor(ttnn.multiply(pos_f, 1.0 / ratio)))

    def _win_slot(self, pos_f: ttnn.Tensor, ratio: int, base_f: Optional[ttnn.Tensor] = None) -> ttnn.Tensor:
        """``pos % ratio``, plus the FP32 ``[1, 1, 1, 1]`` ``base_f`` row when given."""
        quot = ttnn.floor(ttnn.multiply(pos_f, 1.0 / ratio))
        slot = ttnn.subtract(pos_f, ttnn.multiply(quot, float(ratio)))
        if base_f is not None:
            slot = ttnn.add(slot, base_f)
        return self._device_index(slot)

    def _index_position(self, pos_f: ttnn.Tensor, ratio: int) -> ttnn.Tensor:
        """``4 * n - 1``: the select op counts ``(cur_pos + 1) // 4`` keys."""
        n = self._group_count(pos_f, ratio)
        return self._device_index(ttnn.subtract(ttnn.multiply(n, float(_SELECT_KV_RATE)), 1.0))

    def _attention_inputs(
        self,
        attn,
        ctx: dict,
        causal: bool,
        r2_pool: bool,
        r2_select: bool,
        two_level: bool = False,
        split: frozenset[int] = frozenset(),
        dense: frozenset[int] = frozenset(),
    ) -> dict:
        ratio = attn.compress_ratio
        cos, sin, neg_sin = ctx["rope"]["main" if ratio == 0 else "compress"]
        inputs = {
            "cos": cos,
            "sin": sin,
            "neg_sin": neg_sin,
            "sliding_pos": ctx["sliding_pos"],
            "ring_offset": ctx["ring_offset"],
        }
        lengths = ctx.get("sdpa_lengths")
        if ratio == 0:
            if lengths is not None:
                inputs["sdpa_lengths"] = lengths[0]
            else:
                inputs["sdpa_cur_pos"] = ctx["sliding_curpos"]
            return inputs
        inputs["page_row"] = ctx["page_row"]
        reads_dense = ratio in dense and attn.layer_idx in self._dense_readers
        if reads_dense:
            inputs["dense"] = True
        if attn.is_kv_source:
            pool = ratio == 1 or (ratio == 2 and r2_pool)
            inputs["pool"] = pool
            if ratio > 1:
                inputs["win_slot"] = ctx["win_slot"][ratio]
                inputs["win_prev"] = ctx["win_prev"].get(ratio)
                inputs["win_offset"] = ctx["win_offset"]
                if ctx.get("prev_slot", {}).get(ratio) is not None:
                    inputs["prev_slot"] = ctx["prev_slot"][ratio]
            if pool:
                inputs["cos_win"], inputs["sin_win"] = ctx["win_rope"][ratio]
                inputs["entry"] = ctx["entry"][ratio]
        if attn.is_index_source and (ratio == 1 or (ratio == 2 and r2_select)):
            inputs["select"] = True
            if ratio in dense:
                inputs["dense_offset"] = ctx["dense_offset"]
                inputs["dense_entry"] = ctx["dense_entry"].get(ratio)
                inputs["dense_fill"] = attn.layer_idx in self._dense_fillers
            else:
                inputs["index_pos"] = ctx["index_pos"][ratio]
                inputs["split_keys"] = attn.layer_idx in split
            if attn.layer_idx in self._row_writers and (ratio == 1 or r2_pool):
                inputs["received_entry"] = ctx["entry"][ratio]
            if two_level and attn.layer_idx in self._candidate_layers:
                inputs["candidates"] = True
                inputs["build_pool"] = attn.layer_idx in self._pool_builders
        if lengths is not None:
            inputs["sdpa_lengths"] = ctx["dense_lengths"].get(ratio, lengths[ratio]) if reads_dense else lengths[ratio]
        elif causal:
            inputs["sdpa_cur_pos"] = ctx["curpos"][ratio]
        else:
            inputs["mask"] = ctx["mask"][ratio]
        return inputs

    def _collapse_streams(self, streams: ttnn.Tensor, pre_mix: ttnn.Tensor) -> ttnn.Tensor:
        """``sum_j pre_mix[j] * streams[j]`` in fp32, one stream at a time.

        A ``ttnn.sum`` over ``hc`` (4) in a tile would add the tile's padding. The ROW_MAJOR sharded
        streams are tiled in DRAM first. The result is ``[B, S, 1, D]`` bf16, the final norm's input;
        ``pre_mix`` is ``[B, S, 1, hc]`` or one ``[1, 1, 1, hc]`` row for all of them.
        """
        batch, s, hc, hidden = streams.shape
        wb, ws = pre_mix.shape[0], pre_mix.shape[1]
        streams = ttnn.to_layout(ttnn.to_memory_config(streams, ttnn.DRAM_MEMORY_CONFIG), ttnn.TILE_LAYOUT)
        streams_f = ttnn.typecast(streams, ttnn.float32)
        weights = ttnn.typecast(pre_mix, ttnn.float32)
        total = None
        for j in range(hc):
            row = ttnn.slice(streams_f, [0, 0, j, 0], [batch, s, j + 1, hidden])
            weight = ttnn.slice(weights, [0, 0, 0, j], [wb, ws, 1, j + 1])
            term = ttnn.multiply(row, weight)
            total = term if total is None else ttnn.add(total, term)
        return ttnn.typecast(total, ttnn.bfloat16)

    def _collapse_row(self, streams: ttnn.Tensor, pre_mix: ttnn.Tensor) -> ttnn.Tensor:
        """:meth:`_collapse_streams` of one row (``streams [1, 1, hc, D]``, ``pre_mix [1, 1, 1, hc]`` TILE) as one
        ``[1, hc] @ [hc, D]`` matmul accumulated in fp32, as the hyper-connection op collapses: tilizing pads the
        streams with zero rows, so ``pre_mix``'s padding columns add nothing."""
        if (
            tuple(streams.shape)[:2] != (1, 1)
            or tuple(pre_mix.shape)[:3] != (1, 1, 1)
            or pre_mix.layout != ttnn.TILE_LAYOUT
        ):
            return self._collapse_streams(streams, pre_mix)
        if streams.layout != ttnn.TILE_LAYOUT:
            if streams.is_sharded():
                streams = ttnn.to_memory_config(streams, ttnn.DRAM_MEMORY_CONFIG)
            streams = ttnn.to_layout(streams, ttnn.TILE_LAYOUT)
        return ttnn.matmul(
            pre_mix,
            streams,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=ttnn.init_device_compute_kernel_config(
                streams.device().arch(),
                math_fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            ),
        )

    def _decode_submesh_static(
        self,
        sm: dict,
        pool_flags: dict[int, bool],
        causal: bool,
        index_sparse: tuple = (0, frozenset(), False, frozenset()),
    ) -> ttnn.Tensor:
        """One submesh's layers for this variant. ``index_sparse`` is the ``(select mode, split layers, image,
        dense ratios)`` of :meth:`_variant_key`.

        Entering a stage receives streams, the packet, ``pre_mix`` and the shared KV groups, in
        that order. Leaving sends the same. The global-last layer collapses, normalises, applies
        ``lm_head`` and pushes the logits out the D2H socket. With a drafter, the output stage stashes the
        stream means at its target layers and, after the last, sends them to the drafter
        (:meth:`_send_step_row`), then, for a device accept, its logits (:meth:`_send_step_logits`).
        """
        r2_pool = bool(pool_flags.get(2, False))
        mode, split, image, dense = index_sparse
        dense = dense.intersection(sm["index_ratios"])
        r2_select = bool(mode)
        two_level = mode == 2
        stage = sm["index"]
        ids = self.layer_submesh_ids
        streams = None
        pre_mix = None
        pkt = None
        ctx = None
        out = None
        persistent = {sm.get("pre_mix_init"), sm.get("pre_mix_in")}
        tapped = {}
        for li in sm["layers"]:
            layer = self.layers[li]
            is_first = li == 0
            is_last = li == self.num_layers - 1
            recv = li > 0 and ids[li - 1] != stage
            if self.use_prefetcher:
                # One layer ahead: a run's first layer is queued before its receive blocks,
                # and each layer queues its successor on this stage before decoding. Every ring
                # is a FIFO consumed in layer order, so a request may only follow its layer's
                # predecessors' -- which holds since each layer is queued exactly once, in order.
                if is_first or recv:
                    attn = layer.self_attn
                    ratio = attn.compress_ratio
                    select = attn.is_index_source and (ratio == 1 or (ratio == 2 and r2_select))
                    layer.prefetch_weights(
                        one_row=self._decode_batch == 1, fused_qkv=fused_qkv_step(select, ratio in dense)
                    )
                if not is_last and ids[li + 1] == stage:
                    nxt = self.layers[li + 1]
                    attn = nxt.self_attn
                    ratio = attn.compress_ratio
                    select = attn.is_index_source and (ratio == 1 or (ratio == 2 and r2_select))
                    nxt.prefetch_weights(
                        one_row=self._decode_batch == 1, fused_qkv=fused_qkv_step(select, ratio in dense)
                    )
            if is_first:
                pkt = sm["pkt"]
                ttnn.experimental.recv_async_h2d(pkt, self._pkt_socket)
                if self.tp_size > 1:
                    pkt = ttnn.broadcast(pkt, ttnn.MeshCoordinate(0, 0), cluster_axis=1, topology=CCL_TOPOLOGY)
            elif recv:
                _, receiver = self.submesh_socket_pairs[(ids[li - 1], stage)]
                ttnn.experimental.recv_direct_async(sm["streams_in"], receiver)
                ttnn.experimental.recv_direct_async(sm["pkt_in"], receiver)
                ttnn.experimental.recv_direct_async(sm["pre_mix_in"], receiver)
                _, recv_caches = self._cache_handoff[(ids[li - 1], stage)]
                for cache in recv_caches:
                    ttnn.experimental.recv_direct_async(cache, receiver)
                pkt = sm["pkt_in"]
                streams = ttnn.to_memory_config(sm["streams_in"], sm["streams_memory_config"])
                pre_mix = sm["pre_mix_in"]
            if ctx is None:
                ctx = self._step_context(sm, pkt, causal, r2_pool, r2_select, image and sm["routes_images"], dense)
            if is_first:
                with _region("EMBED"):
                    embedded = ttnn.embedding(
                        ctx["token"], self.embed_tokens.embedding_weight, layout=ttnn.ROW_MAJOR_LAYOUT
                    )
                hidden = embedded.shape[-1]
                streams = ttnn.repeat(
                    ttnn.reshape(embedded, [self._decode_batch, 1, 1, hidden]),
                    ttnn.Shape([1, 1, self.config.hc_mult, 1]),
                    memory_config=sm["streams_memory_config"],
                )
                pre_mix = sm["pre_mix_init"]
            if li in sm.get("taps", {}):
                # The stream mean as one fp32-accumulated matmul (the ops of _collapse_streams take ~80 us a tap).
                row = self._collapse_row(streams, sm["tap_weights"])
                b, hidden = row.shape[0], row.shape[-1]
                row = ttnn.reshape(ttnn.to_layout(row, ttnn.ROW_MAJOR_LAYOUT), [1, 1, b, hidden])
                for j, piece in enumerate(sm["taps"][li]):
                    w = piece.shape[-1]
                    part = ttnn.slice(row, [0, 0, 0, j * w], [1, 1, b, (j + 1) * w])
                    _update_cache_at(piece, _one_row_per_user(part), ctx["stash_slot"])
                tapped[li] = ttnn.to_memory_config(row, ttnn.DRAM_MEMORY_CONFIG)
                if len(tapped) == len(sm["taps"]):
                    self._send_step_row(tapped, sm["taps"], pkt)
            # The next layer can take this one's FFN mix as a PendingMix when nothing else reads the streams first:
            # it decodes on this stage and taps nothing.
            defer_mix = not is_last and ids[li + 1] == stage and li + 1 not in sm.get("taps", {})
            streams, pre_mix = layer.decode(
                streams,
                pre_mix,
                sm["scaches"][li],
                image_mask=ctx["image_mask"],
                defer_mix=defer_mix,
                **self._attention_inputs(layer.self_attn, ctx, causal, r2_pool, r2_select, two_level, split, dense),
            )
            if is_last:
                hidden = self.norm(self._collapse_row(streams, pre_mix))
                if self.device_sampler is not None:
                    hidden = self.device_sampler(self._lm_head_traced.linear(hidden))
                elif self._lm_head_traced is not None:
                    hidden = self._lm_head_traced(hidden)
                out = hidden
                self._send_output(out)
                if "taps" in sm and self.spec_device_accept:
                    self._send_step_logits(out)
            elif ids[li + 1] != stage:
                sender, _ = self.submesh_socket_pairs[(stage, ids[li + 1])]
                streams_rm = ttnn.to_memory_config(streams, ttnn.DRAM_MEMORY_CONFIG)
                pre_send = ttnn.to_memory_config(pre_mix, ttnn.DRAM_MEMORY_CONFIG)
                ttnn.experimental.send_direct_async(streams_rm, sender)
                ttnn.experimental.send_direct_async(pkt, sender)
                ttnn.experimental.send_direct_async(pre_send, sender)
                send_caches, _ = self._cache_handoff[(stage, ids[li + 1])]
                for cache in send_caches:
                    ttnn.experimental.send_direct_async(cache, sender)
                streams.deallocate()
                streams_rm.deallocate()
                if pre_mix not in persistent and pre_mix is not pre_send:
                    pre_mix.deallocate()
                if pre_send not in persistent:
                    pre_send.deallocate()
        return out if out is not None else streams

    # -- prefill: the decode stages, experts and Engram lookup; the decode caches as its state -- #
    def build_prefill(self, rope: dict, lm_head=None, kv_only: bool = False, **kwargs) -> DeepSeekV41PrefillModel:
        """Build the :class:`DeepSeekV41PrefillModel` on this model's stages.

        Every prefill layer lives on its decode layer's submesh and reads that layer's routed experts in
        place. The embedding table, ``lm_head`` (when given), the D2D socket pairs and the Engram host
        lookup are shared too, so a prefill and the decode steps after it hash one token history.
        ``kwargs`` go to the prefill constructor.

        ``kv_only`` builds only the layers up to the last kv source (the prefill model's ``kv_only`` mode), on
        the stages that hold them, and no head (``lm_head`` is ignored). :meth:`commit_prefill_state` then fills
        the shared compressed KV and the rings of those layers; the caller replays the last ``sliding_window``
        prompt tokens through decode to fill the other layers' rings and get the logits.

        With ``prefill_layer_submesh_ids`` (see the class docstring) the ``kv_only`` model is placed by it instead:
        a layer moved off its decode stage reads the copy of its routed experts and Engram rows sockets built
        there, and the other layers share as above. It requires ``kv_only``.

        Call it after :meth:`prepare_static_decode` (which builds the Engram lookup) and before the decode
        traces are captured.
        """
        if self._decode_max_seq is None:
            raise RuntimeError("call prepare_static_decode() before build_prefill()")
        n = self.num_layers
        if kv_only:
            n = max(i for i in self.config.kv_source_layer_ids if i < self.num_layers) + 1
            lm_head = None
        layer_devices = self.layer_devices[:n]
        prefill_moe = None
        if self.moe_server is not None:
            # persistent_moe: the stage holds no MoE. Every prefill layer's MoE runs on the persistent TP12 prefill
            # MoE, built over the decode server's own blocks (their weights read in place) and time-shared with it:
            # the prefill model stops the decode server for each prompt and relaunches it after.
            if not self._owns_moe_server:
                # A shared server (several instances): its prefill MoE, built with it, every instance a requester.
                self._prefill_moe = getattr(self.moe_server, "prefill_moe", None)
                if self._prefill_moe is None:
                    raise ValueError("the shared persistent MoE has no prefill MoE: launch it with prefill=True")
            if self._prefill_moe is None:
                self._prefill_moe = PersistentPrefillMoE(
                    self.moe_mesh,
                    [self.submeshes[0]],
                    {li: self._server_moes[li] for li in range(self.num_layers)},
                    decode=self.moe_server,
                )
            prefill_moe = self._prefill_moe
            experts = None
        else:
            experts = [layer.mlp.experts for layer in self.layers[:n]]
        if self.prefill_layer_submesh_ids is not None:
            if not kv_only:
                raise ValueError("the model was built with prefill_layer_submesh_ids, a KV-only prefill placement")
            layer_devices = [self.submeshes[s] for s in self.prefill_layer_submesh_ids]
            experts = [self._prefill_experts.get(li, experts[li]) for li in range(n)]
        self.prefill_model = DeepSeekV41PrefillModel(
            self.config,
            self.loader,
            self.first_device,
            rope,
            num_layers=n,
            tp_size=self.tp_size,
            layer_devices=layer_devices,
            engram_lookup=self._engram_lookup,
            experts=experts,
            embedding_weight=self.embed_tokens.embedding_weight,
            lm_head=lm_head,
            kv_only=kv_only,
            image_rows=self.image_rows,
            balance_dram_banks=self.balance_dram_banks,
            moe_server=prefill_moe,
            **kwargs,
        )
        # Each receiver FIFO is permanent L1 on its stage, so a second set would cost prefill's ops that room.
        self.prefill_model.shared_socket_pairs = {
            (id(self.submeshes[from_id]), id(self.submeshes[to_id])): pair
            for (from_id, to_id), pair in self.submesh_socket_pairs.items()
        }
        # Same for the Engram rows FIFOs (one per device of the stage, ~100 KB of a TP4 stage's L1 per layer).
        self.prefill_model.shared_engram_sockets = {
            li: self._prefill_engram_sockets.get(li, layer.engram.sockets)
            for li, layer in enumerate(self.layers)
            if layer.engram is not None
        }
        self.prefill_model.keep_decode_prefetcher = bool(self._prefetch_buffers_by_device)
        return self.prefill_model

    def _init_migration_sockets(self, n: int) -> None:
        """Open directed L1-handshake sockets for on-device TT-Fabric KV cache migration across stages."""
        edges: set[tuple[int, int]] = set()
        kv_layers = max((i for i in self.config.kv_source_layer_ids if i < n), default=-1) + 1
        prefill_ids = (
            self.prefill_layer_submesh_ids if self.prefill_layer_submesh_ids is not None else self.layer_submesh_ids
        )
        for li in range(kv_layers):
            p_stage, d_stage = prefill_ids[li], self.layer_submesh_ids[li]
            if p_stage != d_stage:
                edges.add((p_stage, d_stage))
                edges.add((d_stage, p_stage))
        for src in self.config.kv_source_layer_ids:
            if src >= n:
                continue
            p_stage = prefill_ids[src]
            for chain in self._migration_chains(src, p_stage, n):
                for u, v in zip(chain, chain[1:]):
                    edges.add((u, v))
                    edges.add((v, u))
            d_stages = {
                self.layer_submesh_ids[li]
                for li in range(n)
                if self._kv_source_of.get(li) == src and li in self.config.index_source_layer_ids
            }
            for d_stage in d_stages:
                if d_stage != p_stage:
                    edges.add((d_stage, p_stage))
                    edges.add((p_stage, d_stage))

        if not edges:
            return
        grid = self.submeshes[0].compute_with_storage_grid_size()
        reserved = {(0, y) for y in range(min(7, grid.y))} | {(grid.x - 1, grid.y - 1)}
        candidates = [(x, y) for y in range(grid.y) for x in range(grid.x) if (x, y) not in reserved]
        used_per_stage: dict[int, set[tuple[int, int]]] = {s: set() for s in range(self.num_submeshes)}

        def alloc_cores(stage: int, count: int) -> list[ttnn.CoreCoord]:
            used = used_per_stage[stage]
            picked = []
            for xy in candidates:
                if xy not in used:
                    used.add(xy)
                    picked.append(ttnn.CoreCoord(*xy))
                    if len(picked) == count:
                        return picked
            raise RuntimeError(f"stage {stage}: ran out of cores for migration sockets")

        sock_mem = ttnn.SocketMemoryConfig(ttnn.BufferType.L1, 128)
        for src_stage, dst_stage in sorted(edges):
            src_sm, dst_sm = self.submeshes[src_stage], self.submeshes[dst_stage]
            src_fn = src_sm.get_fabric_node_id(ttnn.MeshCoordinate(0, 0))
            dst_fn = dst_sm.get_fabric_node_id(ttnn.MeshCoordinate(0, 0))
            fwd_links = ttnn.get_forwarding_link_indices(self.device, src_fn, dst_fn)
            rev_links = ttnn.get_forwarding_link_indices(self.device, dst_fn, src_fn)
            n_links = min(len(fwd_links), len(rev_links))
            if not n_links:
                continue
            conns_per_chip = min(2, n_links)
            s_cores = alloc_cores(src_stage, conns_per_chip)
            r_cores = alloc_cores(dst_stage, conns_per_chip)
            connections = [
                ttnn.SocketConnection(ttnn.MeshCoreCoord(coord, sc), ttnn.MeshCoreCoord(coord, rc))
                for coord in ttnn.MeshCoordinateRange(src_sm.shape)
                for sc, rc in zip(s_cores, r_cores)
            ]
            self._migration_sockets[(src_stage, dst_stage)] = ttnn.create_socket_pair(
                src_sm, dst_sm, ttnn.SocketConfig(connections, sock_mem)
            )
        if self._migration_sockets:
            logger.info(f"opened {len(self._migration_sockets)} TT-Fabric KV migration socket pair(s)")

    def _migration_chains(self, src: int, p_stage: int, n: Optional[int] = None) -> list[list[int]]:
        """Chain hops from ``p_stage`` across every decode stage holding ``src``'s paged KV pools."""
        limit = self.num_layers if n is None else n
        d_stages = sorted(
            {
                self.layer_submesh_ids[li]
                for li in range(limit)
                if self._kv_source_of.get(li) == src and li in self.config.index_source_layer_ids
            }
        )
        targets = [s for s in d_stages if s != p_stage]
        chains = []
        below = sorted((s for s in targets if s < p_stage), reverse=True)
        above = sorted(s for s in targets if s > p_stage)
        if below:
            chains.append([p_stage, *below])
        if above:
            chains.append([p_stage, *above])
        return chains

    def _fabric_send_recv(self, tensor: ttnn.Tensor, src_stage: int, dst_stage: int) -> ttnn.Tensor:
        """Copy replicated ``tensor`` from ``src_stage`` to ``dst_stage`` over TT-Fabric without host round-trip."""
        sender, receiver = self._migration_sockets[(src_stage, dst_stage)]
        dst = ttnn.allocate_tensor_on_device(tensor.spec, self.submeshes[dst_stage])
        ttnn.experimental.recv_direct_async(dst, receiver)
        ttnn.experimental.send_direct_async(tensor, sender)
        return dst

    def commit_prefill_state(
        self,
        states: list[PrefillAttentionState],
        session_id: int,
        progress: Optional[Callable[[str], None]] = None,
        bias_slots: Optional[dict] = None,
        start: int = 0,
    ) -> int:
        """Write a prefill's per-layer ``states`` into the decode caches of ``session_id``; returns ``T``.

        ``bias_slots`` is accepted so V4's callers work and must be ``None``: V4.1 has no CSA position bias.

        ``start > 0`` commits a prefill continued from the session's current position ``start`` (seeded by
        :meth:`seed_prefill`): the rings are rewritten whole, the paged pools only from the block holding entry
        ``start // rate`` on, and the session is not rewound. A bounded replay may end at ``start`` itself, and
        then rewrites only the rings.

        Cross-stage transfers run directly over TT-Fabric when migration sockets are open, falling back to
        host copies otherwise.
        """
        note = progress or (lambda message: None)
        if bias_slots:
            raise ValueError("V4.1 has no CSA position bias: commit_prefill_state takes no bias_slots")
        if not self.paged:
            raise RuntimeError("call prepare_static_decode() first")
        if session_id not in self._slot_of:
            raise KeyError(f"no such session {session_id}")
        kv_sources = [i for i in self.config.kv_source_layer_ids if i < self.num_layers]
        if len(states) <= max(kv_sources, default=-1) or len(states) > self.num_layers:
            raise ValueError(
                f"need the states of layers 0..{max(kv_sources, default=0)} (the last kv source) up to all "
                f"{self.num_layers}, got {len(states)}"
            )
        lengths = {state.seq_len for state in states}
        if len(lengths) != 1:
            raise ValueError(f"layer states disagree on the prompt length: {sorted(lengths)}")
        total = lengths.pop()
        if total <= 0 or total % ALIGNMENT or total % self.sliding_window:
            raise ValueError(
                f"prefilled length {total} must be a positive multiple of {ALIGNMENT} and of the "
                f"{self.sliding_window}-token sliding window"
            )
        if start and (start != self._session_pos[session_id] or start > total):
            raise ValueError(
                f"a prefill continued from {start} up to {total} does not continue session {session_id} "
                f"at position {self._session_pos[session_id]}"
            )
        self.ensure_session_capacity(total - 1, session_id)
        ring_row = self._slot_of[session_id] * self.sliding_window

        # 1. Batch-pack remote kv_tail ring transfers per (src_stage, dst_stage) edge over TT-Fabric.
        sm_by_stage = {sm["index"]: sm for sm in self.submeshes_io}
        remote_rings_by_edge: dict[tuple[int, int], list[int]] = {}
        for sm in self.submeshes_io:
            d_stage = sm["index"]
            for li in sm["layers"]:
                if li < len(states):
                    kv_tail = states[li].kv_tail
                    src_stage = self._stage_by_ids.get(tuple(kv_tail.device().get_device_ids()))
                    if src_stage is not None and src_stage != d_stage:
                        if self.prefill_layer_submesh_ids is None:
                            raise RuntimeError(f"prefill layer {li}'s state is not on its decode submesh")
                        remote_rings_by_edge.setdefault((src_stage, d_stage), []).append(li)

        transferred_rings: dict[int, tuple[ttnn.Tensor, bool]] = {}  # li -> (tensor on dst, owned)
        packed_ring_bufs: list[ttnn.Tensor] = []
        for (src_stage, dst_stage), layers_on_edge in remote_rings_by_edge.items():
            if (src_stage, dst_stage) in self._migration_sockets:
                if len(layers_on_edge) == 1:
                    li = layers_on_edge[0]
                    moved = self._fabric_send_recv(states[li].kv_tail, src_stage, dst_stage)
                    transferred_rings[li] = (moved, True)
                else:
                    packed = ttnn.concat([states[li].kv_tail for li in layers_on_edge], dim=2)
                    recv_packed = self._fabric_send_recv(packed, src_stage, dst_stage)
                    packed_ring_bufs.extend((packed, recv_packed))
                    for k, li in enumerate(layers_on_edge):
                        lo = k * self.sliding_window
                        sl = ttnn.slice(
                            recv_packed, [0, 0, lo, 0], [1, 1, lo + self.sliding_window, recv_packed.shape[3]]
                        )
                        transferred_rings[li] = (sl, sl.buffer_address() != recv_packed.buffer_address())
            else:
                dst_device = sm_by_stage[dst_stage]["device"]
                for li in layers_on_edge:
                    moved = self._on_stage(states[li].kv_tail, dst_device)
                    transferred_rings[li] = (moved, moved is not states[li].kv_tail)

        for sm in self.submeshes_io:
            device = sm["device"]
            zero_rings = {}
            for li in sm["layers"]:
                scache = sm["scaches"][li]
                if li < len(states):
                    kv_tail, owned = transferred_rings.get(li, (states[li].kv_tail, False))
                    note(f"commit layer {li + 1}/{self.num_layers} on decode submesh {sm['index']}")
                    ring = ttnn.to_layout(kv_tail, ttnn.TILE_LAYOUT)
                    ttnn.fill_cache(scache.kv, ring, 0, update_idx=ring_row)
                    ttnn.deallocate(ring)
                    if owned:
                        ttnn.deallocate(kv_tail)
                else:
                    note(f"zero the ring of layer {li + 1}/{self.num_layers} on decode submesh {sm['index']}")
                    dh = scache.kv.shape[3]
                    if dh not in zero_rings:
                        zero_rings[dh] = ttnn.from_torch(
                            torch.zeros(1, 1, self.sliding_window, dh),
                            dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT,
                            device=device,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(device),
                        )
                    ttnn.fill_cache(scache.kv, zero_rings[dh], 0, update_idx=ring_row)
            for zeros in zero_rings.values():
                ttnn.deallocate(zeros)
        for buf in packed_ring_bufs:
            ttnn.deallocate(buf)

        # 2. Commit paged KV sources: local stages directly, remote stages chunked & chained over TT-Fabric.
        def pool_scache_of(stage_idx: int, src: int):
            sm = sm_by_stage[stage_idx]
            return next(
                (
                    sm["scaches"][li]
                    for li in sm["layers"]
                    if self._kv_source_of.get(li) == src and sm["scaches"][li].comp_kv is not None
                ),
                None,
            )

        chunk_blocks = 512  # 32,768 entries (~40 MiB/chunk) keeps DRAM bounded even for 1M-token prompts
        for src in kv_sources:
            source = states[src]
            ratio = int(self.config.compress_ratios[src])
            if source.num_entries != total // ratio:
                raise ValueError(f"kv source {src} holds {source.num_entries} entries for {total} tokens")
            group = self._paged_ratios[ratio].layer_type
            p_stage = self._stage_by_ids.get(tuple(source.compressed_kv.device().get_device_ids()))
            local_scache = pool_scache_of(p_stage, src) if p_stage is not None else None
            if local_scache is not None:
                self._commit_paged_entries(
                    local_scache, group, session_id, source.compressed_kv, source.idx_keys, start // ratio
                )
            chains = self._migration_chains(src, p_stage) if p_stage is not None else []
            if not chains:
                continue
            can_fabric = all((u, v) in self._migration_sockets for chain in chains for u, v in zip(chain, chain[1:]))
            if not can_fabric:
                for chain in chains:
                    for dst_stage in chain[1:]:
                        dst_scache = pool_scache_of(dst_stage, src)
                        if dst_scache is None:
                            continue
                        entries = self._on_stage(source.compressed_kv, sm_by_stage[dst_stage]["device"])
                        keys = self._on_stage(source.idx_keys, sm_by_stage[dst_stage]["device"])
                        self._commit_paged_entries(dst_scache, group, session_id, entries, keys, start // ratio)
                        if entries is not source.compressed_kv:
                            ttnn.deallocate(entries)
                        if keys is not source.idx_keys:
                            ttnn.deallocate(keys)
                continue

            block = CSA_INDEX_BLOCK_SIZE
            n = source.num_entries
            total_blocks = -(-n // block)
            lo_block = (start // ratio) // block
            if lo_block >= total_blocks:
                continue
            dh, key_dim = source.compressed_kv.shape[3], source.idx_keys.shape[3]
            step_entries = chunk_blocks * block
            prev_wave: dict[int, list[ttnn.Tensor]] = {}
            for b0 in range(lo_block, total_blocks, chunk_blocks):
                e0 = b0 * block
                e1 = min(n, e0 + step_entries)
                if e0 == 0 and e1 == n:
                    c_kv, c_keys, slice_owned = source.compressed_kv, source.idx_keys, False
                else:
                    c_kv = ttnn.slice(source.compressed_kv, [0, 0, e0, 0], [1, 1, e1, dh])
                    c_keys = ttnn.slice(source.idx_keys, [0, 0, e0, 0], [1, 1, e1, key_dim])
                    slice_owned = True
                if prev_wave:
                    for st in prev_wave:
                        ttnn.synchronize_device(self.submeshes[st])
                    for bufs in prev_wave.values():
                        for buf in bufs:
                            ttnn.deallocate(buf)
                    prev_wave = {}
                for chain in chains:
                    cur_kv, cur_keys, cur_stage = c_kv, c_keys, chain[0]
                    for hop_idx, next_stage in enumerate(chain[1:], start=1):
                        next_kv = self._fabric_send_recv(cur_kv, cur_stage, next_stage)
                        next_keys = self._fabric_send_recv(cur_keys, cur_stage, next_stage)
                        dst_scache = pool_scache_of(next_stage, src)
                        if dst_scache is not None:
                            self._commit_paged_entries(
                                dst_scache, group, session_id, next_kv, next_keys, e0, entry_offset=e0
                            )
                        if hop_idx > 1 or slice_owned:
                            prev_wave.setdefault(cur_stage, []).extend((cur_kv, cur_keys))
                        cur_kv, cur_keys, cur_stage = next_kv, next_keys, next_stage
                    prev_wave.setdefault(cur_stage, []).extend((cur_kv, cur_keys))
            if prev_wave:
                for st in prev_wave:
                    ttnn.synchronize_device(self.submeshes[st])
                for bufs in prev_wave.values():
                    for buf in bufs:
                        ttnn.deallocate(buf)

        for sm in self.submeshes_io:
            ttnn.synchronize_device(sm["device"])
        self._session_pos[session_id] = total
        self._sync_dense_entries(session_id)
        note("prefill state committed")
        return total

    def commit_host_prefill_state(
        self,
        host_states: dict,
        session_id: int,
        ids: Optional[Sequence[int]] = None,
        progress: Optional[Callable[[str], None]] = None,
        start: int = 0,
    ) -> int:
        """Load host-memory KV cache entries (from a disaggregated prefill server over TCP, see
        :mod:`.prefill.d_p_wire`) into the decode caches of ``session_id``; returns ``seq_len``.

        ``host_states`` is ``{"seq_len": int, "base": int, "layers": {layer_idx: {"kv_tail": [W, Dh], ...}}}`` with
        ``compressed_kv`` (``[(seq_len - base) // ratio, Dh]``) and ``idx_keys`` (``[(seq_len - base) // ratio,
        index_head_dim]``) on every KV source layer: the entries of positions ``[base, seq_len)`` (``base`` absent:
        0). Layers absent from ``host_states["layers"]`` (e.g. a KV-only prefill server) have their sliding-window
        rings zeroed; the caller then replays the last ``sliding_window`` prompt tokens through decode.

        ``start`` (``== base``) continues the session from its current position ``start`` instead of from 0: the
        session already holds the entries below it (they may be shared with another session, and are not
        touched), the rings are rewritten whole and the paged pools from entry ``start // ratio`` on, which must
        begin a pool block. ``start == seq_len`` rewrites only the rings.

        When ``ids`` (the ``seq_len`` prefilled token ids) is provided and Engram is enabled, the slot's token
        history is extended over ``ids[start:]`` so subsequent decode steps hash against the prefilled prefix.
        Call it with no step in flight.
        """
        note = progress or (lambda message: None)
        self._require_paged()
        if session_id not in self._slot_of:
            raise KeyError(f"no such session {session_id}")
        total = int(host_states["seq_len"])
        if total <= 0 or total % ALIGNMENT or total % self.sliding_window:
            raise ValueError(
                f"prefilled length {total} must be a positive multiple of {ALIGNMENT} and of the "
                f"{self.sliding_window}-token sliding window"
            )
        if total >= self._decode_max_seq:
            raise PagedCacheFull(f"a {total}-token prefill state is past max_seq {self._decode_max_seq}")
        if ids is not None and len(ids) != total:
            raise ValueError(f"got {len(ids)} prompt ids for a {total}-token prefill state")
        base = int(host_states.get("base", 0))
        if base != start:
            raise ValueError(f"the prefill state's entries start at {base}, the commit at {start}")
        if start and (start != self._session_pos[session_id] or start > total):
            raise ValueError(
                f"a prefill continued from {start} up to {total} does not continue session {session_id} "
                f"at position {self._session_pos[session_id]}"
            )

        layers_dict = host_states["layers"]
        kv_sources = [i for i in self.config.kv_source_layer_ids if i < self.num_layers]
        for src in kv_sources:
            layer_data = layers_dict.get(src)
            if layer_data is None or "compressed_kv" not in layer_data or "idx_keys" not in layer_data:
                raise ValueError(f"prefill state is missing compressed_kv/idx_keys for kv source layer {src}")
            ratio = int(self.config.compress_ratios[src])
            if start % ratio or (start // ratio) % CSA_INDEX_BLOCK_SIZE:
                raise ValueError(
                    f"kv source {src} (ratio {ratio}): a commit from {start} does not start a "
                    f"{CSA_INDEX_BLOCK_SIZE}-entry pool block"
                )
            want_entries = (total - start) // ratio
            if layer_data["compressed_kv"].shape[0] != want_entries or layer_data["idx_keys"].shape[0] != want_entries:
                raise ValueError(
                    f"kv source {src} has {layer_data['compressed_kv'].shape[0]}/{layer_data['idx_keys'].shape[0]} "
                    f"entries for positions [{start}, {total}) (expected {want_entries})"
                )

        self._wait_replays_dispatched()
        self.ensure_session_capacity(total - 1, session_id)
        slot, w = self._slot_of[session_id], self.sliding_window
        ring_row = slot * w
        chunk_entries = 512 * CSA_INDEX_BLOCK_SIZE  # 32,768 entries (~40 MiB/chunk) keeps DRAM bounded

        for sm in self.submeshes_io:
            device = sm["device"]
            mapper = ttnn.ReplicateTensorToMesh(device) if device.get_num_devices() > 1 else None
            zero_rings = {}
            written = set()
            for li in sm["layers"]:
                scache = sm["scaches"][li]
                layer_data = layers_dict.get(li)
                if layer_data is not None and "kv_tail" in layer_data:
                    kv_tail = layer_data["kv_tail"]
                    if kv_tail.shape[0] != w:
                        raise ValueError(f"layer {li} kv_tail has {kv_tail.shape[0]} rows, expected {w}")
                    note(f"upload ring for layer {li + 1}/{self.num_layers} on decode submesh {sm['index']}")
                    ring = ttnn.from_torch(
                        kv_tail.reshape(1, 1, w, kv_tail.shape[1]).to(torch.bfloat16).contiguous(),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=mapper,
                    )
                    ttnn.fill_cache(scache.kv, ring, 0, update_idx=ring_row)
                    ttnn.deallocate(ring)
                else:
                    note(f"zero the ring of layer {li + 1}/{self.num_layers} on decode submesh {sm['index']}")
                    dh = scache.kv.shape[3]
                    if dh not in zero_rings:
                        zero_rings[dh] = ttnn.from_torch(
                            torch.zeros(1, 1, w, dh, dtype=torch.bfloat16),
                            dtype=ttnn.bfloat16,
                            layout=ttnn.TILE_LAYOUT,
                            device=device,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG,
                            mesh_mapper=mapper,
                        )
                    ttnn.fill_cache(scache.kv, zero_rings[dh], 0, update_idx=ring_row)

                src = self._kv_source_of.get(li)
                if src is None or src in written or scache.comp_kv is None:
                    continue
                written.add(src)
                ratio = int(self.config.compress_ratios[src])
                group = self._paged_ratios[ratio].layer_type
                comp_kv = layers_dict[src]["compressed_kv"]
                idx_keys = layers_dict[src]["idx_keys"]
                # Row 0 of the tensors is entry first; the session holds every entry below it already.
                first = start // ratio
                end = first + comp_kv.shape[0]
                for e0 in range(first, end, chunk_entries):
                    e1 = min(end, e0 + chunk_entries)
                    r0, r1 = e0 - first, e1 - first
                    kv_dev = ttnn.from_torch(
                        comp_kv[r0:r1].reshape(1, 1, e1 - e0, comp_kv.shape[1]).to(torch.bfloat16).contiguous(),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=mapper,
                    )
                    keys_dev = ttnn.from_torch(
                        idx_keys[r0:r1].reshape(1, 1, e1 - e0, idx_keys.shape[1]).to(torch.bfloat16).contiguous(),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.ROW_MAJOR_LAYOUT,
                        device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=mapper,
                    )
                    self._commit_paged_entries(scache, group, session_id, kv_dev, keys_dev, e0, entry_offset=e0)
                    ttnn.deallocate(kv_dev)
                    ttnn.deallocate(keys_dev)
            for zeros in zero_rings.values():
                ttnn.deallocate(zeros)

        self._session_pos[session_id] = total
        self._sync_dense_entries(session_id)
        for sm in self.submeshes_io:
            ttnn.synchronize_device(sm["device"])
        if ids is not None and self._engram_lookup is not None:
            self._engram_lookup.extend_history(slot, torch.tensor([list(ids)[start:total]], dtype=torch.long), start)
        note("host prefill state committed")
        return total

    def remote_commit_targets(self, session_id: int, total: int, ring_layers: Sequence[int], start: int = 0) -> dict:
        """Reserve session ``session_id``'s pages for a ``total``-token prefill that a remote prefill server writes
        straight into this model's DRAM over TT-Fabric, and return where they live (``PREFILL_D_P_FABRIC_PUSH.md``).

        The writer fills the sliding-window rings of ``ring_layers`` (the slot's ``sliding_window`` rows of each,
        TILE pages ``slot * window * head_dim / 1024 + j``), and for every kv source entries ``[start // ratio,
        total // ratio)`` of ``comp_kv`` (ROW_MAJOR, entry ``e`` at page ``page_row[e // 64] * 64 + e % 64``) and
        the whole 64-entry blocks of ``idx_key_cache`` holding them (TILE, block ``b``'s eight tiles at pages
        ``page_row[b] * 8 ..``), on every chip of every stage that holds them. The DRAM buffers are interleaved:
        page ``p`` is in bank ``p % len(banks)`` at ``banks[bank][2] + addr + (p // len(banks)) * page_bytes``.

        ``start`` as in :meth:`commit_host_prefill_state`. The session must not decode, close or reset until
        :meth:`finish_remote_commit`: its blocks and the buffers' addresses must stay put while writes may land.
        Returns a JSON-ready dict: ``mesh_id``, ``slot``, ``seq_len``, ``start``, ``window``, ``block``,
        ``page_bytes`` (``kv`` / ``keys`` / ``ring``), ``sources`` (``layer``, ``ratio``, ``first_entry``),
        ``page_rows`` (``ratio``, ``blocks``: the physical block of each logical block up to ``total``) and
        ``stages`` (``stage``, ``chips`` with ``coord`` / ``chip_id`` / ``banks``, ``rings`` with ``layer`` /
        ``addr``, ``pools`` with ``source`` / ``kv`` / ``keys``).
        """
        paged = self._require_paged()
        if session_id not in self._slot_of:
            raise KeyError(f"no such session {session_id}")
        if session_id in self._remote_commits:
            raise RuntimeError(f"session {session_id} already has a remote commit in flight")
        if total <= 0 or total % ALIGNMENT or total % self.sliding_window:
            raise ValueError(
                f"prefilled length {total} must be a positive multiple of {ALIGNMENT} and of the "
                f"{self.sliding_window}-token sliding window"
            )
        if total >= self._decode_max_seq:
            raise PagedCacheFull(f"a {total}-token prefill state is past max_seq {self._decode_max_seq}")
        if start and (start != self._session_pos[session_id] or start > total):
            raise ValueError(
                f"a prefill continued from {start} up to {total} does not continue session {session_id} "
                f"at position {self._session_pos[session_id]}"
            )
        ring_layers = frozenset(int(li) for li in ring_layers)
        if not ring_layers <= set(range(self.num_layers)):
            raise ValueError(f"ring layers {sorted(ring_layers - set(range(self.num_layers)))} are not decode layers")
        kv_sources = [i for i in self.config.kv_source_layer_ids if i < self.num_layers]
        block = CSA_INDEX_BLOCK_SIZE
        for src in kv_sources:
            ratio = int(self.config.compress_ratios[src])
            if start % ratio or (start // ratio) % block:
                raise ValueError(
                    f"kv source {src} (ratio {ratio}): a commit from {start} does not start a {block}-entry pool block"
                )

        self._wait_replays_dispatched()
        self.ensure_session_capacity(total - 1, session_id)
        page_rows = []
        for ratio in sorted({int(self.config.compress_ratios[src]) for src in kv_sources}):
            group = self._paged_ratios[ratio].layer_type
            blocks = -(-(total // ratio) // block)
            lo = (start // ratio) // block
            row = paged.page_row(session_id, group)[0].tolist()[:blocks]
            if ZERO_BLOCK in row[lo:]:
                raise RuntimeError(f"{group}: {total} tokens reach an unmapped block; capacity was not ensured")
            if any(refs > 1 for refs in paged.block_refs(session_id, group)[lo:blocks]):
                raise RuntimeError(
                    f"{group}: session {session_id}'s entries from {start // ratio} reach a shared block"
                )
            page_rows.append({"ratio": ratio, "blocks": row})

        stages = []
        mesh_ids = set()
        for sm in self.submeshes_io:
            rings = [
                {"layer": li, "addr": int(sm["scaches"][li].kv.buffer_address())}
                for li in sm["layers"]
                if li in ring_layers
            ]
            pools = {}
            for li in sm["layers"]:
                scache, src = sm["scaches"][li], self._kv_source_of.get(li)
                if src in kv_sources and src not in pools and scache.comp_kv is not None:
                    pools[src] = {
                        "source": src,
                        "kv": int(scache.comp_kv.buffer_address()),
                        "keys": int(scache.idx_key_cache.buffer_address()),
                    }
            if not rings and not pools:
                continue
            chips = self._stage_fabric_chips(sm)
            mesh_ids.update(chip["mesh_id"] for chip in chips)
            stages.append({"stage": sm["index"], "chips": chips, "rings": rings, "pools": list(pools.values())})
        if len(mesh_ids) != 1:
            raise RuntimeError(f"the decode stages span fabric meshes {sorted(mesh_ids)}")

        tile_bytes = ttnn.TILE_SIZE * ttnn.TILE_SIZE * 2
        self._remote_commits[session_id] = (start, total, ring_layers)
        return {
            "mesh_id": mesh_ids.pop(),
            "slot": self._slot_of[session_id],
            "seq_len": total,
            "start": start,
            "window": self.sliding_window,
            "block": block,
            "page_bytes": {"kv": self.config.head_dim * 2, "keys": tile_bytes, "ring": tile_bytes},
            "sources": [
                {
                    "layer": src,
                    "ratio": int(self.config.compress_ratios[src]),
                    "first_entry": start // int(self.config.compress_ratios[src]),
                }
                for src in kv_sources
            ],
            "page_rows": page_rows,
            "stages": stages,
        }

    def _stage_fabric_chips(self, sm: dict) -> list[dict]:
        """Every chip of stage ``sm``'s submesh: its submesh ``coord``, fabric ``mesh_id`` / ``chip_id`` and DRAM
        bank table (``[noc_x, noc_y, offset]`` a bank, translated NOC coordinates). Read once a stage."""
        chips = self._fabric_chips.get(sm["index"])
        if chips is None:
            device = sm["device"]
            rows, cols = tuple(device.shape)
            chips = []
            for r in range(rows):
                for c in range(cols):
                    coord = ttnn.MeshCoordinate(r, c)
                    node = device.get_fabric_node_id(coord)
                    table = ttnn.cluster.get_dram_bank_table(device.get_device_id(coord))
                    chips.append(
                        {
                            "coord": [r, c],
                            "mesh_id": int(node.mesh_id),
                            "chip_id": int(node.chip_id),
                            "banks": [[int(e["noc_x"]), int(e["noc_y"]), int(e["base_addr"])] for e in table],
                        }
                    )
            self._fabric_chips[sm["index"]] = chips
        return chips

    def finish_remote_commit(
        self,
        session_id: int,
        ids: Optional[Sequence[int]] = None,
        progress: Optional[Callable[[str], None]] = None,
        times: Optional[dict] = None,
    ) -> int:
        """Complete a commit whose pages a remote prefill server wrote (:meth:`remote_commit_targets`), once its
        writes have landed: zero the rings it did not write, move the session to the prefilled length, fill its
        slot of ``dense_kv`` and (``ids``: the prompt's ids) extend the Engram history, leaving the session as
        :meth:`commit_host_prefill_state` would. Returns the prefilled length. ``times`` gets the seconds of
        each of those steps (``rings``, ``dense``, ``sync``, ``engram``)."""
        note = progress or (lambda message: None)
        times = {} if times is None else times
        t0 = time.perf_counter()
        if session_id not in self._remote_commits:
            raise KeyError(f"session {session_id} has no remote commit in flight")
        start, total, ring_layers = self._remote_commits.pop(session_id)
        if ids is not None and len(ids) != total:
            raise ValueError(f"got {len(ids)} prompt ids for a {total}-token prefill state")
        slot, w = self._slot_of[session_id], self.sliding_window
        for sm in self.submeshes_io:
            device = sm["device"]
            unwritten = [li for li in sm["layers"] if li not in ring_layers]
            if not unwritten:
                continue
            note(f"zero {len(unwritten)} ring(s) on decode submesh {sm['index']}")
            zero_rings = {}
            for li in unwritten:
                kv = sm["scaches"][li].kv
                dh = kv.shape[3]
                if dh not in zero_rings:
                    zero_rings[dh] = ttnn.from_torch(
                        torch.zeros(1, 1, w, dh, dtype=torch.bfloat16),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ReplicateTensorToMesh(device) if device.get_num_devices() > 1 else None,
                    )
                ttnn.fill_cache(kv, zero_rings[dh], 0, update_idx=slot * w)
            for zeros in zero_rings.values():
                ttnn.deallocate(zeros)
        t1 = time.perf_counter()

        self._session_pos[session_id] = total
        self._sync_dense_entries(session_id)
        t2 = time.perf_counter()
        for sm in self.submeshes_io:
            ttnn.synchronize_device(sm["device"])
        t3 = time.perf_counter()
        if ids is not None and self._engram_lookup is not None:
            self._engram_lookup.extend_history(slot, torch.tensor([list(ids)[start:total]], dtype=torch.long), start)
        t4 = time.perf_counter()
        times.update({"rings": t1 - t0, "dense": t2 - t1, "sync": t3 - t2, "engram": t4 - t3})
        note("remote prefill state committed")
        return total

    def abort_remote_commit(self, session_id: int) -> None:
        """Give up a commit :meth:`remote_commit_targets` reserved, once no write of it can land any more (the
        prefill server replied with an error, or is gone with its fabric): rewind the session to position 0, its
        blocks back to the pools."""
        if self._remote_commits.pop(session_id, None) is None:
            raise KeyError(f"session {session_id} has no remote commit in flight")
        self.reset_session(session_id)

    def _commit_paged_entries(
        self,
        scache,
        group: str,
        session_id: int,
        entries: ttnn.Tensor,
        keys: ttnn.Tensor,
        first_entry: int = 0,
        entry_offset: int = 0,
    ) -> None:
        """Compressed entries (ROW_MAJOR ``[1, 1, n_chunk, Dh]`` starting at ``entry_offset``) into
        ``scache.comp_kv`` and their index keys (ROW_MAJOR ``[1, 1, n_chunk, index_head_dim]``) into
        ``scache.idx_key_cache``, entry ``w`` at row ``w % 64`` of the physical block session ``session_id``'s
        row of ``group`` maps logical block ``w // 64`` to. Blocks before the one holding ``first_entry`` are
        left as they are.
        """
        n_chunk = keys.shape[2]
        if entries.shape[2] != n_chunk:
            raise ValueError(f"{n_chunk} index keys for {entries.shape[2]} compressed entries")
        block = CSA_INDEX_BLOCK_SIZE
        if entry_offset % block:
            raise ValueError(f"entry_offset {entry_offset} must be a multiple of block size {block}")
        base_block = entry_offset // block
        total_n = entry_offset + n_chunk
        blocks = -(-total_n // block)
        lo = max(first_entry, entry_offset) // block
        if lo >= blocks:
            return
        paged = self._require_paged()
        page_row = paged.page_row(session_id, group)[0].tolist()
        if ZERO_BLOCK in page_row[lo:blocks]:
            raise RuntimeError(f"{group}: {total_n} entries reach an unmapped block; capacity was not ensured")
        if any(refs > 1 for refs in paged.block_refs(session_id, group)[lo:blocks]):
            raise RuntimeError(f"{group}: session {session_id}'s entries from {first_entry} reach a shared block")
        device = scache.idx_key_cache.device()
        dh, key_dim = entries.shape[3], keys.shape[3]
        rel_start = (lo - base_block) * block
        sliced = rel_start > 0
        if sliced:
            entries = ttnn.slice(entries, [0, 0, rel_start, 0], [1, 1, n_chunk, dh])
            keys = ttnn.slice(keys, [0, 0, rel_start, 0], [1, 1, n_chunk, key_dim])

        need_rows = (blocks - lo) * block
        if entries.shape[2] == need_rows:
            kv_src, kv_owned = entries, False
        else:
            kv_src, kv_owned = self._stack_rows([entries], need_rows, dh, device), True
        kv_blocks = ttnn.reshape(kv_src, [blocks - lo, 1, block, dh])
        start = lo
        while start < blocks:
            end = start + 1
            while end < blocks and page_row[end] == page_row[end - 1] + 1:
                end += 1
            first = page_row[start]
            run = ttnn.slice(kv_blocks, [start - lo, 0, 0, 0], [end - lo, 1, block, dh])
            ttnn.experimental.slice_write(
                run, scache.comp_kv, [first, 0, 0, 0], [first + end - start, 1, block, dh], [1, 1, 1, 1]
            )
            if run.buffer_address() != kv_blocks.buffer_address():
                ttnn.deallocate(run)
            start = end
        if kv_blocks.buffer_address() != kv_src.buffer_address():
            ttnn.deallocate(kv_blocks)
        if kv_owned:
            ttnn.deallocate(kv_src)

        if keys.shape[2] == need_rows:
            keys_rm, keys_owned = keys, False
        else:
            keys_rm, keys_owned = self._stack_rows([keys], need_rows, key_dim, device), True
        keys_tiled = ttnn.to_layout(keys_rm, ttnn.TILE_LAYOUT)
        if keys_owned:
            ttnn.deallocate(keys_rm)

        if lo == 0:
            ttnn.experimental.paged_fill_cache(
                scache.idx_key_cache, keys_tiled, scache.idx_page_table, batch_idx=self._slot_of[session_id]
            )
        else:
            pt_slice = page_row[lo:blocks]
            pad_len = (-(-len(pt_slice) // 8)) * 8
            if len(pt_slice) < pad_len:
                pt_slice = pt_slice + [0] * (pad_len - len(pt_slice))
            pt_tensor = ttnn.from_torch(
                torch.tensor([pt_slice], dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(device) if device.get_num_devices() > 1 else None,
            )
            ttnn.experimental.paged_fill_cache(scache.idx_key_cache, keys_tiled, pt_tensor, batch_idx=0)
            ttnn.deallocate(pt_tensor)
        ttnn.deallocate(keys_tiled)
        if sliced:
            ttnn.deallocate(entries)
            ttnn.deallocate(keys)

    def _gather_paged_entries(self, scache, group: str, session_id: int, n: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """The inverse of :meth:`_commit_paged_entries`: session ``session_id``'s first ``n`` compressed entries
        and index keys out of ``scache.comp_kv`` / ``scache.idx_key_cache``, as new bf16 ROW_MAJOR
        ``[1, 1, n, Dh]`` / ``[1, 1, n, index_head_dim]`` tensors (one slice per run of consecutive blocks)."""
        page_row = self._require_paged().page_row(session_id, group)[0].tolist()
        return self._gather_paged_entries_from_rows(scache, group, page_row, n)

    def _sync_dense_entries(self, session_id: int) -> None:
        """Copy session ``session_id``'s first ``index_topk`` compressed entries out of every stage's ``comp_kv`` into
        its slot of ``dense_kv``, which a dense step attends. For what writes or maps entries without a decode step:
        a prefill commit, an import, a reload from the device park."""
        if not DENSE_SELECT:
            return
        pos, topk = self._session_pos[session_id], self.config.index_topk
        first_row = self._slot_of[session_id] * topk
        for sm in self.submeshes_io:
            synced = set()
            for li in sm["layers"]:
                scache = sm["scaches"][li]
                src = self._kv_source_of.get(li)
                if src is None or src in synced or scache.dense_kv is None:
                    continue
                synced.add(src)
                ratio = int(self.config.compress_ratios[src])
                n = min(pos // ratio, topk)
                if n == 0:
                    continue
                # Whole tiles; the rows past entry n - 1 are in its (mapped) block and never selected.
                n = -(-n // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
                kv, keys = self._gather_paged_entries(scache, self._paged_ratios[ratio].layer_type, session_id, n)
                ttnn.deallocate(keys)
                tiled = ttnn.to_layout(kv, ttnn.TILE_LAYOUT)
                ttnn.deallocate(kv)
                ttnn.fill_cache(scache.dense_kv, tiled, 0, update_idx=first_row)
                ttnn.deallocate(tiled)

    def _gather_paged_entries_from_rows(
        self, scache, group: str, page_row: list[int], n: int
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        block = CSA_INDEX_BLOCK_SIZE
        blocks = -(-n // block)
        if ZERO_BLOCK in page_row[:blocks]:
            raise RuntimeError(f"{group}: first {n} entries reach an unmapped block")
        dh, key_dim = scache.comp_kv.shape[3], scache.idx_key_cache.shape[3]
        kv_runs, key_runs = [], []
        start = 0
        while start < blocks:
            end = start + 1
            while end < blocks and page_row[end] == page_row[end - 1] + 1:
                end += 1
            first, count = page_row[start], end - start
            kv = ttnn.slice(scache.comp_kv, [first, 0, 0, 0], [first + count, 1, block, dh])
            kv_runs.append(ttnn.reshape(kv, [1, 1, count * block, dh]))
            keys = ttnn.slice(scache.idx_key_cache, [first, 0, 0, 0], [first + count, 1, block, key_dim])
            keys_rm = ttnn.to_layout(keys, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(keys)
            key_runs.append(ttnn.reshape(keys_rm, [1, 1, count * block, key_dim]))
            start = end
        out = []
        for runs, width in ((kv_runs, dh), (key_runs, key_dim)):
            whole = runs[0] if len(runs) == 1 else ttnn.concat(runs, dim=2)
            out.append(ttnn.slice(whole, [0, 0, 0, 0], [1, 1, n, width]))
            # A slice of all of ``whole`` (n a multiple of the block) is ``whole`` itself.
            kept = out[-1].buffer_address()
            for run in {r.buffer_address(): r for r in (*runs, whole)}.values():
                if run.buffer_address() != kept:
                    ttnn.deallocate(run)
        return out[0], out[1]

    def seed_prefill(self, traced, session_id: int, tails: bool = True) -> None:
        """Load session ``session_id``'s decode state at its position ``P`` into the buffers of ``traced`` (a
        :class:`~.prefill.model.DeepSeekV41TracedPrefill` built by :meth:`build_prefill`), so its ``run`` can
        continue the session from ``P``: pass ``start=P, seed=lambda t: model.seed_prefill(t, sid)``.

        ``P`` must be a positive multiple of ``sliding_window``: ring slot ``j`` then holds token ``P - W + j``,
        which is the prefill ``tail`` as it stands after ``P`` tokens. A kv source's first ``P // rate``
        entries and index keys are gathered out of the paged pools of its stage into its ``entries`` /
        ``idx_keys``, and into each prefill stage's ``mirrors`` of them: from that stage's own pools when its
        decode stage holds them, else copied over through the host. With ``prefill_layer_submesh_ids`` a layer's ring
        and a kv source's entries also go through the host when its prefill stage is not its decode stage. Reads
        only; the caches stay as they are.

        ``tails=False`` skips the rings, for a bounded replay (``run(..., bounded_replay=True)`` from ``P - W``),
        which rebuilds the window itself and so also follows a :meth:`truncate_session`.
        """
        if session_id not in self._slot_of:
            raise KeyError(f"no such session {session_id}")
        pos, w = self._session_pos[session_id], self.sliding_window
        if pos <= 0 or pos % w:
            raise ValueError(f"session {session_id} is at {pos}: a prefill continues from multiples of {w}")
        self._wait_replays_dispatched()
        ring_row = self._slot_of[session_id] * w

        def write_rows(dst: ttnn.Tensor, rows: ttnn.Tensor) -> None:
            end = [1, 1, rows.shape[2], dst.shape[3]]
            ttnn.experimental.slice_write(rows, dst, [0, 0, 0, 0], end, [1, 1, 1, 1])
            ttnn.deallocate(rows)

        def pools_of(sm: dict, src: int):
            return next(
                (
                    sm["scaches"][li]
                    for li in sm["layers"]
                    if self._kv_source_of.get(li) == src and sm["scaches"][li].comp_kv is not None
                ),
                None,
            )

        def entries_of(sm: dict, src: int):
            ratio = int(self.config.compress_ratios[src])
            group = self._paged_ratios[ratio].layer_type
            return self._gather_paged_entries(pools_of(sm, src), group, session_id, pos // ratio)

        sources = {}  # kv source -> its (entries, keys) on its own stage
        deferred_free: list[ttnn.Tensor] = []
        for sm in self.submeshes_io:
            for li in sm["layers"]:
                if li not in traced.buffers:  # past a kv-only prefill model's last layer
                    continue
                if tails:
                    kv = sm["scaches"][li].kv
                    ring = ttnn.slice(kv, [0, 0, ring_row, 0], [1, 1, ring_row + w, kv.shape[3]])
                    tail = ttnn.to_layout(ring, ttnn.ROW_MAJOR_LAYOUT)
                    if ring.buffer_address() != kv.buffer_address():  # a slice of the whole ring is kv itself
                        ttnn.deallocate(ring)
                    if self.prefill_layer_submesh_ids is not None:
                        moved = self._on_stage(tail, traced.model.layer_devices[li])
                        if moved is not tail:
                            deferred_free.append(tail)
                        tail = moved
                    # The prefill tail is the last sliding_window rows of the layer's window buffer.
                    window = traced.buffers[li].window
                    first = window.shape[2] - w
                    ttnn.experimental.slice_write(
                        tail, window, [0, 0, first, 0], [1, 1, first + w, window.shape[3]], [1, 1, 1, 1]
                    )
                    ttnn.deallocate(tail)
                if li in self.config.kv_source_layer_ids:
                    entries, keys = entries_of(sm, li)
                    sources[li] = (entries, keys)
                    bufs = traced.buffers[li]
                    for dst, rows in ((bufs.entries, entries), (bufs.idx_keys, keys)):
                        if self.prefill_layer_submesh_ids is not None:
                            rows = self._on_stage(rows, traced.model.layer_devices[li])
                        ttnn.experimental.slice_write(
                            rows, dst, [0, 0, 0, 0], [1, 1, rows.shape[2], dst.shape[3]], [1, 1, 1, 1]
                        )
                        if rows is not entries and rows is not keys:
                            ttnn.deallocate(rows)
        for stage in traced.stages:
            ids = list(stage.device.get_device_ids())
            sm = next(sm for sm in self.submeshes_io if list(sm["device"].get_device_ids()) == ids)
            for src, mirror in stage.io.mirrors.items():
                local = entries_of(sm, src) if pools_of(sm, src) is not None else None
                for dst, rows, remote in zip(mirror, local or (None, None), sources[src]):
                    write_rows(dst, rows if rows is not None else self._on_stage(remote, stage.device))
        for sm in self.submeshes_io:
            ttnn.synchronize_device(sm["device"])
        for t in deferred_free:
            ttnn.deallocate(t)
        for entries, keys in sources.values():
            ttnn.deallocate(entries)
            ttnn.deallocate(keys)

    def _on_stage(self, tensor: ttnn.Tensor, device: ttnn.MeshDevice) -> ttnn.Tensor:
        """A replicated bf16 ROW_MAJOR ``tensor`` on ``device``: itself when it is there, over TT-Fabric when a
        migration socket connects the two stages, else a copy through the host."""
        src_ids = tuple(tensor.device().get_device_ids())
        dst_ids = tuple(device.get_device_ids())
        if src_ids == dst_ids:
            return tensor
        src_stage = self._stage_by_ids.get(src_ids)
        dst_stage = self._stage_by_ids.get(dst_ids)
        if src_stage is not None and dst_stage is not None and (src_stage, dst_stage) in self._migration_sockets:
            return self._fabric_send_recv(tensor, src_stage, dst_stage)
        return ttnn.from_torch(
            ttnn.to_torch(ttnn.get_device_tensors(tensor)[0]),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(device) if device.get_num_devices() > 1 else None,
        )

    # -- DSpark speculative decode -- #
    def prepare_spec_decode(
        self, rope_main, drafter: bool = True, device_accept: bool = False, **drafter_kwargs
    ) -> None:
        """Allocate what speculative decode adds to :meth:`prepare_static_decode`. Call it after that and
        before anything is compiled.

        A verify round decodes ``[bonus, draft_1 .. draft_k]`` at consecutive positions, and the rows the
        rejected drafts wrote must leave no trace. Every stage keeps a shadow of each sliding ring (every
        session slot of it), whose rows :meth:`_spec_fixup` puts back over the rejected slots. A ratio > 1 kv
        source's compressor window grows to :attr:`spec_window_rows` rows (slot ``pos % rows``; with several
        sessions each slot of the window already has that many): a round's rejected rows, fewer than
        that, then never overwrite the row of the last verified position, which the next group pairs with
        through ``win_prev``, and the next round rewrites them before they are read. Everything else a step
        writes is keyed by position, so the accepted token at that position rewrites it before anything
        reads it.

        ``drafter`` builds :class:`DeepSeekV41DSpark` on its own 1xTP stage, the first mesh row the pipeline
        leaves idle (build with ``num_stages`` below the mesh's row count), with its own copy of the decode
        ``lm_head`` (``rope_main`` is the sliding RoPE table, ``drafter_kwargs`` go to the constructor).
        The output stage taps the stream mean at the target layers into the stash every step; the stash
        stays there, and each :meth:`spec_write_main` sends the rows it gathers over one D2D socket. The
        drafter's prefetcher rings are on its own row, so the caller opens a prefetcher session on
        ``dspark.device`` (the model's session predates it). ``device_accept`` also hands every step's logits to
        the drafter and captures the accept traces, for :meth:`spec_accept_draft`; a host accept needs neither,
        and the logits' send and logits-ring write would cost every step.

        A model built with ``verify_rows > 1`` also gets what :meth:`decode_verify` needs: every compressed
        group's ``verify_rows``-row selections on each stage, the stages' verify streams layout and the
        buffers of its traces (:meth:`_prepare_verify_traces`).
        """
        if self._traces_compiled or self._traced_captured:
            raise RuntimeError("call prepare_spec_decode() before the decode traces are compiled")
        if self.batch_block and self.verify_rows != 4:
            raise NotImplementedError("a batch_block model drafts for its 4-row verify blocks: verify_rows=4")
        if self._slotted and self.verify_rows > 1 and not self._block_verify:
            # (The persistent stage's verify block reads and writes its session's slot, see _block_context.)
            raise NotImplementedError("several sessions' rings decode one row at a time: use verify_rows=1")
        if self.device_sampler is not None and not self._block_verify:
            raise NotImplementedError(
                "speculative decode accepts against the steps' logits: prepare without device_sampling"
            )
        if self.image_rows and not self.persistent_moe:
            # On the persistent stage a draft starts from a generated token, and the verify blocks and decode steps
            # hand the drafter rows, not token ids: no image-span id reaches its token table (spec_draft_async checks).
            raise NotImplementedError("the drafter's token table has no image rows: build without image_rows")
        if self._decode_batch != 1:
            raise NotImplementedError("speculative decode steps one user: prepare with batch=1")
        cfg = self.config
        window, head_dim = self.sliding_window, cfg.head_dim
        win_rows = _WIN_SLOT_ROWS
        self.spec_window_rows = win_rows
        ring_rows = self._max_sessions * window
        for sm in self.submeshes_io:
            device = sm["device"]
            sm["ring_shadow"] = {li: _device_zeros((1, 1, ring_rows, head_dim), device) for li in sm["layers"]}
            # Every ring row's index, which _spec_fixup matches against the rejected rows in fix_rows.
            sm["fix_ring_rows"] = ttnn.from_torch(
                torch.arange(ring_rows, dtype=torch.float32).reshape(1, 1, ring_rows, 1),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
            )
            info = torch.full((1, 1, 1, _FIX_INFO_W), -1, dtype=torch.int32)
            info[..., 0], info[..., 1] = 0, ring_rows
            sm["fix_info"] = ttnn.from_torch(
                info,
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(device) if device.get_num_devices() > 1 else None,
            )
            sm["fix_rows"] = ttnn.from_torch(
                torch.full((1, 1, 1, _FIX_ROWS), -1.0),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
            )
            if self._slotted:
                # Every ring row's session slot, against the fixing session's in fix_slot: only its rows are
                # snapshot (_spec_fixup).
                sm["fix_ring_slot"] = ttnn.from_torch(
                    torch.arange(ring_rows, dtype=torch.float32).div(window).floor().reshape(1, 1, ring_rows, 1),
                    dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,
                    device=device,
                )
                sm["fix_slot"] = _device_zeros((1, 1, 1, 1), device, ttnn.float32)
            sources = [li for li in sm["layers"] if li in cfg.kv_source_layer_ids and int(cfg.compress_ratios[li]) > 1]
            sm["deep_windows"] = bool(sources)
            # Several sessions' windows already hold _WIN_SLOT_ROWS rows per slot.
            for li in sources if not self._slotted else ():
                old_kv, old_gate = sm["scaches"][li].win_kv, sm["scaches"][li].win_gate
                win_kv = _device_zeros((1, 1, win_rows, head_dim), device)
                win_gate = _device_zeros((1, 1, win_rows, head_dim), device)
                # Every layer of the group aliases the source's window.
                for scache in sm["scaches"].values():
                    if scache.win_kv is old_kv:
                        scache.win_kv, scache.win_gate = win_kv, win_gate
                ttnn.deallocate(old_kv)
                ttnn.deallocate(old_gate)
            if sources:
                sm["win_cols"] = ttnn.from_torch(
                    torch.arange(win_rows, dtype=torch.float32).reshape(1, 1, 1, win_rows),
                    dtype=ttnn.float32,
                    layout=ttnn.TILE_LAYOUT,
                    device=device,
                )
        t = self.verify_rows
        if self._block_verify:
            self._prepare_block_verify()
        elif t > 1:
            split = [
                layer.layer_idx
                for layer in self.layers
                if layer.self_attn.is_index_source and layer.self_attn.indexer.split_keys
            ]
            if split:
                raise NotImplementedError(f"a verify step selects unsplit, but layers {split} split their keys")
            hc = cfg.hc_mult
            for sm in self.submeshes_io:
                device = sm["device"]
                # The Engram's verify layout, which every layer of a verify step keeps the streams in.
                sm["verify_streams_memory_config"] = width_sharded_l1_config(
                    t * hc, cfg.hidden_size, device, num_cores=_HC_COLLAPSE_CORES, tile_height=1
                )
                # The one session's slot, its row of every page table.
                sm["verify_page_row"] = _device_zeros([1], device, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
                selections = {}
                for li in sm["layers"]:
                    if not cfg.compress_ratios[li]:
                        continue
                    src = self._kv_source_of[li]
                    if DRAFTER == "dfly2":
                        # DFly2 reads layers 28 / 32 / 36's block selections after the verify: each index source of
                        # those keeps its own (the group's next index source would overwrite a shared buffer).
                        index_src = max(s for s in cfg.index_source_layer_ids if s <= li)
                        if index_src in DFLY2_TARGET_LAYERS:
                            src = (src, index_src)
                    if src not in selections:
                        rows = t * (window + cfg.index_topk)
                        selections[src] = (
                            _device_zeros((1, 1, rows, head_dim), device, layout=ttnn.ROW_MAJOR_LAYOUT),
                            _device_zeros((1, 1, rows, head_dim), device),
                        )
                    scache = sm["scaches"][li]
                    scache.sel_kv_rows, scache.sel_tile_rows = selections[src]
                if 0 in sm["layers"]:
                    one_hot = torch.zeros(1, t, 1, hc)
                    one_hot[..., 0] = 1
                    sm["verify_pre_mix_init"] = ttnn.from_torch(
                        one_hot, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
                    )
            self._prepare_verify_traces()
        self._spec_tids = {}
        self._spec_verified_in = None
        self._spec_step_in = None
        self.spec_device_accept = drafter and device_accept
        if not drafter:
            return
        if self._lm_head_traced is None:
            raise ValueError("the drafter copies the decode lm_head: pass lm_head to prepare_static_decode()")
        out_sm = self.submeshes_io[self._output_sm_index]
        # The block verify reads verify_rows - 1 proposals: the greedy draft computes only those.
        greedy_drafts = self.verify_rows - 1 if self._block_verify and DSPARK_BLOCK else None
        drafter_kwargs = {"use_prefetcher": self.use_prefetcher, "greedy_drafts": greedy_drafts, **drafter_kwargs}
        if self.drafter_on_stage:
            if device_accept:
                raise NotImplementedError("drafter_on_stage accepts on the host (the block verify's greedy accept)")
            # On the stage itself (see the class docstring): no link, the stage's lm_head, no rings of its own, and
            # its block FFNs on the persistent server as this model's requester.
            if len(self.submeshes_io) != 1 or self.moe_server is None:
                raise NotImplementedError("drafter_on_stage runs on the persistent layout's one stage")
            if not (self._block_verify and DSPARK_BLOCK and DSPARK_SERVER_MOE):
                raise NotImplementedError(
                    "drafter_on_stage drafts 4-row blocks on the persistent server: verify_rows=4, DSpark block mode "
                    "and its server MoE on"
                )
            device = out_sm["device"]
            link = None
            lm_head = self._lm_head_traced
            drafter_kwargs.update(
                use_prefetcher=False, moe_server=self.moe_server, moe_requester=self.moe_requester, server_only=True
            )
            logger.info(f"DSpark drafter on the stage's own row (requester {self.moe_requester} of the persistent MoE)")
        else:
            # Under persistent_moe the stage is row 4 and the MoE rows 5-7, so the drafter takes the row above it.
            drafter_row = pmoe.REQUESTER_ROW - 1 if self.moe_server is not None else self.num_submeshes
            if drafter_row >= self.mesh_devices // self.tp_size:
                raise ValueError(
                    f"the drafter runs on the row after the pipeline's {self.num_submeshes}, but the mesh has "
                    f"{self.mesh_devices // self.tp_size}: build with fewer num_stages"
                )
            server_mesh = getattr(self, "_drafter_mesh", None)
            device = (
                server_mesh
                if server_mesh is not None
                else self.device.create_submesh(ttnn.MeshShape(1, self.tp_size), ttnn.MeshCoordinate(drafter_row, 0))
            )
            link = self._create_socket_pair(out_sm["device"], device)
            logger.info(f"DSpark drafter on idle row {drafter_row}, its stash on output stage {out_sm['index']}")
            lm_head = DeepSeekV41LMHead(
                dequantized(self.loader, "lm_head.weight", translate=True),
                device,
                self.cache.file("lm_head"),
                dtype=self._lm_head_traced.weight.dtype,
            )
            if server_mesh is not None:
                # The greedy block draft's FFNs go to the persistent server as its on-demand requester 1.
                drafter_kwargs.update(moe_server=self.moe_server, moe_requester=1)
        if DRAFTER == "dfly2":
            if not self.drafter_on_stage:
                raise NotImplementedError("the DFly2 drafter runs on the persistent stage: drafter_on_stage")
            self.dspark = DeepSeekV41DFly2(
                self,
                device,
                lm_head,
                self._spec_rope["compress"],
                cache=self.cache,
                tp_size=self.tp_size,
                **drafter_kwargs,
            )
            logger.info(f"DFly2 drafter (greedy drafts per round: {self.dspark.greedy_drafts})")
            return
        self.dspark = DeepSeekV41DSpark(
            cfg,
            self.loader,
            device,
            lm_head,
            rope_main,
            cache=self.cache,
            tp_size=self.tp_size,
            stash_device=None if link is None else out_sm["device"],
            link=link,
            sessions=self._max_sessions,
            **drafter_kwargs,
        )
        taps = dict(zip(self.dspark.targets, self.dspark.stash))
        elsewhere = [li for li in taps if li not in out_sm["layers"]]
        if elsewhere:
            raise ValueError(f"DSpark target layers {elsewhere} are not on the output stage {out_sm['index']}")
        out_sm["taps"] = taps
        out_sm["tap_weights"] = ttnn.from_torch(
            torch.full((1, 1, 1, cfg.hc_mult), 1.0 / cfg.hc_mult),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=out_sm["device"],
        )
        if link is None:
            # The steps write their taps into the drafter's rings themselves (_write_drafter_step and
            # _write_drafter_block): nothing lands.
            return
        # Where a decode step's taps, packet and logits land on the drafter (_spec_write_step).
        vocab = cfg.vocab_size
        if vocab % _LOGIT_PAGE:
            raise ValueError(f"the step's logits go to the drafter in {_LOGIT_PAGE}-wide pages, but V is {vocab}")
        drafter = self.dspark.device
        self._spec_step_in = (
            _device_zeros((1, 1, 1, len(taps) * cfg.hidden_size), drafter, layout=ttnn.ROW_MAJOR_LAYOUT),
            _device_zeros((1, 1, 1, self._pkt_w), drafter, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            (
                _device_zeros((1, 1, vocab // _LOGIT_PAGE, _LOGIT_PAGE), drafter, layout=ttnn.ROW_MAJOR_LAYOUT)
                if device_accept
                else None
            ),
        )
        if t > 1:
            # Where the verify step's taps and packet land on the drafter (_spec_write_verified).
            self._spec_verified_in = (
                _device_zeros((1, 1, t, len(taps) * cfg.hidden_size), self.dspark.device, layout=ttnn.ROW_MAJOR_LAYOUT),
                _device_zeros((1, 1, 1, self._pkt_w), self.dspark.device, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT),
            )

    def _spec_fixup(self, sm: dict, masked: bool = False) -> None:
        """Undo the previous round's rejected rows on ``sm``, then snapshot its rings for this round.

        The ring rows listed in ``fix_rows`` (the rejected positions' slots, ``-1`` padded) get their shadow
        rows back. Every product is with 0 or 1, so the restore is exact. The compressor windows need no
        restore (see :meth:`prepare_spec_decode`).

        The snapshot copies every session's rows, unless ``masked``: then only the rows of the session slot in
        ``fix_slot`` are snapshot, so another session whose round left rejected rows in its own keeps the
        snapshot its next fixup restores them from. That costs three more ring-sized ops per layer, and the
        rings hold every session's rows, so :meth:`spec_fixup` masks only when another session needs it.
        """
        if _FUSED_FIXUP:
            # The span (fix_info[0:2], every slot or the fixing one's) and rejected rows come from fix_info.
            layers = list(sm["layers"])
            ttnn.experimental.deepseek.spec_ring_fixup(
                [sm["scaches"][li].kv for li in layers], [sm["ring_shadow"][li] for li in layers], sm["fix_info"]
            )
            return
        hit = ttnn.eq(sm["fix_ring_rows"], sm["fix_rows"])
        mask = ttnn.typecast(ttnn.max(hit, dim=-1, keepdim=True), ttnn.bfloat16)
        keep = ttnn.add(ttnn.neg(mask), 1.0)
        sel = ttnn.typecast(ttnn.eq(sm["fix_ring_slot"], sm["fix_slot"]), ttnn.bfloat16) if masked else None
        unsel = ttnn.add(ttnn.neg(sel), 1.0) if sel is not None else None
        for li in sm["layers"]:
            ring, shadow = sm["scaches"][li].kv, sm["ring_shadow"][li]
            ttnn.copy(ttnn.add(ttnn.multiply(ring, keep), ttnn.multiply(shadow, mask)), ring)
            if sel is None:
                ttnn.copy(ring, shadow)
            else:
                ttnn.copy(ttnn.add(ttnn.multiply(ring, sel), ttnn.multiply(shadow, unsel)), shadow)

    def capture_spec_traces(self, token_id, pos: int) -> None:
        """Compile and then capture the decode variants, every stage's fixup and the drafter's
        ``write_main`` / ``draft`` / both ``accept_draft`` / :meth:`_spec_write_step` (and, with traced verify,
        :meth:`_spec_write_verified`).

        All compile runs come before the first capture on any chip (see :meth:`_capture_traces`). They
        write zeros or the rows of ``pos``, which prefill overwrites. With ``verify_rows > 1`` the verify
        step's traces are compiled (after the decode variants, whose run fixes the output socket's pages) and
        captured too; with traced decode off, :meth:`_compile_verify` warms the eager verify instead.
        """
        if self.spec_window_rows is None:
            raise RuntimeError("call prepare_spec_decode() first")
        verify = self.verify_rows > 1 and self._lm_head_traced is not None and not self._block_verify
        if verify and self._eager_decode:
            self._compile_verify(token_id)
        self._use_server_rows(1)
        self.compile_traces(token_id, pos)
        verify_variants = self._compile_verify_traces(token_id) if verify and not self._eager_decode else []
        if self._block_verify:
            self._compile_block_verify(token_id)
        # A batch_block model with a drafter takes both: DSpark rounds and B=4 batch steps (prepare_batch_decode).
        batch = self.batch_block and "batch_tids" in self.submeshes_io[0]
        if batch:
            self._compile_batch_block(token_id)
        for sm in self.submeshes_io:
            self._spec_fixup(sm)
            if "fix_slot" in sm:
                self._spec_fixup(sm, masked=True)
        if self.dspark is not None:
            if self.dspark.link is not None:
                self.dspark.send_main()
            self.dspark.write_main()
            self.dspark.refresh_uniforms(1, accept=self.spec_device_accept)
            if not self.dspark.server_only:
                self.dspark.draft()
            self._use_server_rows_for_draft(quiesce=True)

            def l1_set():
                return {
                    (b.address, b.max_size_per_bank)
                    for b in ttnn._ttnn.reports.get_buffers(self.dspark.device)
                    if "L1" in str(b.buffer_type)
                }

            before = l1_set() if os.environ.get("DEEPSEEK_V41_DFLY2_L1_REPORT") else None
            self.dspark.draft(greedy=True)
            if isinstance(self.dspark, DeepSeekV41DFly2):
                self.dspark.draft(greedy=True, dense=False)
            if before is not None:
                import gc

                gc.collect()
                logger.info(
                    f"drafter compile left L1 buffers {sorted(l1_set() - before)}, freed {sorted(before - l1_set())}"
                )
            if self.spec_device_accept:
                for sampled in (False, True):
                    self.dspark.accept_draft(sampled)
            ttnn.synchronize_device(self.dspark.device)
        for sm in self.submeshes_io:
            ttnn.synchronize_device(sm["device"])
        # The block compile left the MoE server on block requests; the one-row traces are captured on one-row ones
        # (their requests and the server's programs differ).
        self._use_server_rows(1)
        self._capture_traces(token_id, pos)
        for sm in self.submeshes_io:
            tid = ttnn.begin_trace_capture(sm["device"], cq_id=0)
            with _trace_capture_guard():
                self._spec_fixup(sm)
            ttnn.end_trace_capture(sm["device"], tid, cq_id=0)
            sm["fix_tid"] = tid
            if "fix_slot" in sm:
                tid = ttnn.begin_trace_capture(sm["device"], cq_id=0)
                with _trace_capture_guard():
                    self._spec_fixup(sm, masked=True)
                ttnn.end_trace_capture(sm["device"], tid, cq_id=0)
                sm["fix_sel_tid"] = tid
        if self.dspark is not None:
            if self.dspark.link is not None:
                stash_device = self.dspark.stash_device
                tid = ttnn.begin_trace_capture(stash_device, cq_id=0)
                with _trace_capture_guard():
                    self.dspark.send_main()
                ttnn.end_trace_capture(stash_device, tid, cq_id=0)
                self._spec_tids["send_main"] = tid
            device = self.dspark.device
            if not isinstance(self.dspark, DeepSeekV41DFly2):  # DFly2 keeps no rings of its own
                tid = ttnn.begin_trace_capture(device, cq_id=0)
                with _trace_capture_guard():
                    self.dspark.write_main()
                ttnn.end_trace_capture(device, tid, cq_id=0)
                self._spec_tids["write_main"] = tid
            if not self.dspark.server_only:
                tid = ttnn.begin_trace_capture(device, cq_id=0)
                with _trace_capture_guard():
                    self.dspark.draft()
                ttnn.end_trace_capture(device, tid, cq_id=0)
                self._spec_tids["draft"] = tid
            if self.dspark.block_mode:
                # Its requests to the persistent server are 4-row ones (the server's sockets differ per mode).
                self._use_server_rows_for_draft(quiesce=True)
                # The block draft's programs key on their L1 inputs' placement, which the captures above moved: warm
                # them up again on the allocator state the capture sees.
                entries = device.num_program_cache_entries()
                self.dspark.draft(greedy=True)
                ttnn.synchronize_device(device)
                logger.info(
                    f"drafter block draft warm-up before capture: {device.num_program_cache_entries() - entries} new programs"
                )
            tid = ttnn.begin_trace_capture(device, cq_id=0)
            with _trace_capture_guard():
                self.dspark.draft(greedy=True, **({"dense": True} if isinstance(self.dspark, DeepSeekV41DFly2) else {}))
            ttnn.end_trace_capture(device, tid, cq_id=0)
            self._spec_tids["draft_greedy"] = tid
            if isinstance(self.dspark, DeepSeekV41DFly2):
                self.dspark.draft(greedy=True, dense=False)
                ttnn.synchronize_device(device)
                tid = ttnn.begin_trace_capture(device, cq_id=0)
                with _trace_capture_guard():
                    self.dspark.draft(greedy=True, dense=False)
                ttnn.end_trace_capture(device, tid, cq_id=0)
                self._spec_tids["draft_greedy_scored"] = tid
            for sampled in (False, True) if self.spec_device_accept else ():
                tid = ttnn.begin_trace_capture(device, cq_id=0)
                with _trace_capture_guard():
                    self.dspark.accept_draft(sampled)
                ttnn.end_trace_capture(device, tid, cq_id=0)
                self._spec_tids["accept_sampled" if sampled else "accept_greedy"] = tid
            # On the stage (no link) the decode and verify steps write the drafter's rings themselves.
            if self.dspark.link is not None:
                tid = ttnn.begin_trace_capture(device, cq_id=0)
                with _trace_capture_guard():
                    self._spec_write_step()
                ttnn.end_trace_capture(device, tid, cq_id=0)
                self._spec_tids["write_step"] = tid
            if self.dspark.link is not None and (verify_variants or self._block_verify):
                tid = ttnn.begin_trace_capture(device, cq_id=0)
                with _trace_capture_guard():
                    self._spec_write_verified()
                ttnn.end_trace_capture(device, tid, cq_id=0)
                self._spec_tids["write_verified"] = tid
        self._capture_verify_traces(verify_variants)
        if self._block_verify:
            self._capture_block_verify()
        if batch:
            self._capture_batch_block()
            self._batch_captured = True
        self._spec_captured = True

    def spec_fixup(self, rejected) -> None:
        """Queue every stage's fixup ahead of a verify round: restore the ring slots of the resident session's
        previous round's ``rejected`` positions, then snapshot the rings for this round.

        The snapshot leaves another session's rows alone while that session may still have rejected rows in
        them (it verified since its last fixup, :attr:`_spec_dirty`), so its next fixup restores them from its
        own snapshot and several sessions' rounds can be in flight at once. Otherwise, as with a single reply,
        it is the cheaper copy of every session's rows."""
        self._wait_replays_dispatched()
        window = self.sliding_window
        slot = self._resident_slot()
        held = tuple(sorted({slot * window + p % window for p in rejected}))
        if len(held) > _FIX_ROWS:
            raise ValueError(f"{len(held)} rejected rows, but a fixup restores at most {_FIX_ROWS}")
        rows = None
        if held != self._fix_rows_held:
            rows = torch.full((1, 1, 1, _FIX_ROWS), -1.0)
            rows[0, 0, 0, : len(held)] = torch.tensor(held, dtype=torch.float32)
            self._fix_rows_held = held
        masked = self._slotted and bool(self._spec_dirty - {slot})
        sel = None
        if masked and slot != self._fix_sel_slot:
            sel = torch.full((1, 1, 1, 1), float(slot))
            self._fix_sel_slot = slot
        info = None
        if _FUSED_FIXUP:
            span = (slot * window, window) if masked else (0, self._max_sessions * window)
            key = (span, held)
            if key != self._fix_info_held:
                info = torch.full((1, 1, 1, _FIX_INFO_W), -1, dtype=torch.int32)
                info[0, 0, 0, :2] = torch.tensor(span, dtype=torch.int32)
                info[0, 0, 0, 2 : 2 + len(held)] = torch.tensor(held, dtype=torch.int32)
                self._fix_info_held = key
            rows = sel = None
        for sm in self.submeshes_io:
            if info is not None:
                host_to_device(info, sm["fix_info"])
            if rows is not None:
                host_to_device(rows, sm["fix_rows"])
            if sel is not None:
                host_to_device(sel, sm["fix_slot"])
            ttnn.execute_trace(sm["device"], sm["fix_sel_tid" if masked else "fix_tid"], cq_id=0, blocking=False)
        self._spec_dirty.discard(slot)

    def spec_write_main(self, positions) -> None:
        """Queue the drafter's ``write_main`` for verified ``positions``, rejected ones included (the draft
        masks rows past its frontier), into the resident session's rings. Their stash rows must still be in the
        stash, which every session's steps write."""
        self._wait_replays_dispatched()
        self.dspark.set_main_rows(positions, self._resident_slot())
        if self.dspark.link is not None:
            ttnn.execute_trace(self.dspark.stash_device, self._spec_tids["send_main"], cq_id=0, blocking=False)
        ttnn.execute_trace(self.dspark.device, self._spec_tids["write_main"], cq_id=0, blocking=False)

    def spec_verify_async(self, tokens, start: int) -> None:
        """Dispatch the pipelined verify of ``tokens`` at ``start, start + 1, ..`` without reading anything back,
        for the caller to read the steps' outputs (:meth:`read_decoded_output`) and accept row by row.

        With a drafter, the drafter's receive of each step's row is held: the caller queues them in step order
        (:meth:`spec_release_writes`), one before reading each output, so a draft queued between two releases
        sees exactly the rows released before it. Every step must be released and read eventually: its output
        stage waits on both.

        The steps' outputs are read off the socket by a thread of its own (:meth:`_ensure_spec_reader`), so the
        previous round's abandoned rows (:meth:`spec_discard_outputs`) need not be drained first: this block
        follows them down the pipeline while they finish on the last stages. Were the dispatching thread also
        the reader, this block on top of them would overfill the pipeline and wedge the host in the packet
        writes, which block on the Engram FIFO while the device waits for a read that cannot come (see
        :meth:`_write_engram_rows`). The host runtime's output thread already reads every output as it lands, so
        with it running the outputs are read off that thread's queue instead.
        """
        if self._eager_decode:
            raise RuntimeError("a streamed verify replays the decode traces: build with traced decode")
        tokens = list(tokens)
        positions = range(start, start + len(tokens))
        self.ensure_session_capacity(positions[-1])
        if self._host is None:
            self._ensure_spec_reader()
        self._spec_dirty.add(self._resident_slot())
        self._spec_hold_writes = True
        try:
            self.replay_traced_ahead(positions, tokens)
        finally:
            self._spec_hold_writes = False
        if self._host is None:
            self._spec_expected += len(tokens)
            for _ in tokens:
                self._spec_tickets.put(True)
        for token, pos in zip(tokens, positions):
            self.write_step_packet(token, pos)

    def _ensure_spec_reader(self) -> None:
        """Start the daemon thread that reads one output off the socket per ticket :meth:`spec_verify_async` posts."""
        if self._spec_reader is not None:
            return

        def _run() -> None:
            for _ in iter(self._spec_tickets.get, None):
                try:
                    self._spec_outs.put(self._read_socket_output())
                except BaseException as exc:  # re-raised on the caller's thread by _read_step_output
                    self._spec_outs.put(exc)
                    return

        self._spec_reader = threading.Thread(target=_run, name="spec-reader", daemon=True)
        self._spec_reader.start()

    def spec_release_writes(self, steps: int = 1) -> None:
        """Queue the drafter's receive of the next ``steps`` held rows (:meth:`spec_verify_async`). A drafter on the
        stage (``drafter_on_stage``) receives nothing: the steps wrote its rings."""
        if self.dspark.link is None:
            return
        with self._cq_lock:
            for _ in range(steps):
                ttnn.execute_trace(self.dspark.device, self._spec_tids["write_step"], cq_id=0, blocking=False)

    def spec_state(self) -> dict:
        """Where a speculative round's host-side book-keeping stands, for progress logs and stall dumps.

        ``replays`` (replays the thread has not dispatched yet) and ``packets`` (steps posted whose packet
        is not written yet) are the two queues a round can be waiting on; ``stale`` outputs and ``held``
        rows are the steps the drafter has yet to receive, which the caller releases one at a time.
        """
        resident = self._resident[0] if self._resident else None
        return {
            "pos": self._session_pos.get(resident) if resident is not None else None,
            "held": self._spec_hold_writes,
            "stale": self._stale_outputs,
            "unread": self._spec_expected,
            "packets": len(self._packet_sids),
            "replays": self._replay_queue.unfinished_tasks,
            "drafter": self.dspark is not None,
        }

    def spec_discard_outputs(self, steps: int) -> None:
        """Mark the next ``steps`` unread outputs as unwanted: the next read drops them first."""
        self._stale_outputs += steps

    def drain_stale_outputs(self) -> None:
        """Read and drop the outputs :meth:`spec_discard_outputs` marked, so no step is left waiting on the host."""
        while self._stale_outputs:
            self._stale_outputs -= 1
            self._read_step_output()

    def read_decoded_output(self) -> torch.Tensor:
        """V4's :meth:`~DeepSeekV4Model.read_decoded_output`, past the stale outputs (:meth:`drain_stale_outputs`)."""
        self.drain_stale_outputs()
        return self._read_step_output()

    def _read_step_output(self) -> torch.Tensor:
        """The oldest unread step's output: off the streamed verify's reader while it has some, else the socket."""
        if self._spec_expected:
            self._spec_expected -= 1
            out = self._spec_outs.get()
            if isinstance(out, BaseException):
                raise out
            return out
        return self._read_socket_output()

    def _read_socket_output(self) -> torch.Tensor:
        if self._host is None:
            return super().read_decoded_output()
        out = torch.frombuffer(self._host.read_output(), dtype=self._out_torch_dtype)
        return out.reshape(self._decode_batch, 1, -1)

    def start_host_runtime(self, cpus=(), counters_path: Optional[str] = None) -> None:
        """Hand the traced decode step's host work to the Rust host runtime (:mod:`.host_rs`): from now on every
        step's trace replays are issued by one thread per stage, and its packet, Engram rows and output move on
        threads of their own, none holding the GIL. The submeshes and sockets stay this model's, handed over by
        address. Call once the decode traces are captured and with no step in flight; Python then only writes
        the packet and Engram sockets (or reads the output socket) with no step in flight, as prefill and the
        vision row writes already do. ``cpus`` pins the threads (output, packet, Engram layers, stages);
        ``counters_path`` is a file the runtime keeps its counters in, for the web monitor (``demo/monitor.py``).

        With a DSpark drafter (capture its traces first) the packets carry its ring row, and this thread keeps the
        drafter's queue: each step's receive of its row (:meth:`_execute_traces`, or :meth:`spec_release_writes`
        for a held one) and the draft. A round's stage work beyond the steps (:meth:`spec_fixup`,
        :meth:`spec_write_main`) is queued here too, once the stage threads have issued every posted replay.

        The persistent stage's verify blocks (:meth:`decode_verify_block`) run on it too: the runtime's stage thread
        replays the block's trace in order with the decode steps, its packet thread writes the block's packet and
        hashes its tokens, and its Engram threads write every row's Engram rows; the block's output is a decode
        step's page."""
        if self._host is not None:
            return
        if self._eager_decode or not self._traced_captured:
            raise RuntimeError("the host runtime replays the decode traces: capture them first")
        if self.verify_rows > 1 and not self._block_verify:
            raise NotImplementedError("the parallel verify reads its block's logits off the socket: use verify_rows=1")
        if not isinstance(self._engram_lookup, (host_rs.RustEngramLookup, type(None))):
            raise RuntimeError("the host runtime needs the Rust Engram lookup, which DEEPSEEK_V41_RUST_HOST turned off")
        self._wait_replays_dispatched()
        keys = list(self.submeshes_io[0]["tids"])
        if any(set(sm["tids"]) != set(keys) for sm in self.submeshes_io):
            raise RuntimeError("the stages captured different trace variants")
        rows, cols = self._out_plan
        self._host = host_rs.module().DecodeHost(
            stages=[host_rs.native_handle(sm["device"]) for sm in self.submeshes_io],
            variants=[[int(sm["tids"][key]) for sm in self.submeshes_io] for key in keys],
            packet_socket=host_rs.native_handle(self._pkt_socket),
            batch=self._decode_batch,
            sliding_window=self.sliding_window,
            win_slot_rows=_WIN_SLOT_ROWS,
            output_socket=host_rs.native_handle(self._out_socket),
            output_step_bytes=rows * cols * self._out_torch_dtype.itemsize,
            engram=self._engram_lookup.rust if self._engram_lookup is not None else None,
            engram_sockets=[
                (layer_idx, [host_rs.native_handle(s) for s in engram.sockets], engram.local_kin)
                for layer_idx, engram in self._engram_layers
            ],
            cpus=list(cpus),
            counters_path=counters_path,
            drafter_ring_rows=self.dspark.ring_rows if self.dspark is not None else 0,
        )
        self._host_variants = {key: i for i, key in enumerate(keys)}
        logger.info(
            f"host runtime: {len(self.submeshes_io)} stage dispatch threads, {len(keys)} trace variants, "
            f"{len(self._engram_layers)} Engram writers"
        )

    @property
    def host_runtime_running(self) -> bool:
        return self._host is not None

    def host_runtime_stats(self) -> Optional[dict]:
        """``{name: (count, mean us)}`` of the host runtime's threads, or None without one."""
        return None if self._host is None else self._host.stats()

    def _wait_replays_dispatched(self) -> None:
        if self._host is not None:
            self._host.drain()
            return
        super()._wait_replays_dispatched()

    def shutdown(self) -> None:
        reader, self._spec_reader = self._spec_reader, None
        if reader is not None:
            self._spec_tickets.put(None)
            # A ticket whose step never ran leaves the reader parked on the socket for good.
            reader.join(timeout=5.0)
        host, self._host = self._host, None
        if host is not None:
            host.close()
        super().shutdown()
        # After the replay thread: the stop request queues behind every step already dispatched to the stage.
        if self.moe_server is not None and self._owns_moe_server:
            self.moe_server.stop()

    def _launch_moe_server(self, num_layers: int) -> None:
        """Load layers ``0 .. num_layers - 1``'s MoE at TP12 on :attr:`moe_mesh` and launch the persistent op, its
        one requester the decode stage. Its sockets take L1 on the stage before the Engram sockets and the rings."""
        start = time.perf_counter()

        def log(layer):
            if (layer + 1) % 10 == 0 or layer == num_layers - 1:
                logger.info(
                    f"MoE of layers 0..{layer} on the TP12 MoE mesh ({time.perf_counter() - start:.0f}s so far)"
                )

        moes = pmoe.build_moe_layers(self.config, self.loader, self.moe_mesh, self.cache, range(num_layers), log=log)
        # The model's own layers' TP12 blocks, for the prefill MoE (build_prefill) to read in place.
        self._server_moes = {li: moes[li] for li in range(num_layers)}
        meshes, rows = [self.submeshes[0]], [pmoe.REQUESTER_ROW]
        # The DSpark drafter's MoE on this server (DSPARK_SERVER_MOE): its row-3 mesh is the server's on-demand
        # requester 1 and its stages are layers DSPARK_LAYER_BASE + s. The sockets take L1 on row 3 before the drafter
        # (prepare_spec_decode) builds there.
        self._drafter_mesh = None
        # (A batch_block model's 4-row blocks are batch steps: it has no drafter.)
        if DSPARK_SERVER_MOE and self.verify_rows == 4 and DSPARK_BLOCK and not self.batch_block:
            self._drafter_mesh = self.device.create_submesh(
                ttnn.MeshShape(1, self.tp_size), ttnn.MeshCoordinate(pmoe.REQUESTER_ROW - 1, 0)
            )
            moes.update(pmoe.build_dspark_server_layers(self.config, self.loader, self.moe_mesh, self.cache))
            meshes.append(self._drafter_mesh)
            rows.append(pmoe.REQUESTER_ROW - 1)
        self.moe_server = pmoe.PersistentMoE(
            self.moe_mesh,
            meshes,
            moes,
            single_senders=pmoe.single_senders(rows),
            # A verify block's requests: the server switches between the two (_use_server_rows).
            block_rows=self.verify_rows if self.verify_rows > 1 else 0,
            **({"on_demand": [1]} if self._drafter_mesh is not None else {}),
            # Image tokens rank with each layer's bias_vl: its image twin row (see PersistentMoE).
            image_bias=bool(self.image_rows),
        )
        logger.info(f"persistent MoE launched over layers 0..{num_layers - 1} ({time.perf_counter() - start:.0f}s)")
        logger.debug(f"stage before its layers: {_l1_report(self.submeshes[0])}")

    def _send_step_row(self, tapped: dict, taps: dict, pkt: ttnn.Tensor) -> None:
        """On the output stage, inside a decode step: send the step's target-layer means ``[1, 1, 1, targets * D]``
        (``tapped`` by layer, in the stash's target order) and its packet to the drafter, which writes them into
        its rings (:meth:`_spec_write_step`), rejected verify rows included.

        The sends wait for the drafter's receives. A replay queues those as the drafter's trace
        (:meth:`_execute_traces`, or :meth:`spec_release_writes` for a held step); a compile run or an eager
        step queues them eagerly right here: the stage stalls on this send, and with it the host's enqueue of
        the rest of the step once its queue fills. A capture records only the sends.
        """
        rows = ttnn.concat([tapped[target] for target in taps], dim=-1)
        if self.dspark.link is None:
            # The drafter is on this stage (drafter_on_stage): the step writes its rings itself.
            self._write_drafter_step(rows, pkt)
            rows.deallocate(True)
            for part in tapped.values():
                part.deallocate(True)
            return
        sender = self.dspark.link[0]
        ttnn.experimental.send_direct_async(rows, sender)
        ttnn.experimental.send_direct_async(pkt, sender)
        rows.deallocate(True)
        for part in tapped.values():
            part.deallocate(True)
        if not v4_common._IN_TRACE_CAPTURE:
            self._spec_write_step()

    def _send_step_logits(self, logits: ttnn.Tensor) -> None:
        """On the output stage, after :meth:`_send_step_row`: send the step's logits ``[1, 1, 1, V]`` to the
        drafter, as ``[1, 1, V / 2020, 2020]`` ROW_MAJOR pages, for its device accept. :meth:`_spec_write_step`
        already waits for them.

        Reshaped before the untilize, as in :meth:`_send_output`: untilizing one vocab-wide row needs circular
        buffers past the L1 the stage's prefetcher rings leave."""
        if self.dspark.link is None:
            raise NotImplementedError("drafter_on_stage has no device accept")
        pages = ttnn.to_layout(ttnn.reshape(logits, [1, 1, -1, _LOGIT_PAGE]), ttnn.ROW_MAJOR_LAYOUT)
        ttnn.experimental.send_direct_async(pages, self.dspark.link[0])
        pages.deallocate(True)

    def _spec_write_step(self) -> None:
        """On the drafter: receive one decode step's row, packet and (with ``device_accept``) logits
        (:meth:`_send_step_row`, :meth:`_send_step_logits`), write the row's ``main_kv`` into the drafter rings at
        the packet's position and drafter ring row (:meth:`_build_packet`) and keep the logits for the accept."""
        rows, pkt, logits = self._spec_step_in
        receiver = self.dspark.link[1]
        ttnn.experimental.recv_direct_async(rows, receiver)
        ttnn.experimental.recv_direct_async(pkt, receiver)
        ring_row = self._write_drafter_step(rows, pkt)
        if self.spec_device_accept:
            ttnn.experimental.recv_direct_async(logits, receiver)
            self.dspark.write_logits(ttnn.reshape(logits, [1, 1, 1, self.config.vocab_size]), ring_row)

    def _write_drafter_step(self, rows: ttnn.Tensor, pkt: ttnn.Tensor) -> ttnn.Tensor:
        """Write one decode step's target-layer means ``rows`` ``[1, 1, 1, targets * D]`` into the drafter's rings at
        its packet's position and drafter ring row (:meth:`_build_packet`), on the drafter's device; returns the
        ring row ``[1, 1, 1, 1]``."""
        positions = ttnn.typecast(ttnn.reshape(ttnn.slice(pkt, [0, 0, 0, 2], [1, 1, 1, 3]), [1, 1]), ttnn.uint32)
        ring_row = ttnn.slice(pkt, [0, 0, 0, 6], [1, 1, 1, 7])
        self.dspark.write_rows(rows, positions, ttnn.reshape(ring_row, [1]))
        return ring_row

    def _spec_write_verified(self) -> None:
        """On the drafter: receive what the output stage's verify step sends after its last tap (the block's
        target-layer means and its packet, see :meth:`_verify_submesh_static`) and write the block into the
        drafter rings, rejected rows included, as :meth:`spec_write_main` would for its positions."""
        rows, pkt = self._spec_verified_in
        receiver = self.dspark.link[1]
        ttnn.experimental.recv_direct_async(rows, receiver)
        ttnn.experimental.recv_direct_async(pkt, receiver)
        self._write_drafter_block(rows, pkt)

    def _write_drafter_block(self, rows: ttnn.Tensor, pkt: ttnn.Tensor) -> None:
        """Write a verify step's block of target-layer means ``rows`` ``[1, 1, T, targets * D]`` into the drafter's
        rings at the verify packet's positions and drafter ring rows, rejected rows included, on the drafter's
        device."""
        t = self.verify_rows
        (pos_at, _), (slot_at, _) = self._verify_fields["pos"], self._verify_fields["dspark_slot"]
        positions = ttnn.typecast(
            ttnn.reshape(ttnn.slice(pkt, [0, 0, 0, pos_at], [1, 1, 1, pos_at + t]), [1, t]), ttnn.uint32
        )
        slots = ttnn.reshape(ttnn.slice(pkt, [0, 0, 0, slot_at], [1, 1, 1, slot_at + t]), [t])
        self.dspark.write_rows(rows, positions, slots)

    # -- DSpark verify on the persistent stage: every layer as (T, 32)-tiled block ops, one traced step -- #
    def _use_server_rows_for_draft(self, quiesce: bool = False) -> None:
        """The greedy block draft sends its FFNs to the persistent server as 4-row requests (DSPARK_SERVER_MOE): put
        the server in that mode first. The drafter is the server's on-demand requester, so it may send only while no
        stage request is outstanding: every draft comes after a step whose output the host has read (or, at compile
        time, after a synchronize: ``quiesce``)."""
        if self.dspark is not None and self.dspark.moe_server is not None:
            if quiesce:
                for sm in self.submeshes_io:
                    ttnn.synchronize_device(sm["device"])
            self._use_server_rows(self.verify_rows)

    def _use_server_rows(self, rows: int) -> None:
        """Have the persistent MoE serve ``rows``-row requests (one row for plain decode, ``verify_rows`` for a verify
        block), switching once every step already dispatched is in the stage's queue."""
        server = self.moe_server
        if server is None or server.rows == rows:
            return
        captured = getattr(self, "_spec_captured", False) or getattr(self, "_batch_captured", False)
        if server.mixed and captured and _FREEZE_SERVER_ROWS:
            # One launch serves both and every request is in a captured trace: the server's default request rows only
            # matter to compiles and captures, so serving steps leave them be (several instances share them).
            return
        self._wait_replays_dispatched()
        t0 = time.perf_counter()
        server.use_rows(rows)
        logger.debug(f"persistent MoE now serves {rows}-row requests ({1000 * (time.perf_counter() - t0):.1f} ms)")

    def _prepare_block_verify(self) -> None:
        """What the block verify step reads besides the layers' own buffers: the staging tensor of the block's new kv
        rows, ``pre_mix`` of the first layer, the final norm's and the drafter taps' gains as ``(T, 32)`` blocks, the
        stage's ``(T, 32)`` streams layout and a ``T``-row device sampler (whose page is the decode output's).
        Called from :meth:`prepare_spec_decode`."""
        if len(self.submeshes_io) != 1:
            raise NotImplementedError("the block verify runs on the persistent layout's one stage")
        if "block_tids" in self.submeshes_io[0]:
            return  # a batch_block model with a drafter: prepare_batch_decode and prepare_spec_decode both call it
        if self.device_sampler is None or self._lm_head_traced is None:
            raise NotImplementedError(
                "the block verify sends its rows' tokens in the decode output's pages: prepare with device_sampling"
            )
        cfg, t = self.config, self.verify_rows
        hc, d = cfg.hc_mult, cfg.hidden_size
        sm = self.submeshes_io[0]
        device = sm["device"]
        tile = ttnn.Tile((t, ttnn.TILE_SIZE))

        def const(x, layout=ttnn.TILE_LAYOUT, **kw):
            return ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=layout, device=device, **kw)

        sm["block_streams_config"] = self.moe_server.streams_memory_config(device, hc, rows=t)
        sm["block_staging"] = const(
            torch.zeros(1, 1, ttnn.TILE_SIZE, cfg.head_dim), memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        # attention_qkv_decode also writes the block's kv rows here, ROW_MAJOR on one core: the ring commit's input.
        sm["block_commit_rows"] = const(
            torch.zeros(1, 1, t, cfg.head_dim),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=self.layers[sm["layers"][0]].self_attn._commit_rows_config(t),
        )
        one_hot = torch.zeros(1, t, 1, hc)
        one_hot[..., 0] = 1
        sm["block_pre_mix_init"] = const(one_hot)
        sm["block_final_gain"] = _gain_block(self.norm.weight, t, device)
        # The taps are stream means: the block hyper-connection's collapse with a uniform pre_mix, through its fused
        # norm with eps 2^40 and gain 2^20, which leaves x * (1 + O(mean(x^2) / 2^41)) -- the same factor on every
        # row, which the drafter's own RMSNorm of its main projection cancels.
        sm["block_tap_pre_mix"] = const(torch.full((1, t, 1, hc), 1.0 / hc))
        sm["block_tap_gain"] = const(
            torch.full((1, 1, t, d), float(2**20)), tile=tile, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        sm["block_tids"], sm["block_outs"] = {}, {}
        # The image twins of the full blocks (with image_rows): a block of image-span tokens, whose MoE requests name
        # the server's image twin rows. KV-only blocks have none: an image block always runs the full block.
        sm["image_block_tids"], sm["image_block_outs"] = {}, {}
        selections = {}
        cand_rows = None
        for li in sm["layers"]:
            if not cfg.compress_ratios[li]:
                continue
            src = self._kv_source_of[li]
            if src not in selections:
                rows = t * cfg.index_topk
                selections[src] = (
                    _device_zeros((1, 1, rows, cfg.head_dim), device, layout=ttnn.ROW_MAJOR_LAYOUT),
                    _device_zeros((1, 1, rows, cfg.head_dim), device),
                )
            scache = sm["scaches"][li]
            scache.sel_kv_rows, scache.sel_tile_rows = selections[src]
            if self._candidate_group is not None and src == self._candidate_group:
                if cand_rows is None:
                    builds_pool = any(w in self._pool_builders for w in sm["layers"])
                    cand_rows = candidate_buffers(device, cfg, with_pool=builds_pool, rows=t)
                for k, v in cand_rows.items():
                    setattr(scache, k, v)
        self.verify_sampler = DeepSeekV41DeviceSampler(
            self._lm_head_traced.device,
            self._lm_head_traced.weight.shape[-1],
            self.system_config.pipeline.pcie_alignment,
            rows=t,
        )
        if self.verify_sampler.out_words != self.device_sampler.out_words:
            raise NotImplementedError("the verify block's token page must be the decode output's page")
        if self.device_sampler.temperature:  # (the verify block draws its rows at the decode step's temperature)
            self.verify_sampler.set_sampling(self.device_sampler.temperature, self.device_sampler.seed + 1)
        # The KV-only block: the layers that write the shared compressed KV and index keys. Its step still sends one
        # output page (zeros), so the host reads and synchronizes on it like a verify block's.
        last_source = max(i for i in cfg.kv_source_layer_ids if i < self.num_layers)
        sm["kv_block_layers"] = [li for li in sm["layers"] if li <= last_source]
        if KV_ONLY_BLOCKS and any(li > last_source for li, _ in self._engram_layers):
            # The host writes every Engram layer's rows for a block; the KV-only step would leave some unread.
            raise NotImplementedError("an Engram layer after the last kv source: set DEEPSEEK_V41_KV_ONLY_BLOCKS=0")
        sm["kv_block_tids"], sm["kv_block_outs"] = {}, {}
        sm["kv_block_done"] = _device_zeros(
            [1, 1, 1, self.verify_sampler.out_words], self._lm_head_traced.device, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT
        )

    def _block_dense(self, pos: int) -> bool:
        """Whether every compressed group still selects densely (at most ``index_topk`` closed groups) at the block's
        last row."""
        t, topk = self.verify_rows, self.config.index_topk
        ratios = {int(r) for r in self.config.compress_ratios[: self.num_layers] if int(r)}
        return all((pos + t) // r <= topk for r in ratios)

    def _block_dense_ratios(self, pos: int) -> frozenset[int]:
        """The ratios whose index sources select densely across all ``verify_rows`` rows of the block at ``pos``."""
        if not DENSE_SELECT:
            return frozenset()
        cfg, t = self.config, self.verify_rows
        ratios = {int(cfg.compress_ratios[li]) for li in cfg.index_source_layer_ids if li < self.num_layers}
        return frozenset(r for r in ratios if (pos + t) // r <= cfg.index_topk)

    def _block_two_level(self, pos: int) -> bool:
        """Whether any row in the block at ``pos`` has outgrown the candidate pool."""
        return self._two_level(pos + self.verify_rows - 1)

    def _block_variant_key(self, pos: int, kv_only: bool = False) -> tuple[bool, frozenset[int], bool, frozenset[int]]:
        """``(odd, dense ratios, two-level, split layers)`` for the verify block starting at ``pos``; with ``kv_only``,
        of the KV-only block (split layers among its layers only)."""
        cfg = self.config
        dense = self._block_dense_ratios(pos)
        two_level = (
            self._block_two_level(pos)
            and self._candidate_group is not None
            and int(cfg.compress_ratios[self._candidate_group]) not in dense
        )
        layers = self.submeshes_io[0]["kv_block_layers"] if kv_only else range(self.num_layers)
        split = frozenset(
            li for li in self._split_layers(pos) if int(cfg.compress_ratios[li]) not in dense and li in layers
        )
        return (pos % 2 == 1, dense, two_level, split)

    def _reachable_block_variants(
        self, kv_only: bool = False
    ) -> list[tuple[bool, frozenset[int], bool, frozenset[int]]]:
        """Every block verify variant (``kv_only``: KV-only block variant) reachable below ``max_seq`` (both even and
        odd parities at each transition)."""
        cfg, t = self.config, self.verify_rows
        starts = {0}
        for li in cfg.index_source_layer_ids:
            if li >= self.num_layers:
                continue
            r = int(cfg.compress_ratios[li])
            starts.add(max(0, (cfg.index_topk + 1) * r - t))
        if self._candidate_group is not None:
            r = int(cfg.compress_ratios[self._candidate_group])
            starts.add(max(0, (cfg.candidate_topk_blocks * cfg.candidate_block_size + 1) * r - t))
        for start in self._split_from.values():
            starts.add(start)
        positions = [p for s in sorted(starts) for p in (s, s + 1) if p < self._decode_max_seq]
        return list(dict.fromkeys(self._block_variant_key(p, kv_only) for p in positions))

    def _block_verify_packet(self, ids: list[int], pos: int, slot: Optional[int] = None) -> torch.Tensor:
        """The verify block's INT32 socket page: its tokens at ``pos ..`` of the session in slot ``slot`` (default: the
        resident session's), whose ring, window, ``dense_kv`` and page-table rows the block reads and writes."""
        t = self.verify_rows
        if slot is None:
            slot = self._resident_slot()
        positions = list(range(pos, pos + t))
        values = {
            "token": ids,
            "pos": positions,
            "start2": [p - 1 for p in positions if (p + 1) % 2 == 0],
            "dspark_slot": [self.dspark.ring_row(slot, p) for p in positions] if self.dspark is not None else [0] * t,
            "slot": [slot],
        }
        packet = torch.zeros(1, 1, 1, self._pkt_w, dtype=torch.int32)
        for name, (offset, _) in self._verify_fields.items():
            row = values[name]
            packet[0, 0, 0, offset : offset + len(row)] = torch.tensor(row, dtype=torch.int32)
        return packet

    def _block_context(self, sm: dict, pkt: ttnn.Tensor, variant: tuple) -> dict:
        """The block's per-row integers and RoPE rows, from one decode_step_context program. Every row is the
        packet's session's (its ``slot``): its ring and window slots, its ``dense_kv`` rows and its page-table row,
        as a one-row slotted step of that session reads and writes them."""
        odd, dense, two_level, split = variant
        t, window, topk = self.verify_rows, self.sliding_window, self.config.index_topk
        win_rows = self.spec_window_rows
        tok0, pos0, st0, slot0 = (self._verify_fields[n][0] for n in ("token", "pos", "start2", "slot"))
        sb = StepContextBuilder(pkt, sm["rope_tables"])
        sb.add_int("token", [1, t], [term(tok0 + j) for j in range(t)], ttnn.uint32)
        sb.add_int(
            "ring_slots",
            [t],
            [term(pos0 + j, mode="mod", div=window, add_field=slot0, add_mul=window) for j in range(t)],
        )
        for family in sm["rope_tables"]:
            sb.add_rope(("rope", family), family, pos0, rows=t, tile_height=t)
        zero = term(-1, mul=0)
        for ratio in [0] + list(sm["ratios"]):
            counts = [
                term(pos0 + j, pre_add=1, mode="div", div=ratio, clamp_max=topk) if ratio else zero for j in range(t)
            ]
            # [p, the slot's first ring row, its first dense_kv row (a dense group) or 0, 0, n_0 ..]
            ring_first = term(slot0, mul=window)
            sel_first = term(slot0, mul=topk) if ratio in dense else zero
            sb.add_int(("lengths", ratio), [1, 1, 1, 4 + t], [term(pos0), ring_first, sel_first, zero] + counts)
        if 2 in sm["kv_ratios"]:
            sb.add_int(
                ("win_slot", 2),
                [t],
                [term(pos0 + j, mode="mod", div=win_rows, add_field=slot0, add_mul=_WIN_SLOT_ROWS) for j in range(t)],
            )
            sb.add_int(
                ("prev_slot", 2),
                [1],
                [term(pos0, pre_add=win_rows - 1, mode="mod", div=win_rows, add_field=slot0, add_mul=_WIN_SLOT_ROWS)],
            )
            sb.add_rope(("win_rope", 2), "compress", st0, rows=t // 2)
            sb.add_int(("entry", 2), [t // 2], [term(st0 + g, pre_add=1, mode="div", div=2) for g in range(t // 2)])
            if 2 in dense:
                # The closing groups' rows of the session's dense_kv rows (slot * index_topk ..).
                sb.add_int(
                    ("dense_entry", 2),
                    [t // 2],
                    [term(st0 + g, pre_add=1, mode="div", div=2, add_field=slot0, add_mul=topk) for g in range(t // 2)],
                )
        if 1 in sm["kv_ratios"]:
            sb.add_int(("entry", 1), [t], [term(pos0 + j) for j in range(t)])
            if 1 in dense:
                sb.add_int(("dense_entry", 1), [t], [term(pos0 + j, add_field=slot0, add_mul=topk) for j in range(t)])
        sb.add_int("page_row", [1], [term(slot0)])
        sparse_ratios = [r for r in sm["index_ratios"] if r not in dense]
        for ratio in sparse_ratios:
            sb.add_int(
                ("index_pos", ratio),
                [t],
                [term(pos0 + j, pre_add=1, mode="div", div=ratio, mul=_SELECT_KV_RATE, post_add=-1) for j in range(t)],
            )
        if sparse_ratios:
            # untilize requires 32-high tiles; request a 32x32 copy of the compress RoPE rows for ROW_MAJOR select_kv.
            sb.add_rope(("rope_row", "compress"), "compress", pos0, rows=t, tile_height=32)
        out = sb.run()
        cos_row = sin_row = None
        if sparse_ratios:
            cos_c, sin_c, neg_sin_c = out[("rope_row", "compress")]
            cos_row = ttnn.to_layout(cos_c, ttnn.ROW_MAJOR_LAYOUT)
            sin_row = ttnn.to_layout(sin_c, ttnn.ROW_MAJOR_LAYOUT)
            for tensor in (cos_c, sin_c, neg_sin_c):
                ttnn.deallocate(tensor)
        ctx = {
            "token": out["token"],
            "ring_slots": out["ring_slots"],
            "rope": {family: out[("rope", family)] for family in sm["rope_tables"]},
            "lengths": {r: out[("lengths", r)] for r in [0] + list(sm["ratios"])},
            "win_slot": out.get(("win_slot", 2)),
            "prev_slot": out.get(("prev_slot", 2)),
            "win_rope": out.get(("win_rope", 2)),
            "entry": {r: out[("entry", r)] for r in sm["kv_ratios"]},
            "dense_entry": {r: out[("dense_entry", r)] for r in sm["kv_ratios"] if ("dense_entry", r) in out},
            "index_pos": {r: out[("index_pos", r)] for r in sparse_ratios},
            "cos_row": cos_row,
            "sin_row": sin_row,
            "odd": odd,
            "dense": dense,
            "two_level": two_level,
            "split": split,
            "staging": sm["block_staging"],
            "commit_rows": sm.get("block_commit_rows"),
            "page_row": out["page_row"],
        }
        return ctx

    def _block_attention_inputs(self, attn, ctx: dict) -> dict:
        r = attn.compress_ratio
        cos, sin, neg_sin = ctx["rope"]["main" if r == 0 else "compress"]
        is_dense = r == 0 or r in ctx["dense"]
        inputs = dict(
            cos=cos,
            sin=sin,
            neg_sin=neg_sin,
            staging=ctx["staging"],
            commit_rows=ctx["commit_rows"],
            lengths=ctx["lengths"][r],
            ring_slots=ctx["ring_slots"],
            dense=is_dense,
        )
        if attn.is_kv_source:
            # A dense group's dense_kv row: its entry in the session's rows (slot * index_topk ..).
            inputs.update(
                entry=ctx["entry"][r],
                dense_entry=ctx["dense_entry"][r] if is_dense else None,
                page_row=ctx["page_row"],
                start_odd=ctx["odd"],
            )
            if r == 2:
                cos_win, sin_win, _ = ctx["win_rope"]
                inputs.update(win_slot=ctx["win_slot"], prev_slot=ctx["prev_slot"], cos_win=cos_win, sin_win=sin_win)
            else:
                inputs.update(cos_win=cos, sin_win=sin)
        if attn.is_index_source and not is_dense:
            inputs.update(
                cos_row=ctx["cos_row"],
                sin_row=ctx["sin_row"],
                index_pos=ctx["index_pos"][r],
                page_row=ctx["page_row"],
                split_keys=attn.layer_idx in ctx["split"],
            )
            if ctx["two_level"] and attn.layer_idx in self._candidate_layers:
                inputs.update(
                    candidates=True,
                    build_pool=attn.layer_idx in self._pool_builders,
                )
        return inputs

    def _block_rows(self, hc_module, streams: ttnn.Tensor, pre_mix: ttnn.Tensor, gain, eps: float) -> ttnn.Tensor:
        """``rms_norm(sum_h pre_mix[j, h] * streams[h, j]) * gain`` of every block row, as ROW_MAJOR ``[1, 1, T, D]``
        DRAM: the block hyper-connection's collapse (its own mixes are dropped), a ``(T, 32)`` block on the collapse
        cores, then sharded_rmsnorm, which un-tiles the rows as it writes them."""
        post, comb, collapsed, pre = hc_module(streams, pre_mix=pre_mix)
        for x in (post, comb, pre):
            ttnn.deallocate(x)
        rows = ttnn.experimental.deepseek.sharded_rmsnorm(
            collapsed,
            gain,
            epsilon=eps,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            output_layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        ttnn.deallocate(collapsed)
        return rows

    def _block_verify_stage(
        self, sm: dict, variant: tuple, kv_only: bool = False, image: bool = False, batch: bool = False
    ) -> ttnn.Tensor:
        """The traced verify step of a block for ``variant`` (``(odd, dense, two_level, split)``), on the persistent
        stage: the packet off the H2D socket, every layer's :meth:`~.decode.decoder_layer.DeepSeekV41PersistentMoeDecoderLayer.
        decode_block`, the final norm, ``lm_head`` and the ``T``-row sampler (greedy: each row's argmax), whose page
        goes out the D2H socket. With a drafter, the target layers' stream means and the packet go to it after the
        last tap (:meth:`_spec_write_verified`).

        ``kv_only`` runs only layers ``0 .. max(kv_source_layer_ids)`` (``sm["kv_block_layers"]``): every compressed
        KV entry, index key and ring row of those layers, as the full block writes them, but not the rings of the
        layers after them, no taps and no head; its page is ``sm["kv_block_done"]``. ``image``: the image twin, every
        row an image-span token, whose MoE requests name the server's image twin rows.

        ``batch``: a B=4 batch step instead (:meth:`decode_batch_block`), ``variant`` a :meth:`_batch_variant_key`:
        its context is :meth:`_batch_context`'s and every layer's attention runs its independent rows; no taps."""
        cfg, t = self.config, self.verify_rows
        hc, d = cfg.hc_mult, cfg.hidden_size
        layers = sm["kv_block_layers"] if kv_only else sm["layers"]
        pkt = sm["pkt"]
        ttnn.experimental.recv_async_h2d(pkt, self._pkt_socket)
        if self.tp_size > 1:
            pkt = ttnn.broadcast(pkt, ttnn.MeshCoordinate(0, 0), cluster_axis=1, topology=CCL_TOPOLOGY)
        if self.use_prefetcher:
            self.layers[layers[0]].prefetch_weights(one_row=True, fused_qkv=True)
        ctx = self._batch_context(sm, pkt, variant) if batch else self._block_context(sm, pkt, variant)
        attention_inputs = self._batch_attention_inputs if batch else self._block_attention_inputs
        with _region("EMBED"):
            embedded = ttnn.embedding(ctx["token"], self.embed_tokens.embedding_weight, layout=ttnn.ROW_MAJOR_LAYOUT)
            stacked = ttnn.repeat(ttnn.reshape(embedded, [1, 1, t, d]), ttnn.Shape([1, 1, hc, 1]))
            streams = ttnn.tilize(
                stacked, tile=ttnn.Tile((t, ttnn.TILE_SIZE)), memory_config=sm["block_streams_config"]
            )
            ttnn.deallocate(stacked)
        pre_mix = sm["block_pre_mix_init"]
        taps = {} if kv_only or batch else sm.get("taps", {})
        tapped = {}
        for li in layers:
            layer = self.layers[li]
            if self.use_prefetcher and li != layers[-1]:
                self.layers[li + 1].prefetch_weights(one_row=True, fused_qkv=True)
            if li in taps:
                with _region("TAP"):
                    tapped[li] = self._block_rows(
                        layer.attn_hc, streams, sm["block_tap_pre_mix"], sm["block_tap_gain"], float(2**40)
                    )
                if len(tapped) == len(taps):
                    rows = ttnn.concat([tapped[target] for target in taps], dim=-1)
                    if getattr(self, "_block_debug_tap_rows", None) is not None:
                        # Debug (eager blocks only): the target-layer means the drafter receives, [T, targets * D].
                        self._block_debug_tap_rows.append(
                            ttnn.to_torch(ttnn.get_device_tensors(rows)[0]).float().reshape(t, -1)
                        )
                    if self.dspark.link is None:
                        # The drafter is on this stage (drafter_on_stage): the step writes its rings itself.
                        self._write_drafter_block(rows, pkt)
                    else:
                        ttnn.experimental.send_direct_async(rows, self.dspark.link[0])
                        ttnn.experimental.send_direct_async(pkt, self.dspark.link[0])
                    rows.deallocate(True)
                    for part in tapped.values():
                        part.deallocate(True)
            streams, new_pre = layer.decode_block(
                streams, pre_mix, sm["scaches"][li], image=image, **attention_inputs(layer.self_attn, ctx)
            )
            if getattr(self, "_block_debug_streams", None) is not None:
                self._block_debug_streams.append(
                    ttnn.to_torch(ttnn.get_device_tensors(streams)[0]).float().reshape(-1, streams.shape[-1])
                )
            dfly = getattr(self, "_dfly_dump", None)
            if dfly is not None and li in dfly["layers"]:
                # Debug (eager blocks only): what a DFly2 draft layer paired with layer li reads -- its ring after the
                # block (the block's rows committed) and the block rows' selections, which the next index source of
                # the group overwrites (dense: the group's dense rows).
                sc = sm["scaches"][li]

                def host(x, chip=0):
                    return ttnn.to_torch(ttnn.get_device_tensors(x)[chip]).float()

                rec = {"ring": host(sc.kv).reshape(-1, sc.kv.shape[-1]), "dense": bool(variant[1])}
                if variant[1]:
                    rec["sel"] = host(sc.dense_kv).reshape(-1, sc.kv.shape[-1])
                else:
                    sel = host(sc.sel_tile_rows).reshape(-1, sc.kv.shape[-1])[: t * cfg.index_topk]
                    if dfly.get("check_chips"):
                        other = host(sc.sel_tile_rows, 1).reshape(-1, sc.kv.shape[-1])[: t * cfg.index_topk]
                        rec["chip_diff"] = float((sel - other).abs().max())
                    rec["sel"] = sel
                dfly["block"][li] = rec
            if pre_mix is not sm["block_pre_mix_init"]:
                ttnn.deallocate(pre_mix)
            pre_mix = new_pre
        if ctx["cos_row"] is not None:
            ttnn.deallocate(ctx["cos_row"])
            ttnn.deallocate(ctx["sin_row"])
        if kv_only:
            ttnn.deallocate(streams)
            ttnn.deallocate(pre_mix)
            self._send_output(sm["kv_block_done"])
            return sm["kv_block_done"]
        with _region("HEAD"):
            last = self.layers[layers[-1]]
            hidden = self._block_rows(last.ffn_hc, streams, pre_mix, sm["block_final_gain"], self.norm.eps)
            if not batch and isinstance(self.dspark, DeepSeekV41DFly2):
                # The DFly2 drafter's MTP fusion reads the last accepted row's.
                ttnn.copy(hidden, self.dspark.target_hidden)
            dfly = getattr(self, "_dfly_dump", None)
            if dfly is not None:
                # Debug: every row's final-normed hidden (what DFly2's MTP fusion reads at the last accepted row).
                dfly["block"]["hidden"] = ttnn.to_torch(ttnn.get_device_tensors(hidden)[0]).float().reshape(t, -1)
            ttnn.deallocate(streams)
            ttnn.deallocate(pre_mix)
            logits = self._lm_head_traced.linear(ttnn.to_layout(hidden, ttnn.TILE_LAYOUT))
            ttnn.deallocate(hidden)
            out = self.verify_sampler(logits)
            if getattr(self, "_block_debug_logits", None) is not None:
                self._block_debug_logits.append(ttnn.clone(logits, memory_config=ttnn.DRAM_MEMORY_CONFIG))
            ttnn.deallocate(logits)
        self._send_output(out)
        return out

    def debug_block_logits(self, token_ids, pos: int) -> torch.Tensor:
        """Debug: :meth:`decode_verify_block` run eagerly (not from its trace), returning the block's logits
        ``[T, V]`` (vocab-sharded ranks concatenated). Commits the block like the traced step."""
        t = self.verify_rows
        ids = [int(i) for i in token_ids]
        sm = self.submeshes_io[0]
        self._wait_replays_dispatched()
        self._use_server_rows(t)
        sid = self._resident[0]
        self._last_block = (pos, ids, 1 in self._block_variant_key(pos)[1])
        with self._cq_lock:
            self.ensure_session_capacity(pos + t - 1, sid)
            self._session_pos[sid] = pos + t
            self._spec_dirty.add(self._resident_slot())
            engram_rows = {}
            if self._engram_layers:
                lookup = self._engram_lookup
                hashes = lookup.hash_session(self._slot_of.get(sid, 0), torch.tensor([ids], dtype=torch.long), pos)
                for layer_idx, _ in self._engram_layers:
                    ids_of_layer = hashes[:, :, lookup.layout.layer_ids.index(layer_idx)]
                    engram_rows[layer_idx] = lookup.gather(layer_idx, ids_of_layer).flatten(-2)
            self._block_debug_logits = []
            outs = []

            def dispatch() -> None:
                if self.dspark is not None and self.dspark.link is not None:
                    self._spec_write_verified()
                outs.append(self._block_verify_stage(sm, self._block_variant_key(pos)))

            try:
                self._run_block_verify(dispatch, ids, pos, engram_rows)
            finally:
                kept, self._block_debug_logits = self._block_debug_logits, None
            for out in outs:
                out.deallocate(True)
        taps = getattr(self, "_block_debug_streams", None)
        if taps is not None:
            # [layer, hc * T, D] of rank 0's copy: row s * T + j is stream s of block row j.
            self.block_debug_taps = torch.stack(taps)
            self._block_debug_streams = []
        logits = kept[0]
        parts = [ttnn.to_torch(x.cpu()).float() for x in ttnn.get_device_tensors(logits)]
        host = torch.cat([x.reshape(-1, x.shape[-1]) for x in parts], dim=-1)
        ttnn.deallocate(logits)
        return host.reshape(-1, host.shape[-1])[:t]

    def _run_block_verify(
        self,
        dispatch: Callable[[], None],
        ids: list[int],
        pos: int,
        engram_rows: dict,
        packet: Optional[torch.Tensor] = None,
    ) -> list[int]:
        """``dispatch`` the block's step, feed it its packet (``packet``, else the verify block's of ``ids`` at
        ``pos``) and Engram rows from a second thread (a block's rows outnumber an Engram socket's pages), and return
        its rows' tokens."""
        if packet is None:
            packet = self._block_verify_packet(ids, pos)

        def feed() -> None:
            self._pkt_socket.write_tensor(packet)
            if callable(engram_rows):  # the lookup runs here, while layer 0 already runs on the packet
                for layer_idx, rows in engram_rows():
                    self._engram_by_layer[layer_idx].write_rows(rows)
                return
            for layer_idx, engram in self._engram_layers:
                engram.write_rows(engram_rows[layer_idx])

        # A daemon thread, not an executor: if the step fails to dispatch, the writer blocks on a socket nothing
        # drains, and an executor's worker would be joined at interpreter exit (a hang).
        errors: list[BaseException] = []

        def run() -> None:
            try:
                feed()
            except BaseException as e:  # noqa: BLE001 - re-raised on the dispatching thread
                errors.append(e)

        timing = getattr(self, "_verify_timing", None)
        t0 = time.perf_counter()
        writer = threading.Thread(target=run, name="verify_feed", daemon=True)
        writer.start()
        dispatch()
        t1 = time.perf_counter()
        out = self._read_socket_output().reshape(-1)[: self.verify_rows]
        t2 = time.perf_counter()
        writer.join()
        if timing is not None:
            timing.append({"dispatch": t1 - t0, "read": t2 - t1, "join": time.perf_counter() - t2})
        if errors:
            raise errors[0]
        return [int(x) for x in out]

    def _compile_block_verify(self, token_id) -> None:
        """Pass 1 of the block verify traces: one executed step per reachable variant, before any capture,
        then rewind the resident session."""
        t = self.verify_rows
        self._use_server_rows(t)
        zeros = {li: torch.zeros(t, engram.kin, dtype=torch.bfloat16) for li, engram in self._engram_layers}
        sm = self.submeshes_io[0]
        for kv_only in (False, True) if KV_ONLY_BLOCKS else (False,):
            for variant in self._reachable_block_variants(kv_only):
                odd, dense, two_level, split = variant
                sparse = any(r not in dense for r in sm["index_ratios"])
                start = (1 if odd else 2) if sparse else int(odd)
                self.ensure_session_capacity(start + t - 1)
                logger.info(
                    f"[block-verify] compiling {'KV-only ' if kv_only else ''}{'odd' if odd else 'even'} block "
                    f"(dense={sorted(dense)}, two_level={two_level}, split={sorted(split)}) at {start}"
                )
                outs = []

                def dispatch() -> None:
                    # The drafter's receive goes first: the stage's tap send stalls its queue until the receiver runs,
                    # and an op later in the stage may block the host on a first call (a CCL's setup), which would
                    # deadlock with a receive dispatched after the stage. A KV-only block taps nothing.
                    if self.dspark is not None and self.dspark.link is not None and not kv_only:
                        self._spec_write_verified()
                    outs.append(self._block_verify_stage(sm, variant, kv_only))

                self._run_block_verify(dispatch, [int(token_id)] * t, start, zeros)
                if not kv_only:
                    for out in outs:
                        out.deallocate(True)
        self.reset_session(self._resident[0])

    def _capture_block_verify(self) -> None:
        sm = self.submeshes_io[0]
        self._use_server_rows(self.verify_rows)  # its programs were compiled against the block-mode server
        for kv_only in (False, True) if KV_ONLY_BLOCKS else (False,):
            tids, outs = (sm["kv_block_tids"], sm["kv_block_outs"]) if kv_only else (sm["block_tids"], sm["block_outs"])
            for variant in self._reachable_block_variants(kv_only):
                odd, dense, two_level, split = variant
                logger.info(
                    f"[block-verify] capturing {'KV-only ' if kv_only else ''}{'odd' if odd else 'even'} block "
                    f"(dense={sorted(dense)}, two_level={two_level}, split={sorted(split)})"
                )
                tid = ttnn.begin_trace_capture(sm["device"], cq_id=0)
                with _trace_capture_guard():
                    out = self._block_verify_stage(sm, variant, kv_only)
                ttnn.end_trace_capture(sm["device"], tid, cq_id=0)
                tids[variant], outs[variant] = tid, out
        if self._image_blocks:
            # The text blocks' programs, the MoE requests naming other rows of the server's table (a runtime
            # argument): nothing compiles here.
            for variant in self._reachable_block_variants():
                logger.info(f"[block-verify] capturing the image twin of {variant}")
                tid = ttnn.begin_trace_capture(sm["device"], cq_id=0)
                with _trace_capture_guard():
                    out = self._block_verify_stage(sm, variant, image=True)
                ttnn.end_trace_capture(sm["device"], tid, cq_id=0)
                sm["image_block_tids"][variant], sm["image_block_outs"][variant] = tid, out
        self.kv_only_blocks = bool(sm["kv_block_tids"])

    @property
    def _image_blocks(self) -> bool:
        """Whether verify blocks of image-span tokens have traces of their own (block verify with ``image_rows`` on a
        server with image twins)."""
        return (
            self._block_verify
            and bool(self.image_rows)
            and self.moe_server is not None
            and self.moe_server.routes_images
        )

    def _step_image_mask(self, token, image: bool):
        """A step context's ``image_mask``: ``None`` for a text step; for an image step the per-token mask the
        routers gather their bias rows by, or, on the persistent MoE, ``True`` -- its layers only name the server's
        image twin rows, so the step computes nothing for it."""
        if not image:
            return None
        if self.moe_server is not None:
            return True
        return image_mask(token, self.config.vocab_size)

    def decode_verify_block(self, token_ids, pos: int, kv_only: bool = False) -> list[int]:
        """One block verify step on the persistent stage: tokens ``token_ids`` (``verify_rows`` of them) at positions
        ``pos ..``, every layer at once; returns each row's greedy token (row ``j``'s is the target's pick for
        ``pos + j + 1``). The step commits all its rows into the rings, writes them into the drafter's rings and keys
        its compressed state by position, as ``verify_rows`` single steps would, so :meth:`spec_fixup` undoes the
        rejected ones.

        ``kv_only`` replays the KV-only block instead (layers ``0 .. max(kv_source_layer_ids)``, see
        :meth:`_block_verify_stage`) and returns zeros. It leaves the later layers' rings and the drafter's rings
        without these rows, so it suits only prompt tokens that the last ``sliding_window`` positions (and the drafter
        ring's ``dspark.ring_rows``) fed with full blocks or decode steps will overwrite.

        A block of image-span tokens (ids past the vocabulary) replays the image twin of the full block: every row
        must be one (one request ranks every row with the same bias), and ``kv_only`` is not offered for it."""
        t = self.verify_rows
        ids = [int(i) for i in token_ids]
        if len(ids) != t:
            raise ValueError(f"a verify step takes {t} tokens, got {len(ids)}")
        vocab = self.config.vocab_size
        image = any(i >= vocab for i in ids)
        if image:
            if not all(i >= vocab for i in ids):
                raise ValueError(f"a verify block takes image-span tokens or text tokens, not both: {ids}")
            if kv_only:
                raise ValueError("an image block has no KV-only trace: replay the full block")
        sm = self.submeshes_io[0]
        tids = sm.get("image_block_tids" if image else "kv_block_tids" if kv_only else "block_tids")
        if image and not tids:
            raise RuntimeError("no image block traces: the model takes no images (image_rows) or has no image twins")
        if not tids:
            raise RuntimeError(
                "capture the verify traces first (capture_spec_traces)"
                + (", with DEEPSEEK_V41_KV_ONLY_BLOCKS on" if kv_only else "")
            )
        t_start = time.perf_counter()
        self._wait_replays_dispatched()
        self._use_server_rows(t)
        sid = self._resident[0]
        if not kv_only:
            # What a DFly2 draft from one of these rows reads: the rows' tokens and the block's select variant.
            self._last_block = (pos, ids, 1 in self._block_variant_key(pos)[1])
        straddles_dense = DENSE_SELECT and any(
            pos // r < self.config.index_topk < (pos + t) // r for r in sm["index_ratios"]
        )
        with self._cq_lock:
            t_lock = time.perf_counter()
            self.ensure_session_capacity(pos + t - 1, sid)
            self._session_pos[sid] = pos + t
            self._spec_dirty.add(self._resident_slot())
            slot = self._slot_of.get(sid, 0)
            tid = tids[self._block_variant_key(pos, kv_only)]
            # A KV-only block sends the drafter nothing, so its receive must not be queued.
            feeds_drafter = self.dspark is not None and self.dspark.link is not None and not kv_only
            if self._host is not None:
                # On the host runtime: its threads replay the block, write its packet and hash its tokens (the Engram
                # history is theirs) and write every row's Engram rows.
                self._host.dispatch_traces([int(tid)])
                if feeds_drafter:
                    # A drafter on its own row is no stage: its receive stays this thread's queue.
                    ttnn.execute_trace(self.dspark.device, self._spec_tids["write_verified"], cq_id=0, blocking=False)
                packet = self._block_verify_packet(ids, pos)
                self._host.write_block(packet.reshape(-1).tolist(), ids, pos, slot)
                t_written = time.perf_counter()
                # Before the dispatch: the lock, the capacity check, the trace replay, the packet's H2D write.
                OVERHEAD.add("verify.host_dispatch", t_written - t_start)
                # The step on the device and its output's D2H read (the host cannot tell them apart).
                with OVERHEAD.time("compute.verify_read"):
                    out = self._read_socket_output().reshape(-1)[:t]
                if straddles_dense:
                    self._sync_dense_entries(sid)
                return [int(x) for x in out]

            def engram_rows():
                """Each Engram layer's rows, looked up on the feed thread after the dispatch (layer order)."""
                lookup = self._engram_lookup
                hashes = lookup.hash_session(slot, torch.tensor([ids], dtype=torch.long), pos)
                for layer_idx, _ in self._engram_layers:
                    ids_of_layer = hashes[:, :, lookup.layout.layer_ids.index(layer_idx)]
                    rows = lookup.gather(layer_idx, ids_of_layer).flatten(-2)
                    # An image-span token's n-grams are empty (DEAD): no Engram contribution.
                    yield layer_idx, torch.zeros_like(rows) if image else rows

            if not hasattr(self, "_engram_by_layer"):
                self._engram_by_layer = dict(self._engram_layers)
            if ENGRAM_BEFORE_DISPATCH:
                # The step reaches layer 1's Engram rows ~0.2 ms in; looked up after the dispatch they arrive late.
                engram_rows = dict(engram_rows())
            if getattr(self, "_verify_timing", None) is not None:
                self._verify_timing.append({"pre_lock": t_lock - t_start, "engram": time.perf_counter() - t_lock})

            def replay() -> None:
                ttnn.execute_trace(sm["device"], tid, cq_id=0, blocking=False)
                if feeds_drafter:
                    ttnn.execute_trace(self.dspark.device, self._spec_tids["write_verified"], cq_id=0, blocking=False)

            with OVERHEAD.time("compute.verify_python_path"):
                result = self._run_block_verify(replay, ids, pos, engram_rows)
            if straddles_dense:
                self._sync_dense_entries(sid)
            return result

    # -- B=4 batch steps: the verify block's step with every row an independent session (batch_block) -- #
    def prepare_batch_decode(self) -> None:
        """Allocate what :meth:`decode_batch_block` adds to :meth:`prepare_static_decode` (with several sessions,
        ``device_sampling`` and the ``lm_head``): the block step's buffers (:meth:`_prepare_block_verify`), each
        row's two-level select buffers on the candidate source's group, and the scratch session whose slot pads a
        step with fewer than ``verify_rows`` users. Call it before anything is compiled.

        A batch step decodes ``verify_rows`` sessions at once, one token each at its own position: row ``j`` reads
        and writes only session ``j``'s ring and window slots, page-table row and ``dense_kv`` rows, so the step
        leaves every session's caches as one :meth:`decode_traced` step of it would."""
        if not self.batch_block:
            raise RuntimeError("build the model with batch_block=True")
        if self._traces_compiled or self._traced_captured:
            raise RuntimeError("call prepare_batch_decode() before the decode traces are compiled")
        t = self.verify_rows
        if self._max_sessions < t + 1:
            raise ValueError(
                f"a batch step's {t} rows are {t} sessions, plus a scratch one for padding: prepare_static_decode "
                f"with num_sessions >= {t + 1}, got {self._max_sessions}"
            )
        self._prepare_block_verify()
        cfg = self.config
        sm = self.submeshes_io[0]
        device = sm["device"]
        if self._candidate_group is not None:
            builds_pool = any(w in self._pool_builders for w in sm["layers"])
            per_row = [candidate_buffers(device, cfg, with_pool=builds_pool, rows=1) for _ in range(t)]
            if builds_pool:
                # Every row's pool shares the one identity page table over the pool's blocks.
                for cand in per_row[1:]:
                    ttnn.deallocate(cand["pool_page_table"])
                    cand["pool_page_table"] = per_row[0]["pool_page_table"]
            # Fewer rows than TP ranks (B=2): each row's keys split over a pair of ranks, and merge_select_kv writes
            # every row's candidate blocks and pool count ([t, blocks], [t]) on every rank (_select_rows_split).
            per_row[0].update(candidate_buffers(device, cfg, with_pool=False, rows=t))
            for li in sm["layers"]:
                if cfg.compress_ratios[li] and self._kv_source_of[li] == self._candidate_group:
                    sm["scaches"][li].batch_candidates = per_row
        sm["batch_tids"], sm["batch_outs"] = {}, {}
        # The scratch session: its slot takes the pad rows (always at position 0, writing only its own rows).
        self._batch_scratch = self.open_session()
        self.ensure_session_capacity(0, self._batch_scratch)
        logger.info(
            f"B={t} batch steps: {self._max_sessions - 1} session slots for users, slot "
            f"{self._slot_of[self._batch_scratch]} pads"
        )

    def _batch_window_rows(self) -> int:
        """Rows of a session's ratio-2 window slot that its positions cycle through (``pos % rows``), as the one-row
        slotted decode writes them."""
        return self.spec_window_rows or 2

    def _batch_packet(self, ids: list[int], positions: list[int], slots: list[int]) -> torch.Tensor:
        """One batch step's INT32 socket page: per row ``j`` its token, position ``p_j``, session slot ``s_j``, the
        start of the ratio-2 group it closes (``p_j - 1``; ``p_j`` when it closes none), and per ratio ``r`` the
        logical entry it closes (-1: none), that entry's ``dense_kv`` row (``s_j * index_topk + entry`` below
        ``index_topk``, else -1) and its select position (``4 * max(keys, 1) - 1``)."""
        topk = self.config.index_topk
        values = {
            "token": ids,
            "pos": positions,
            "slot": slots,
            "win_start2": [p - 1 if (p + 1) % 2 == 0 else p for p in positions],
        }
        for name, (_, size) in self._batch_fields.items():
            if name.startswith("entry"):
                r = int(name[len("entry") :])
                closes = [(p + 1) % r == 0 for p in positions]
                values[name] = [p // r if c else -1 for p, c in zip(positions, closes)]
                values[f"dense{r}"] = [
                    s * topk + p // r if c and p // r < topk else -1 for p, s, c in zip(positions, slots, closes)
                ]
                values[f"index_pos{r}"] = [_SELECT_KV_RATE * max((p + 1) // r, 1) - 1 for p in positions]
        packet = torch.zeros(1, 1, 1, self._pkt_w, dtype=torch.int32)
        for name, (offset, size) in self._batch_fields.items():
            row = values[name]
            assert len(row) == size, (name, row)
            packet[0, 0, 0, offset : offset + size] = torch.tensor(row, dtype=torch.int32)
        return packet

    def _batch_context(self, sm: dict, pkt: ttnn.Tensor, variant: tuple) -> dict:
        """A batch step's per-row integers and RoPE rows, from one decode_step_context program (see
        :meth:`_batch_packet` for the fields)."""
        dense, two_level, split = variant
        t, window, topk = self.verify_rows, self.sliding_window, self.config.index_topk
        f = {name: offset for name, (offset, _) in self._batch_fields.items()}
        pos0, slot0 = f["pos"], f["slot"]
        sb = StepContextBuilder(pkt, sm["rope_tables"])
        sb.add_int("token", [1, t], [term(f["token"] + j) for j in range(t)], ttnn.uint32)
        sb.add_int(
            "ring_slots",
            [t],
            [term(pos0 + j, mode="mod", div=window, add_field=slot0 + j, add_mul=window) for j in range(t)],
        )
        for family in sm["rope_tables"]:
            sb.add_rope(("rope", family), family, pos0, rows=t, tile_height=t)
        zero = term(-1, mul=0)
        for ratio in [0] + list(sm["ratios"]):
            counts = [
                term(pos0 + j, pre_add=1, mode="div", div=ratio, clamp_max=topk) if ratio else zero for j in range(t)
            ]
            ring_first = [term(slot0 + j, mul=window) for j in range(t)]
            # A dense row attends its session's dense_kv rows; a scored one its own block of sel_tile_rows.
            sel_first = [term(slot0 + j, mul=topk) if ratio in dense else zero for j in range(t)]
            sb.add_int(
                ("lengths", ratio),
                [1, 1, 1, 4 * t],
                counts + [term(pos0 + j) for j in range(t)] + ring_first + sel_first,
            )
        win_rows = self._batch_window_rows()
        if 2 in sm["kv_ratios"]:
            sb.add_int(
                ("win_slot", 2),
                [t],
                [
                    term(pos0 + j, mode="mod", div=win_rows, add_field=slot0 + j, add_mul=_WIN_SLOT_ROWS)
                    for j in range(t)
                ],
            )
            sb.add_int(
                ("prev_slot", 2),
                [t],
                [
                    term(
                        pos0 + j,
                        pre_add=win_rows - 1,
                        mode="mod",
                        div=win_rows,
                        add_field=slot0 + j,
                        add_mul=_WIN_SLOT_ROWS,
                    )
                    for j in range(t)
                ],
            )
            sb.add_rope(("win_rope", 2), "compress", f["win_start2"], rows=t, tile_height=t)
        for ratio in sm["kv_ratios"]:
            sb.add_int(("entry", ratio), [t], [term(f[f"entry{ratio}"] + j) for j in range(t)])
            sb.add_int(("dense_entry", ratio), [t], [term(f[f"dense{ratio}"] + j) for j in range(t)])
        sb.add_int("page_rows", [t], [term(slot0 + j) for j in range(t)])
        sparse_ratios = [r for r in sm["index_ratios"] if r not in dense]
        for ratio in sparse_ratios:
            for j in range(t):
                sb.add_int(("index_pos", ratio, j), [1], [term(f[f"index_pos{ratio}"] + j)])
            # The same positions as one [t] tensor, for the row-split select (rank r reads entry r).
            sb.add_int(("index_pos_rows", ratio), [t], [term(f[f"index_pos{ratio}"] + j) for j in range(t)])
        if sparse_ratios:
            for j in range(t):
                sb.add_int(("page_row", j), [1], [term(slot0 + j)])
            # untilize requires 32-high tiles; a 32x32 copy of the compress RoPE rows for the select's query.
            sb.add_rope(("rope_row", "compress"), "compress", pos0, rows=t, tile_height=32)
        out = sb.run()
        cos_row = sin_row = None
        if sparse_ratios:
            cos_c, sin_c, neg_sin_c = out[("rope_row", "compress")]
            cos_row = ttnn.to_layout(cos_c, ttnn.ROW_MAJOR_LAYOUT)
            sin_row = ttnn.to_layout(sin_c, ttnn.ROW_MAJOR_LAYOUT)
            for tensor in (cos_c, sin_c, neg_sin_c):
                ttnn.deallocate(tensor)
        return {
            "token": out["token"],
            "ring_slots": out["ring_slots"],
            "rope": {family: out[("rope", family)] for family in sm["rope_tables"]},
            "lengths": {r: out[("lengths", r)] for r in [0] + list(sm["ratios"])},
            "win_slot": out.get(("win_slot", 2)),
            "prev_slot": out.get(("prev_slot", 2)),
            "win_rope": out.get(("win_rope", 2)),
            "entry": {r: out[("entry", r)] for r in sm["kv_ratios"]},
            "dense_entry": {r: out[("dense_entry", r)] for r in sm["kv_ratios"]},
            "page_rows": out["page_rows"],
            "page_row": [out[("page_row", j)] for j in range(t)] if sparse_ratios else None,
            "index_pos": {r: [out[("index_pos", r, j)] for j in range(t)] for r in sparse_ratios},
            "index_pos_rows": {r: out[("index_pos_rows", r)] for r in sparse_ratios},
            "cos_row": cos_row,
            "sin_row": sin_row,
            "dense": dense,
            "two_level": two_level,
            "split": split,
            "staging": sm["block_staging"],
            "commit_rows": sm.get("block_commit_rows"),
        }

    def _batch_attention_inputs(self, attn, ctx: dict) -> dict:
        """:meth:`~.decode.attention.DeepSeekV41Attention.decode_block`'s batch-step arguments for ``attn``."""
        r = attn.compress_ratio
        cos, sin, neg_sin = ctx["rope"]["main" if r == 0 else "compress"]
        is_dense = r == 0 or r in ctx["dense"]
        inputs = dict(
            cos=cos,
            sin=sin,
            neg_sin=neg_sin,
            staging=ctx["staging"],
            commit_rows=ctx["commit_rows"],
            lengths=ctx["lengths"][r],
            ring_slots=ctx["ring_slots"],
            dense=is_dense,
            batch=True,
        )
        if attn.is_kv_source:
            inputs.update(entry=ctx["entry"][r], dense_entry=ctx["dense_entry"][r], page_rows=ctx["page_rows"])
            if r == 2:
                cos_win, sin_win, _ = ctx["win_rope"]
                inputs.update(win_slot=ctx["win_slot"], prev_slot=ctx["prev_slot"], cos_win=cos_win, sin_win=sin_win)
            else:
                inputs.update(cos_win=cos, sin_win=sin)
        if attn.is_index_source and not is_dense:
            inputs.update(
                cos_row=ctx["cos_row"],
                sin_row=ctx["sin_row"],
                select_pos=ctx["index_pos"][r],
                select_page_rows=ctx["page_row"],
                select_pos_rows=ctx["index_pos_rows"][r],
                select_page_rows_tensor=ctx["page_rows"],
                split_keys=attn.layer_idx in ctx["split"],
            )
            if ctx["two_level"] and attn.layer_idx in self._candidate_layers:
                inputs.update(candidates=True, build_pool=attn.layer_idx in self._pool_builders)
        return inputs

    def _batch_variant_key(self, pos: int) -> tuple[frozenset[int], bool, frozenset[int]]:
        """``(dense ratios, two-level, split layers)`` of a batch step whose furthest row is at ``pos``: a ratio
        selects densely only while every row's group does, and the select is two-level / key-split once any row's
        is (a shorter row's select runs the same programs over its fewer keys)."""
        cfg = self.config
        dense = frozenset()
        if DENSE_SELECT:
            ratios = {int(cfg.compress_ratios[li]) for li in cfg.index_source_layer_ids if li < self.num_layers}
            dense = frozenset(r for r in ratios if (pos + 1) // r <= cfg.index_topk)
        two_level = (
            self._two_level(pos)
            and self._candidate_group is not None
            and int(cfg.compress_ratios[self._candidate_group]) not in dense
        )
        split = frozenset(li for li in self._split_layers(pos) if int(cfg.compress_ratios[li]) not in dense)
        return (dense, two_level, split)

    def _reachable_batch_variants(self) -> list[tuple[frozenset[int], bool, frozenset[int]]]:
        """Every batch variant some furthest row below ``max_seq`` asks for: each part of the key changes only at
        one of these positions."""
        cfg = self.config
        starts = {0}
        for li in cfg.index_source_layer_ids:
            if li < self.num_layers:
                starts.add((cfg.index_topk + 1) * int(cfg.compress_ratios[li]) - 1)
        if self._candidate_group is not None:
            r = int(cfg.compress_ratios[self._candidate_group])
            starts.add((cfg.candidate_topk_blocks * cfg.candidate_block_size + 1) * r - 1)
        starts.update(self._split_from.values())
        positions = sorted(p for p in starts if p < self._decode_max_seq)
        return list(dict.fromkeys(self._batch_variant_key(p) for p in positions))

    def _compile_batch_block(self, token_id) -> None:
        """Pass 1 of the batch traces: one executed step per reachable variant, every row on the scratch session
        (its slot rewritten alike by each row), then the scratch session rewound."""
        t = self.verify_rows
        self._use_server_rows(t)
        zeros = {li: torch.zeros(t, engram.kin, dtype=torch.bfloat16) for li, engram in self._engram_layers}
        sm = self.submeshes_io[0]
        scratch = self._batch_scratch
        slot = self._slot_of[scratch]
        for variant in self._reachable_batch_variants():
            dense, two_level, split = variant
            sparse = any(r not in dense for r in sm["index_ratios"])
            pos = 2 if sparse else 0
            self.ensure_session_capacity(pos, scratch)
            logger.info(
                f"[batch] compiling the B={t} step (dense={sorted(dense)}, two_level={two_level}, "
                f"split={sorted(split)}) at {pos}"
            )
            outs = []

            def dispatch() -> None:
                outs.append(self._block_verify_stage(sm, variant, batch=True))

            packet = self._batch_packet([int(token_id)] * t, [pos] * t, [slot] * t)
            self._run_block_verify(dispatch, [], pos, zeros, packet=packet)
            for out in outs:
                out.deallocate(True)
        self.reset_session(scratch)
        self.ensure_session_capacity(0, scratch)

    def _capture_batch_block(self) -> None:
        sm = self.submeshes_io[0]
        self._use_server_rows(self.verify_rows)  # its programs were compiled against the block-mode server
        for variant in self._reachable_batch_variants():
            dense, two_level, split = variant
            logger.info(
                f"[batch] capturing the B={self.verify_rows} step (dense={sorted(dense)}, two_level={two_level}, "
                f"split={sorted(split)})"
            )
            tid = ttnn.begin_trace_capture(sm["device"], cq_id=0)
            with _trace_capture_guard():
                out = self._block_verify_stage(sm, variant, batch=True)
            ttnn.end_trace_capture(sm["device"], tid, cq_id=0)
            sm["batch_tids"][variant], sm["batch_outs"][variant] = tid, out

    def capture_batch_traces(self, token_id) -> None:
        """Compile and then capture the one-row decode variants (which feed prompts) and the batch step's, all
        compile runs before the first capture (see :meth:`_capture_traces`). The compile runs write the scratch
        session, which is rewound after."""
        sm = self.submeshes_io[0]
        if not self.batch_block or "batch_tids" not in sm:
            raise RuntimeError("call prepare_batch_decode() first")
        scratch = self._batch_scratch
        resident = list(self._resident)
        self.activate_session(scratch)
        self._use_server_rows(1)
        self.compile_traces(token_id, 0)
        self._compile_batch_block(token_id)
        ttnn.synchronize_device(sm["device"])
        self._use_server_rows(1)
        self._capture_traces(token_id, 0)
        self._capture_batch_block()
        # As after the DSpark captures: on a mixed server every serving step is a captured trace carrying its rows.
        self._batch_captured = True
        self.reset_session(scratch)
        self.ensure_session_capacity(0, scratch)
        if resident and None not in resident:
            self.activate_sessions(resident)

    def decode_batch_block(self, token_ids, sids, positions=None) -> list[int]:
        """One B=4 batch step on the persistent stage: session ``sids[j]`` is fed ``token_ids[j]`` at
        ``positions[j]`` (default: the session's next position), every layer at once, and the step returns each
        row's sampled token (greedy, or at the decode step's temperature), as one :meth:`decode_traced` step of
        each session would. Up to ``verify_rows`` distinct sessions; the rest of the rows run on the scratch
        session and are dropped. Text tokens only (an image-span block names one bias for every row)."""
        return self._batch_step(token_ids, sids, positions)

    def debug_batch_logits(self, token_ids, sids, positions=None) -> torch.Tensor:
        """Debug: :meth:`decode_batch_block` run eagerly (not from its trace), returning the users' rows' logits
        ``[users, V]`` (vocab-sharded ranks concatenated). Commits the step like the traced one. Eager ops allocate:
        replay no trace after it."""
        return self._batch_step(token_ids, sids, positions, debug=True)

    def _batch_step(self, token_ids, sids, positions=None, debug: bool = False):
        t = self.verify_rows
        ids = [int(i) for i in token_ids]
        sids = list(sids)
        if not 1 <= len(sids) <= t or len(ids) != len(sids):
            raise ValueError(f"a batch step takes 1..{t} sessions and a token each, got {sids} / {ids}")
        if len(set(sids)) != len(sids):
            raise ValueError(f"a session takes one row of a batch step, got {sids}")
        if any(i >= self.config.vocab_size for i in ids):
            raise NotImplementedError("a batch step takes text tokens (an image block ranks every row with one bias)")
        if self._host is not None and debug:
            raise NotImplementedError("debug_batch_logits runs the step eagerly: on the Python host path")
        sm = self.submeshes_io[0]
        if not sm.get("batch_tids"):
            raise RuntimeError("capture the batch traces first (capture_batch_traces)")
        if positions is None:
            positions = [self._session_pos[sid] for sid in sids]
        positions = [int(p) for p in positions]
        users = len(sids)
        scratch = self._batch_scratch
        row_sids = sids + [scratch] * (t - users)
        row_ids = ids + [ids[0]] * (t - users)
        row_pos = positions + [0] * (t - users)
        self._wait_replays_dispatched()
        self._use_server_rows(t)
        with self._cq_lock:
            # Every row's blocks first: a full pool then raises before any session has moved on.
            for sid, pos in zip(sids, positions):
                self.ensure_session_capacity(pos, sid)
            for sid, pos in zip(sids, positions):
                self._session_pos[sid] = pos + 1
            slots = [self._slot_of[sid] for sid in row_sids]
            tid = sm["batch_tids"][self._batch_variant_key(max(positions))]
            if self._host is not None:
                # On the host runtime: its stage thread replays the step, its packet thread writes the packet and
                # hashes each row's token against that row's session (the Engram histories are its), and its Engram
                # threads write the rows. The pad rows look up the scratch session at position 0, which only that
                # session's rows see.
                t0 = time.perf_counter()
                self._host.dispatch_traces([int(tid)])
                packet = self._batch_packet(row_ids, row_pos, slots)
                self._host.write_rows(packet.reshape(-1).tolist(), row_ids, row_pos, slots)
                OVERHEAD.add("batch.host_dispatch", time.perf_counter() - t0)
                with OVERHEAD.time("compute.batch_step"):
                    out = self._read_socket_output().reshape(-1)[:t]
                return [int(x) for x in out[:users]]
            engram_rows = {}
            if self._engram_layers:
                t_engram = time.perf_counter()
                lookup = self._engram_lookup
                # Each user row hashed against its own session's history, then one gather per layer for every row.
                hashes = torch.cat(
                    [
                        lookup.hash_session(slots[j], torch.tensor([[row_ids[j]]], dtype=torch.long), row_pos[j])
                        for j in range(users)
                    ],
                    dim=0,
                )
                for li, _ in self._engram_layers:
                    rows = lookup.gather(li, hashes[:, :, lookup.layout.layer_ids.index(li)]).flatten(-2)
                    rows = rows.reshape(users, -1)
                    pad = torch.zeros(t - users, rows.shape[-1], dtype=rows.dtype)
                    engram_rows[li] = torch.cat([rows, pad], dim=0)
                OVERHEAD.add("host.batch_engram", time.perf_counter() - t_engram)
            packet = self._batch_packet(row_ids, row_pos, slots)

            if debug:
                variant = self._batch_variant_key(max(positions))
                self._block_debug_logits = []
                outs = []

                def dispatch() -> None:
                    outs.append(self._block_verify_stage(sm, variant, batch=True))

                try:
                    self._run_block_verify(dispatch, row_ids, 0, engram_rows, packet=packet)
                finally:
                    kept, self._block_debug_logits = self._block_debug_logits, None
                for out in outs:
                    out.deallocate(True)
                parts = [ttnn.to_torch(x.cpu()).float() for x in ttnn.get_device_tensors(kept[0])]
                ttnn.deallocate(kept[0])
                host = torch.cat([x.reshape(-1, x.shape[-1]) for x in parts], dim=-1)
                return host.reshape(-1, host.shape[-1])[:users]

            def replay() -> None:
                ttnn.execute_trace(sm["device"], tid, cq_id=0, blocking=False)

            with OVERHEAD.time("compute.batch_step"):
                result = self._run_block_verify(replay, row_ids, 0, engram_rows, packet=packet)
        return result[:users]

    def prefill_blocks(self, token_ids, start: int) -> tuple[int, list[int]]:
        """Feed known ``token_ids`` at ``start ..`` as verify blocks (the last one padded by repeating its last token);
        returns the greedy token after them and the padded positions, which the caller's next :meth:`spec_fixup`
        must restore. The rings are snapshot right before the last block, so its padding rows are undone exactly."""
        t = self.verify_rows
        ids = [int(i) for i in token_ids]
        token = None
        for i in range(0, len(ids), t):
            chunk = ids[i : i + t]
            n = len(chunk)
            if i + t >= len(ids):
                self.spec_fixup([])
            token = self.decode_verify_block(chunk + [chunk[-1]] * (t - n), start + i)[n - 1]
        end = start + len(ids)
        padded = list(range(end, start + -(-len(ids) // t) * t))
        return token, padded

    def spec_seed(self, positions) -> None:
        """Write every one of ``positions`` into the drafter rings, ``main_rows`` at a time."""
        positions = list(positions)
        rows = self.dspark.main_rows
        for i in range(0, len(positions), rows):
            self.spec_write_main(positions[i : i + rows])

    def spec_draft_async(self, token: int, frontier: int, seed: Optional[int] = None) -> None:
        """Queue a draft from ``token``, the next input after the last verified position ``frontier``:
        ``block_size`` proposals for positions ``frontier + 2 ..``, which :meth:`spec_read_draft` reads. The
        drafter rings must hold every verified position up to ``frontier``. The host is free while the drafter
        runs, say to dispatch the next round's first row.

        The draft samples at the drafter's temperature (``dspark.set_sampling``), from uniforms drawn on
        device with ``seed`` first (``None`` keeps the last draw, which a greedy draft ignores)."""
        if int(token) >= self.config.vocab_size:
            raise ValueError(f"a draft starts from a text token, got the image-span id {token}")
        self._wait_replays_dispatched()
        d = self.dspark
        if d.server_only and d.temperature != 0:
            raise NotImplementedError("a drafter without routed experts of its own drafts greedily only")
        if d.temperature == 0:
            self._use_server_rows_for_draft()
        if isinstance(d, DeepSeekV41DFly2):
            start, ids, dense = self._last_block
            row = frontier - start
            if not 0 <= row < len(ids):
                raise ValueError(f"a DFly2 draft from frontier {frontier} needs it in the last verify block at {start}")
            d.set_block(token, frontier, ids[row], row, dense)
            tid = self._spec_tids["draft_greedy" if dense else "draft_greedy_scored"]
            ttnn.execute_trace(d.device, tid, cq_id=0, blocking=False)
            return
        d.set_block(token, frontier, self._resident_slot())
        if seed is not None:
            d.refresh_uniforms(seed, accept=False)
        # A greedy draft has its own trace (same ids, no noise, no logits rows): spec_read_draft reads no logits then.
        tid = self._spec_tids["draft_greedy" if d.temperature == 0 else "draft"]
        ttnn.execute_trace(d.device, tid, cq_id=0, blocking=False)

    def spec_accept_draft(
        self, start: int, drafts: int, sampled: bool, seed: Optional[int] = None
    ) -> tuple[int, int, list[int]]:
        """Accept the round just verified at ``start .. start + drafts`` against the last draft and draft on
        from the result, on device (``dspark.accept_draft``): ``(m, token, proposals)``, ``m`` the drafts
        accepted, ``token`` the next input (at ``start + m + 1``) and the ``block_size`` proposals after it.
        ``sampled`` picks the sampled accept over the greedy one; ``seed`` draws fresh uniforms first."""
        if not self.spec_device_accept:
            raise RuntimeError("the device accept needs the steps' logits: prepare_spec_decode(device_accept=True)")
        self._wait_replays_dispatched()
        d = self.dspark
        d.set_round(start, drafts, self._resident_slot())
        if seed is not None:
            d.refresh_uniforms(seed)
        tid = self._spec_tids["accept_sampled" if sampled else "accept_greedy"]
        ttnn.execute_trace(d.device, tid, cq_id=0, blocking=False)
        accept, ids = (ttnn.to_torch(ttnn.get_device_tensors(d.out[name])[0]).flatten() for name in ("accept", "ids"))
        m, token = (int(v) for v in accept)
        return m, token, [int(i) for i in ids]

    def spec_read_draft(
        self, logits: bool = False, conf: bool = True
    ) -> tuple[list[int], Optional[list[float]], Optional[torch.Tensor]]:
        """The last draft's proposals, (with ``conf``) confidence logits and (with ``logits``) rows' logits
        ``[block_size, V]``, off the drafter (waiting for it). Each is one readback; the ids alone are the round's."""
        d = self.dspark
        ids = ttnn.to_torch(ttnn.get_device_tensors(d.out["ids"])[0])
        confidences = None
        if conf:
            confidences = [float(c) for c in ttnn.to_torch(ttnn.get_device_tensors(d.out["conf"])[0]).flatten()]
        rows = self.spec_draft_logits() if logits else None
        return [int(i) for i in ids.flatten()], confidences, rows

    def spec_draft_logits(self) -> torch.Tensor:
        """The last draft's rows' logits ``[block_size, V]``, off the drafter. They stay there until the next
        draft, so a caller may read them later than its proposals (say, once their verify is dispatched)."""
        d = self.dspark
        return ttnn.to_torch(ttnn.get_device_tensors(d.out["rows"])[0]).float().reshape(d.block, -1)

    # -- DSpark parallel verify: one step over verify_rows consecutive positions -- #
    def _verify_groups(self, sm: dict) -> set[int]:
        """The compressed groups (by kv source) ``sm``'s layers read."""
        return {self._kv_source_of[li] for li in sm["layers"] if self.config.compress_ratios[li]}

    def _group_holder(self, sm: dict, src: int):
        """The cache on ``sm`` whose ``sel_tile_rows`` / ``new_kv_rows`` / ``new_key_rows`` hold group ``src``'s
        block: the kv source's own when it is on ``sm``, else that of the group's first layer there."""
        if src in sm["layers"]:
            return sm["scaches"][src]
        return next(
            sm["scaches"][li]
            for li in sm["layers"]
            if self.config.compress_ratios[li] and self._kv_source_of[li] == src
        )

    def _verify_variant(self, pos: int) -> tuple[bool, bool]:
        """``(causal, odd)`` of the verify block at ``pos``: whether the compressed layers bound the KV axis with
        ``cur_pos`` rather than a mask, and whether the block starts at an odd position (which rows close an
        r=2 group)."""
        return pos >= self.sliding_window - 1, pos % 2 == 1

    def _verify_closing(self, ratio: int, odd: bool) -> tuple[int, ...]:
        """The rows of a verify block that close a ``ratio`` group (1 or 2), for a block starting at an odd
        position or not."""
        return tuple(j for j in range(self.verify_rows) if (int(odd) + j + 1) % ratio == 0)

    def _prepare_verify_traces(self) -> None:
        """Allocate what the traced verify step reads beyond the eager step's buffers.

        Every stage gets the RoPE tables of its families, bf16 ROW_MAJOR ``[L, Rd]`` cos / sin / -sin looked up
        by position (so a row equals the eager step's host-built one), and a stage entered from another one the
        receive buffers of the streams ``[1, T, hc, D]`` and ``pre_mix`` ``[1, T, 1, hc]``. A group whose new
        rows cross an edge (``_row_groups``) gets ROW_MAJOR ``[1, 1, n, Dh]`` / ``[1, 1, n, index_head_dim]``
        receive buffers for each count ``n`` of groups a block closes.

        A block of at least ``ratio`` rows closes a group of every ratio and selects, so its programs depend
        only on :meth:`_verify_variant`; ratios above 2 would add phases.
        """
        cfg, t = self.config, self.verify_rows
        ratios = {int(r) for r in cfg.compress_ratios[: self.num_layers] if int(r)}
        if not ratios <= {1, 2} or t < max(ratios, default=1):
            raise NotImplementedError(f"traced verify covers compress ratios 1 and 2 in {t} rows, got {sorted(ratios)}")
        hc, hidden = cfg.hc_mult, cfg.hidden_size
        tables = {}
        for family, (cos_half, sin_half) in self._rope_halves.items():
            cos, sin = make_rope_table(cos_half, sin_half)
            tables[family] = [x.reshape(x.shape[-2], x.shape[-1]) for x in (cos, sin, -sin)]
        by_stage = {sm["index"]: sm for sm in self.submeshes_io}
        self._verify_edges = {
            (a, b): sorted(self._verify_groups(by_stage[a]) & self._verify_groups(by_stage[b]))
            for a, b in self.pipeline_edges
        }
        for sm in self.submeshes_io:
            sm["verify_rope"] = {
                family: [
                    ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=sm["device"])
                    for x in tables[family]
                ]
                for family in sm["rope_invfreq"]
            }
            sm["verify_traces"], sm["verify_tids"], sm["verify_new_rows"] = {}, {}, {}
        for (_, stage), groups in self._verify_edges.items():
            sm = by_stage[stage]
            device = sm["device"]
            sm["verify_streams_in"] = _device_zeros([1, t, hc, hidden], device, layout=ttnn.ROW_MAJOR_LAYOUT)
            sm["verify_pre_mix_in"] = _device_zeros([1, t, 1, hc], device)
            for src in groups:
                if src not in self._row_groups:
                    continue
                for odd in (False, True):
                    n = len(self._verify_closing(int(cfg.compress_ratios[src]), odd))
                    if (src, n) not in sm["verify_new_rows"]:
                        sm["verify_new_rows"][(src, n)] = (
                            _device_zeros([1, 1, n, cfg.head_dim], device, layout=ttnn.ROW_MAJOR_LAYOUT),
                            _device_zeros([1, 1, n, cfg.index_head_dim], device, layout=ttnn.ROW_MAJOR_LAYOUT),
                        )

    def _verify_packet(self, ids: list[int], pos: int) -> torch.Tensor:
        """The verify block's socket page ``[1, 1, 1, _pkt_w]`` (INT32), laid out by ``_verify_fields``: per row the
        token, position, ring slot, causal row copies (:meth:`~.decode.attention.DeepSeekV41Attention._write_causal_rows`),
        sliding ``cur_pos``, stash slots and drafter ring slots, the compressor-window slot of ``pos - 1``, and per
        ratio the window slot (modulo :attr:`spec_window_rows`), select position and compressed ``cur_pos``, then the
        entry and first position of each group the block closes, in row order. These are
        :meth:`~.decode.attention.DeepSeekV41Attention.decode_inputs`' integers for ``rows=T``."""
        t, w, topk = self.verify_rows, self.sliding_window, self.config.index_topk
        win_rows = self.spec_window_rows
        positions = list(range(pos, pos + t))
        values = {
            "token": ids,
            "pos": positions,
            "sliding_pos": [p % w for p in positions],
            "ring_rows": [(pos + i) % w if i <= j else -1 for j in range(t) for i in range(t)],
            "sliding_curpos": [min(p, w - 1) for p in positions],
            "win_prev": [(pos - 1) % win_rows],
            "stash_slot": [p % self.dspark.stash_rows for p in positions] if self.dspark is not None else [],
            "dspark_slot": [p % self.dspark.ring_rows for p in positions] if self.dspark is not None else [],
        }
        for r in sorted({int(r) for r in self.config.compress_ratios[: self.num_layers] if int(r)}):
            counts = [(p + 1) // r for p in positions]
            closing = [p for p in positions if (p + 1) % r == 0]
            values[f"win_slot{r}"] = [p % (win_rows if r > 1 else r) for p in positions]
            values[f"entry{r}"] = [p // r for p in closing]
            values[f"dense_entry{r}"] = [p // r if p // r < topk else -1 for p in closing]
            values[f"start{r}"] = [p + 1 - r for p in closing]
            values[f"index_pos{r}"] = [_SELECT_KV_RATE * max(n, 1) - 1 for n in counts]
            values[f"curpos{r}"] = [w + min(n, topk) - 1 for n in counts]
        packet = torch.zeros(1, 1, 1, self._pkt_w, dtype=torch.int32)
        for name, (offset, _) in self._verify_fields.items():
            row = values[name]
            packet[0, 0, 0, offset : offset + len(row)] = torch.tensor(row, dtype=torch.int32)
        return packet

    def _verify_context(self, sm: dict, pkt: ttnn.Tensor, causal: bool, odd: bool) -> dict:
        """:meth:`_step_context` for a verify block: the per-row layer inputs ``sm`` needs, from the packet.

        Integers are slices of the packet. RoPE rows are looked up in ``sm["verify_rope"]``: ROW_MAJOR
        ``[1, 1, T, Rd]`` at the rows' positions, TILE ``[1, 1, n, Rd]`` at the starts of the ``n`` closing
        groups. A masked variant builds each ratio's ``[T, 1, 1, window + index_topk]`` mask from the positions.
        """
        t = self.verify_rows

        def field(name: str, n: Optional[int] = None) -> ttnn.Tensor:  # INT32 ROW_MAJOR [n]
            offset, size = self._verify_fields[name]
            n = size if n is None else n
            return ttnn.reshape(ttnn.slice(pkt, [0, 0, 0, offset], [1, 1, 1, offset + n]), [n])

        def rope_rows(tables, name: str, n: int) -> list[ttnn.Tensor]:  # ROW_MAJOR [1, 1, n, Rd] each
            idx = ttnn.typecast(ttnn.reshape(field(name, n), [1, n]), ttnn.uint32)
            return [
                ttnn.reshape(ttnn.embedding(idx, table, layout=ttnn.ROW_MAJOR_LAYOUT), [1, 1, n, table.shape[-1]])
                for table in tables
            ]

        ctx = {
            "token": ttnn.typecast(ttnn.reshape(field("token"), [1, t]), ttnn.uint32),
            "sliding_pos": field("sliding_pos"),
            "ring_rows": field("ring_rows"),
            "rope": {family: rope_rows(tables, "pos", t) for family, tables in sm["verify_rope"].items()},
            "sliding_curpos": field("sliding_curpos") if sm["has_sliding"] else None,
            "page_row": sm["verify_page_row"],
            "win_prev": None,  # bf16 one-hot [1, 1, 1, spec_window_rows] of the slot of pos - 1
            "stash_slot": field("stash_slot") if sm.get("taps") else None,
            "mask": {},
            "curpos": {},
            "win_slot": {},
            "win_rope": {},
            "entry": {},
            "index_pos": {},
            "dense_entry": {},
        }
        if sm["deep_windows"]:
            prev = ttnn.typecast(
                ttnn.to_layout(ttnn.reshape(field("win_prev"), [1, 1, 1, 1]), ttnn.TILE_LAYOUT), ttnn.float32
            )
            ctx["win_prev"] = ttnn.typecast(ttnn.eq(sm["win_cols"], prev), ttnn.bfloat16)
        if sm["ratios"] and not causal:
            pos_row = ttnn.typecast(
                ttnn.to_layout(ttnn.reshape(field("pos"), [1, 1, 1, t]), ttnn.TILE_LAYOUT), ttnn.float32
            )
            pos_f = ttnn.transpose(pos_row, -2, -1)  # [1, 1, T, 1]
        for ratio in sm["ratios"]:
            if causal:
                ctx["curpos"][ratio] = field(f"curpos{ratio}")
            else:
                mask = self._compressed_mask(sm["mask_idx"], pos_f, ratio)  # [1, 1, T, window + index_topk]
                ctx["mask"][ratio] = ttnn.reshape(mask, [t, 1, 1, mask.shape[-1]])
        for ratio in sorted(set(sm["kv_ratios"]) | set(sm["row_ratios"])):
            ctx["entry"][ratio] = field(f"entry{ratio}", len(self._verify_closing(ratio, odd)))
        for ratio in sm["kv_ratios"]:
            if ratio > 1:
                ctx["win_slot"][ratio] = field(f"win_slot{ratio}")
            n = len(self._verify_closing(ratio, odd))
            ctx["win_rope"][ratio] = [
                ttnn.to_layout(x, ttnn.TILE_LAYOUT)
                for x in rope_rows(sm["verify_rope"]["compress"][:2], f"start{ratio}", n)
            ]
        for ratio in sm["index_ratios"]:
            ctx["index_pos"][ratio] = field(f"index_pos{ratio}")
            n = len(self._verify_closing(ratio, odd))
            if DENSE_SELECT and n:
                # A verify block selects by scoring, but keeps dense_kv whole for the one-row steps after it.
                ctx["dense_entry"][ratio] = field(f"dense_entry{ratio}", n)
        return ctx

    def _verify_attention_inputs(self, attn, ctx: dict, causal: bool, odd: bool) -> dict:
        """What :meth:`_decode_verify_eager` passes ``attn``'s decode, from the device-built ``ctx``."""
        ratio = attn.compress_ratio
        cos, sin, neg_sin = ctx["rope"]["main" if ratio == 0 else "compress"]
        inputs = {
            "cos": cos,
            "sin": sin,
            "neg_sin": neg_sin,
            "sliding_pos": ctx["sliding_pos"],
            "ring_rows": ctx["ring_rows"],
        }
        if ratio == 0:
            inputs["sdpa_cur_pos"] = ctx["sliding_curpos"]
            return inputs
        inputs["page_row"] = ctx["page_row"]
        closing = self._verify_closing(ratio, odd)
        if attn.is_kv_source:
            inputs["pool_rows"] = closing
            if ratio > 1:
                inputs["win_slot"] = ctx["win_slot"][ratio]
                inputs["win_prev"] = ctx["win_prev"]
            inputs["cos_win"], inputs["sin_win"] = ctx["win_rope"][ratio]
            inputs["entry"] = ctx["entry"][ratio]
        if attn.is_index_source:
            inputs["select"] = True
            inputs["index_pos"] = ctx["index_pos"][ratio]
            inputs["dense_entry"] = ctx["dense_entry"].get(ratio)
            if attn.layer_idx in self._row_writers:
                inputs["received_entry"] = ctx["entry"][ratio]
        if causal:
            inputs["sdpa_cur_pos"] = ctx["curpos"][ratio]
        else:
            inputs["mask"] = ctx["mask"][ratio]
        return inputs

    def _verify_submesh_static(self, sm: dict, causal: bool, odd: bool) -> Optional[ttnn.Tensor]:
        """One stage of the traced verify step (variant ``(causal, odd)``, see :meth:`_verify_variant`).

        :meth:`_decode_submesh_static` for a ``verify_rows``-row block, with :meth:`_decode_verify_eager`'s layer
        loop. The first stage takes the packet off the H2D socket; entering a later stage receives the streams,
        the packet, ``pre_mix`` and each group of ``_verify_edges``: its ``sel_tile_rows`` and, for a group in
        ``_row_groups``, its new rows ROW_MAJOR into ``verify_new_rows``, which every layer of the group then reads.
        Leaving sends the same. The last layer's logits ``[1, 1, T, V]`` go out the D2H socket in the decode
        output's pages, and are returned. On the output stage, the block's target-layer means and the packet go to
        the drafter (:meth:`_spec_write_verified`) right after the last tap.
        """
        cfg, t, stage = self.config, self.verify_rows, sm["index"]
        hc, hidden = cfg.hc_mult, cfg.hidden_size
        ids, layers = self.layer_submesh_ids, sm["layers"]
        first, last = layers[0], layers[-1]
        if self.use_prefetcher:
            self.layers[first].prefetch_weights(
                one_row=t == 1, fused_qkv=not self.layers[first].self_attn.is_index_source
            )
        for li in layers:
            if cfg.compress_ratios[li]:
                sm["scaches"][li].new_kv_rows = sm["scaches"][li].new_key_rows = None
        if first == 0:
            pkt = sm["pkt"]
            ttnn.experimental.recv_async_h2d(pkt, self._pkt_socket)
            if self.tp_size > 1:
                pkt = ttnn.broadcast(pkt, ttnn.MeshCoordinate(0, 0), cluster_axis=1, topology=CCL_TOPOLOGY)
        else:
            edge = (ids[first - 1], stage)
            _, receiver = self.submesh_socket_pairs[edge]
            ttnn.experimental.recv_direct_async(sm["verify_streams_in"], receiver)
            ttnn.experimental.recv_direct_async(sm["pkt_in"], receiver)
            ttnn.experimental.recv_direct_async(sm["verify_pre_mix_in"], receiver)
            for src in self._verify_edges[edge]:
                ttnn.experimental.recv_direct_async(self._group_holder(sm, src).sel_tile_rows, receiver)
                if src in self._row_groups:
                    n = len(self._verify_closing(int(cfg.compress_ratios[src]), odd))
                    kv_rows, key_rows = sm["verify_new_rows"][(src, n)]
                    ttnn.experimental.recv_direct_async(kv_rows, receiver)
                    ttnn.experimental.recv_direct_async(key_rows, receiver)
                    for li in layers:
                        if self._kv_source_of.get(li) == src:
                            sm["scaches"][li].new_kv_rows, sm["scaches"][li].new_key_rows = kv_rows, key_rows
            pkt = sm["pkt_in"]
            streams = ttnn.to_memory_config(sm["verify_streams_in"], sm["verify_streams_memory_config"])
            pre_mix = sm["verify_pre_mix_in"]
        ctx = self._verify_context(sm, pkt, causal, odd)
        if first == 0:
            with _region("EMBED"):
                embedded = ttnn.embedding(
                    ctx["token"], self.embed_tokens.embedding_weight, layout=ttnn.ROW_MAJOR_LAYOUT
                )
            streams = ttnn.repeat(
                ttnn.reshape(embedded, [1, t, 1, hidden]),
                ttnn.Shape([1, 1, hc, 1]),
                memory_config=sm["verify_streams_memory_config"],
            )
            pre_mix = sm["verify_pre_mix_init"]
        persistent = {sm.get("verify_pre_mix_init"), sm.get("verify_pre_mix_in")}
        tapped = {}
        for li in layers:
            layer = self.layers[li]
            if self.use_prefetcher and li != last:
                nxt = self.layers[li + 1]
                nxt.prefetch_weights(one_row=t == 1, fused_qkv=not nxt.self_attn.is_index_source)
            if li in sm.get("taps", {}):
                row = self._collapse_streams(streams, sm["tap_weights"])  # [1, T, 1, D]
                row = ttnn.reshape(ttnn.to_layout(row, ttnn.ROW_MAJOR_LAYOUT), [1, 1, t, hidden])
                for j, piece in enumerate(sm["taps"][li]):
                    w = piece.shape[-1]
                    part = _rows_on_one_core(ttnn.slice(row, [0, 0, 0, j * w], [1, 1, t, (j + 1) * w]))
                    ttnn.experimental.paged_update_cache(piece, part, update_idxs_tensor=ctx["stash_slot"])
                    ttnn.deallocate(part)
                tapped[li] = ttnn.to_memory_config(row, ttnn.DRAM_MEMORY_CONFIG)
                if len(tapped) == len(sm["taps"]):
                    # The whole block goes to the drafter's _spec_write_verified, in the stash's target order.
                    rows = ttnn.concat([tapped[target] for target in sm["taps"]], dim=-1)
                    ttnn.experimental.send_direct_async(rows, self.dspark.link[0])
                    ttnn.experimental.send_direct_async(pkt, self.dspark.link[0])
                    rows.deallocate(True)
                    for part in tapped.values():
                        part.deallocate(True)
            streams, pre_mix = layer.decode(
                streams,
                pre_mix,
                sm["scaches"][li],
                **self._verify_attention_inputs(layer.self_attn, ctx, causal, odd),
            )
        if last == self.num_layers - 1:
            collapsed = self._collapse_streams(streams, pre_mix)  # [1, T, 1, D]
            logits = self._lm_head_traced(self.norm(ttnn.reshape(collapsed, [1, 1, t, hidden])))
            # The decode output's pages: _send_output's staging, then T outputs' rows of the socket's width.
            rows, cols = self._out_plan
            out_rm = ttnn.to_layout(ttnn.reshape(logits, [1, 1, -1, 2020]), ttnn.ROW_MAJOR_LAYOUT)
            ttnn.experimental.send_async_d2h(ttnn.reshape(out_rm, [t * rows, cols]), self._out_socket)
            return logits
        edge = (stage, ids[last + 1])
        sender, _ = self.submesh_socket_pairs[edge]
        streams_rm = ttnn.to_memory_config(streams, ttnn.DRAM_MEMORY_CONFIG)
        pre_send = ttnn.to_memory_config(pre_mix, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.experimental.send_direct_async(streams_rm, sender)
        ttnn.experimental.send_direct_async(pkt, sender)
        ttnn.experimental.send_direct_async(pre_send, sender)
        for src in self._verify_edges[edge]:
            holder = self._group_holder(sm, src)
            ttnn.experimental.send_direct_async(holder.sel_tile_rows, sender)
            if src in self._row_groups:
                for rows in (holder.new_kv_rows, holder.new_key_rows):
                    # The receive buffers are ROW_MAJOR; a source stage's rows come out of its layers tiled.
                    rows = ttnn.to_memory_config(rows, ttnn.DRAM_MEMORY_CONFIG)
                    if rows.layout != ttnn.ROW_MAJOR_LAYOUT:
                        rows = ttnn.to_layout(rows, ttnn.ROW_MAJOR_LAYOUT)
                    ttnn.experimental.send_direct_async(rows, sender)
        streams.deallocate()
        streams_rm.deallocate()
        if pre_mix not in persistent and pre_mix is not pre_send:
            pre_mix.deallocate()
        if pre_send not in persistent:
            pre_send.deallocate()
        return None

    def _read_verify_output(self) -> torch.Tensor:
        """The verify block's logits ``[T, V]`` off the D2H socket (see :meth:`_verify_submesh_static`)."""
        rows, cols = self._out_plan
        out = torch.empty(self.verify_rows * rows, cols, dtype=self._out_torch_dtype)
        self._out_socket.read_tensor(out)
        return out.reshape(self.verify_rows, -1)

    def _run_verify(self, dispatch: Callable[[], None], ids: list[int], pos: int, engram_rows: dict) -> torch.Tensor:
        """``dispatch`` every stage's verify step (its programs or its traces), feed it the block's packet and
        Engram rows ``{layer: [T, kin]}``, and return its logits ``[T, V]``.

        A block's rows outnumber an Engram socket's pages and a write blocks until the device drains a page, so
        the packet and the rows go from a second thread while this one dispatches (``write_tensor`` drops the GIL).
        """
        packet = self._verify_packet(ids, pos)

        def feed() -> None:
            self._pkt_socket.write_tensor(packet)
            for layer_idx, engram in self._engram_layers:
                engram.write_rows(engram_rows[layer_idx])

        writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="verify_feed")
        try:
            fed = writer.submit(feed)
            dispatch()
            logits = self._read_verify_output()
            fed.result()
            return logits
        finally:
            # A stage that failed before its recv_async_h2d leaves the write blocked for good; do not wait on it.
            writer.shutdown(wait=False)

    def _compile_verify_traces(self, token_id) -> list[tuple[bool, bool]]:
        """Pass 1 of the verify traces: one executed run of :meth:`_verify_submesh_static` on every stage per
        reachable variant, at a block start of that variant, then rewind the resident session. Returns the
        variants. Like :meth:`_compile_plan`, every run must come before the first capture on any chip."""
        t, window = self.verify_rows, self.sliding_window
        starts = {(False, False): 0, (False, True): 1, (True, True): window - 1, (True, False): window}
        variants = []
        for variant, start in starts.items():
            if self._verify_variant(start) != variant or start + t > self._decode_max_seq:
                continue
            if self._two_level(start + t - 1):
                continue
            variants.append(variant)
            self.ensure_session_capacity(start + t - 1)
            logger.info(f"[traced-verify] compiling variant causal={variant[0]} odd={variant[1]} at {start}")
            outs = []
            zeros = {li: torch.zeros(t, engram.kin, dtype=torch.bfloat16) for li, engram in self._engram_layers}

            def dispatch() -> None:
                outs.extend(self._verify_submesh_static(sm, *variant) for sm in self.submeshes_io)
                if self.dspark is not None:
                    self._spec_write_verified()

            self._run_verify(dispatch, [int(token_id)] * t, start, zeros)
            for out in outs:
                if out is not None:
                    out.deallocate(True)
        self.reset_session(self._resident[0])
        return variants

    def _capture_verify_traces(self, variants: list[tuple[bool, bool]]) -> None:
        """Pass 2: capture each stage once per variant bit its layers branch on (compressed layers on
        ``causal``, r=2 layers on ``odd``) and bind every variant to its trace."""
        for causal, odd in variants:
            for sm in self.submeshes_io:
                key = (causal and sm["has_compressed"], odd and 2 in sm["ratios"])
                if key not in sm["verify_traces"]:
                    logger.info(f"[traced-verify] capturing submesh {sm['index']} causal={key[0]} odd={key[1]}")
                    tid = ttnn.begin_trace_capture(sm["device"], cq_id=0)
                    with _trace_capture_guard():
                        out = self._verify_submesh_static(sm, causal, odd)
                    ttnn.end_trace_capture(sm["device"], tid, cq_id=0)
                    # The last stage's logits are persistent: every replay rewrites them in place.
                    sm["verify_traces"][key] = (tid, out)
                sm["verify_tids"][(causal, odd)] = sm["verify_traces"][key][0]

    def _compile_verify(self, token_id) -> None:
        """Run :meth:`decode_verify` once at each block start that takes its own set of programs, then rewind
        the resident session to position 0.

        A program keeps some buffers for as long as it is cached (a tiled reshape's page map, a CCL's
        scratch), allocated on its first call. Allocated once a trace exists, one can sit where the trace's
        intermediates go, and the next replay overwrites it: a reshape then reads a garbage page map and hangs.
        Verify runs eagerly between replays, so its programs are cached here, before any capture.

        The programs vary with which rows close a group (``pos`` mod each compress ratio) and whether the
        block starts past the sliding window; the starts below cover each once.
        """
        t, window = self.verify_rows, self.sliding_window
        max_seq = self._rope_halves["main"][0].shape[0]
        starts = {0, window - 1, window}
        for ratio in {int(r) for r in self.config.compress_ratios if r > 1}:
            # Row j of the block at ratio - 1 - j closes the first group.
            starts.update(ratio - 1 - j for j in range(min(t, ratio)))
        for start in sorted(starts):
            if start + t <= max_seq and not self._two_level(start + t - 1):
                self.decode_verify([token_id] * t, start)
        self.reset_session(self._resident[0])

    def decode_verify(self, token_ids, pos: int) -> torch.Tensor:
        """One parallel-verify step: the ``verify_rows`` tokens ``token_ids`` at positions ``pos ..``, all of
        them through every layer at once. Returns their logits ``[verify_rows, V]``; row ``j``'s argmax is the
        target's token for ``pos + j + 1``.

        Row ``j`` sees what the single-row step at ``pos + j`` would after rows ``0 .. j - 1``, and the step
        leaves every cache, the speculative state (rings since the last :meth:`spec_fixup`, stash) and the
        Engram hash as ``verify_rows`` single-row steps do, so a round's :meth:`spec_fixup` is unchanged. With a
        drafter whose traces are captured, the step also writes its rows into the drafter rings, rejected ones
        included: the replay hands them over device to device (:meth:`_spec_write_verified`), queued with the
        verify and before its logits are read; the eager step follows with :meth:`spec_write_main`.

        Once :meth:`capture_spec_traces` has captured the verify traces it replays them, like a traced decode
        step: the packet (:meth:`_verify_packet`) carries the rows' integers, each stage builds its inputs on
        device and the streams, ``pre_mix`` and shared groups cross the stage edges over the D2D sockets.
        Otherwise it runs eagerly (:meth:`_decode_verify_eager`). A block whose last row selects two-level
        raises; verify it with :meth:`decode_prompt_traced` instead.
        """
        t = self.verify_rows
        ids = [int(i) for i in token_ids]
        if t < 2 or "verify_page_row" not in self.submeshes_io[0]:
            raise RuntimeError("build with verify_rows > 1 and call prepare_spec_decode() first")
        if len(ids) != t:
            raise ValueError(f"a verify step takes {t} tokens, got {len(ids)}")
        if self._two_level(pos + t - 1):
            raise NotImplementedError(f"the block at {pos} reaches the two-level select, which decodes one row")
        if self._lm_head_traced is None:
            raise RuntimeError("decode_verify needs the lm_head passed to prepare_static_decode()")
        self._wait_replays_dispatched()
        sid = self._resident[0]
        with self._cq_lock:
            self.ensure_session_capacity(pos + t - 1, sid)
            self._session_pos[sid] = pos + t
            engram_rows = {}
            if self._engram_layers:
                lookup = self._engram_lookup
                # One run of one session: [1, T, n_engram_layers, n_hash_cols].
                hashes = lookup.hash_session(self._slot_of.get(sid, 0), torch.tensor([ids], dtype=torch.long), pos)
                for layer_idx, _ in self._engram_layers:
                    ids_of_layer = hashes[:, :, lookup.layout.layer_ids.index(layer_idx)]
                    engram_rows[layer_idx] = lookup.gather(layer_idx, ids_of_layer).flatten(-2)
            variant = self._verify_variant(pos)
            if variant not in self.submeshes_io[0]["verify_tids"]:
                logits = self._decode_verify_eager(ids, pos, engram_rows)
                if self.dspark is not None and "write_main" in self._spec_tids:
                    self.spec_write_main(range(pos, pos + t))
                return logits

            def replay() -> None:
                for sm in self.submeshes_io:
                    ttnn.execute_trace(sm["device"], sm["verify_tids"][variant], cq_id=0, blocking=False)
                if self.dspark is not None:
                    tid = self._spec_tids["write_verified"]
                    ttnn.execute_trace(self.dspark.device, tid, cq_id=0, blocking=False)

            return self._run_verify(replay, ids, pos, engram_rows)

    def _decode_verify_eager(self, ids: list[int], pos: int, engram_rows: dict) -> torch.Tensor:
        """:meth:`decode_verify` one stage after the other: the layers' per-row inputs are built on the host
        (:meth:`~.decode.attention.DeepSeekV41Attention.decode_inputs`), and the streams, ``pre_mix`` and the
        shared groups' selections and new rows cross the stage edges through the host."""
        carried, groups = None, {}
        last = len(self.submeshes_io) - 1
        # A block's rows outnumber the socket's pages, and a write blocks until the device drains a page, so
        # they go from this thread while the stage that drains them is dispatched (write_tensor drops the GIL).
        writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="engram_rows")
        try:
            for i, sm in enumerate(self.submeshes_io):
                writes = [
                    writer.submit(self.layers[li].engram.write_rows, engram_rows[li])
                    for li in sm["layers"]
                    if self.layers[li].engram is not None
                ]
                carried = self._verify_submesh(sm, ids, pos, carried, groups)
                for write in writes:
                    write.result()
                if i == last:
                    return carried
                # The groups both stages of the edge read, as the traced step's _cache_handoff sends them.
                groups = {}
                for src in self._verify_groups(sm) & self._verify_groups(self.submeshes_io[i + 1]):
                    holder = self._group_holder(sm, src)
                    rows = None
                    if src in self._row_groups and holder.new_kv_rows is not None:
                        rows = tuple(_replica_rows(r) for r in (holder.new_kv_rows, holder.new_key_rows))
                    groups[src] = (ttnn.to_torch(ttnn.get_device_tensors(holder.sel_tile_rows)[0]), rows)
        finally:
            # A stage that failed before its recv_async_h2d leaves the write blocked for good; do not wait on it.
            writer.shutdown(wait=False)

    def _verify_submesh(self, sm: dict, ids: list[int], pos: int, carried, groups: dict):
        """One stage of :meth:`_decode_verify_eager`.

        ``carried`` is the previous stage's host ``(streams [1, T, hc, D], pre_mix [1, T, 1, hc])`` (``None``
        on the first stage, which embeds ``ids``) and ``groups`` its shared groups, kv source ->
        ``(sel_tile_rows, (new kv rows [n, Dh], new index keys [n, index_head_dim]) or None)``. Returns the
        same pair for the next stage, or the logits ``[T, V]`` after the last layer. The stage's Engram rows
        are written by the caller, alongside this dispatch.
        """
        cfg, device, t = self.config, sm["device"], self.verify_rows
        hc, hidden = cfg.hc_mult, cfg.hidden_size
        positions = range(pos, pos + t)

        def int32_rows(values):
            return ttnn.from_torch(
                torch.tensor(values, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
            )

        if carried is None:
            tokens = ttnn.from_torch(
                torch.tensor([ids], dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
            )
            embedded = ttnn.embedding(tokens, self.embed_tokens.embedding_weight, layout=ttnn.ROW_MAJOR_LAYOUT)
            streams = ttnn.repeat(
                ttnn.reshape(embedded, [1, t, 1, hidden]),
                ttnn.Shape([1, 1, hc, 1]),
                memory_config=sm["verify_streams_memory_config"],
            )
            pre_mix = sm["verify_pre_mix_init"]
        else:
            host_streams, host_pre = carried
            streams = ttnn.from_torch(
                host_streams,
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=sm["verify_streams_memory_config"],
            )
            pre_mix = ttnn.from_torch(host_pre, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        copied = set()
        for li in sm["layers"]:
            if not cfg.compress_ratios[li]:
                continue
            scache, src = sm["scaches"][li], self._kv_source_of[li]
            scache.new_kv_rows = scache.new_key_rows = None
            if src not in groups:
                continue
            selections, rows = groups[src]
            if src not in copied:
                host_to_device(selections, scache.sel_tile_rows)
                copied.add(src)
            if rows is not None:
                scache.new_kv_rows, scache.new_key_rows = (
                    ttnn.from_torch(
                        r.reshape(1, 1, *r.shape), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
                    )
                    for r in rows
                )
        stash_slots = int32_rows([p % self.dspark.stash_rows for p in positions]) if sm.get("taps") else None
        win_rows = self.spec_window_rows
        win_slot = win_prev = None
        if sm["deep_windows"]:
            win_slot = int32_rows([p % win_rows for p in positions])
            one_hot = torch.zeros(1, 1, 1, win_rows)
            one_hot[0, 0, 0, (pos - 1) % win_rows] = 1
            win_prev = ttnn.from_torch(one_hot, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

        layers = sm["layers"]
        for li in layers:
            layer = self.layers[li]
            if self.use_prefetcher:
                # As the traced step: the stage's first layer, then each layer queues its successor.
                if li == layers[0]:
                    first_attn = layer.self_attn
                    first_r = first_attn.compress_ratio
                    first_count = (pos + 1) // first_r if first_r else 0
                    first_select = first_attn.is_index_source and first_count > 0
                    layer.prefetch_weights(
                        one_row=t == 1,
                        fused_qkv=fused_qkv_step(
                            first_select, DENSE_SELECT and t == 1 and first_count <= first_attn.index_topk
                        ),
                    )
                if li != layers[-1]:
                    nxt = self.layers[li + 1]
                    next_attn = nxt.self_attn
                    next_r = next_attn.compress_ratio
                    next_count = (pos + 1) // next_r if next_r else 0
                    next_select = next_attn.is_index_source and next_count > 0
                    nxt.prefetch_weights(
                        one_row=t == 1,
                        fused_qkv=fused_qkv_step(
                            next_select, DENSE_SELECT and t == 1 and next_count <= next_attn.index_topk
                        ),
                    )
            if li in sm.get("taps", {}):
                row = self._collapse_streams(streams, sm["tap_weights"])  # [1, T, 1, D]
                row = ttnn.reshape(ttnn.to_layout(row, ttnn.ROW_MAJOR_LAYOUT), [1, 1, t, hidden])
                for j, piece in enumerate(sm["taps"][li]):
                    w = piece.shape[-1]
                    part = _rows_on_one_core(ttnn.slice(row, [0, 0, 0, j * w], [1, 1, t, (j + 1) * w]))
                    ttnn.experimental.paged_update_cache(piece, part, update_idxs_tensor=stash_slots)
                    ttnn.deallocate(part)
            attn = layer.self_attn
            ratio = attn.compress_ratio
            inputs = attn.decode_inputs(pos, *self._rope_halves["main" if ratio == 0 else "compress"], rows=t)
            if ratio:
                inputs["page_row"] = sm["verify_page_row"]
                if attn.is_kv_source and ratio > 1:
                    inputs["win_slot"], inputs["win_prev"] = win_slot, win_prev
                closing = [p // ratio for p in positions if (p + 1) % ratio == 0]
                if li in self._row_writers and inputs.get("select") and closing:
                    inputs["received_entry"] = int32_rows(closing)
            streams, pre_mix = layer.decode(streams, pre_mix, sm["scaches"][li], **inputs)
            if li == self.num_layers - 1:
                collapsed = self._collapse_streams(streams, pre_mix)  # [1, T, 1, D]
                logits = self._lm_head_traced(self.norm(ttnn.reshape(collapsed, [1, 1, t, hidden])))
                return _replica_rows(logits)
        out = _replica_rows(streams).reshape(1, t, hc, hidden), _replica_rows(pre_mix).reshape(1, t, 1, hc)
        ttnn.deallocate(streams)
        return out
