# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The PUP prefill runtime the common prefill runner drives (``ADDING_A_PREFILL_MODEL.md`` section 2).

One (1, 4) column, one rank (first and last), one slot. The model is Qwen3.5-9B with the column prefill profile
(``Qwen36Model.from_pretrained(prefill_profile="column")``) and the request's tail runs as that profile's resumed bucket
row (``test_prefill_column.py``'s ``ColumnPrefill``): GDN layers through ``TPGatedDeltaNet.forward_prefill_group`` from
a prefix state (``gdn_resume``), full attention as a paged prefill chunk at the tail's start. Around it:

1. **System-turn snapshot.** PUP's system turn is the same for every request of a task (553-640 tokens). The first
   request whose system turn has not been seen prefills ``[0, P)`` once (``P`` = the system turn floored to 128) and
   keeps a device snapshot: the 24 GDN states at ``P`` and the 8 attention layers' K / V rows ``[0, P)``. Every later
   request with the same ``[0, P)`` tokens restores it (only when the slot holds another prefix) and prefills just its
   tail ``[P, L)``. The engine still sees a request prefilled from 0 (``actual_start = 0``) and gets the full state
   ``[0, L)``: the K / V of ``[0, P)`` and the GDN carry at ``P`` are what a split prefill at ``P`` computes, and the
   tokens of ``[0, P)`` are compared, not hashed only.
2. **Traced buckets.** The tail runs in the smallest bucket >= its length, each bucket captured once (at the first
   request: the runner allocates its socket / migration buffers after ``compile``); nothing runs eagerly at request time
   but the host staging and the snapshot copies.
3. **Per-layer-group publish.** Each bucket is captured as ``publish_segments`` traces of consecutive layers, each with
   the publish of its own layers inside (K / V -> the engine cache in the decode ring's order, GDN -> the Snapshot
   slabs). The segments are enqueued back to back; the host waits on an event per segment and reports those layers to
   the completion sink, so the KV manager migrates layer group k while group k + 1 computes.

4. **MTP level 1** (``PupPrefillConfig.mtp_levels``). The last segment also runs the MTP layer over the bucket: row
   ``i``'s input is ``fc(enorm(embed(prompt[i + 1])), hnorm(final_norm(h_i)))`` (``Qwen36Model.spec_feed_rows``,
   ``Qwen36MTP.forward_prefill``), so its K / V rows are what decode's teacher-forced MTP layer writes, published as
   model layer 32. The last real row takes the engine's lookahead token ``prompt[cut]`` (the H2D MTP tail,
   ``mtp_tokens``); the system-turn snapshot keeps the MTP rows ``[0, P)`` too, keyed by ``prompt[0, P + 1)`` (row
   ``P - 1`` reads ``prompt[P]``).

Image rows come from the encoder service's embedding store (``media.py``) and are spliced over the token embeddings.
No LM head runs: decode computes the last prompt token (the engine prefills L - 1 tokens of a recurrent model, so the
published GDN state is the one after position L - 2).

Refused with a clear error: a chunk with ``actual_start > 0`` (a multi-chunk prompt or an engine prefix-reuse resume:
the engine must not resume a recurrent model at a boundary it has no snapshot for), a tail with no bucket.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen36.tt.runners import gdn_state, kv_table
from models.demos.blackhole.qwen36.tt.runners import media as pup_media
from models.demos.blackhole.qwen36.tt.runners.config import PupPrefillConfig

#: Conv history rows the resumed row carries (GDN conv kernel 4 - 1).
_N_HIST = 3
#: The runner's PAD in the H2D MTP tail (``runner_utils.MTP_PAD_TOKEN_ID``): no lookahead token there.
MTP_PAD_TOKEN_ID = 0xFFFFFFFF
#: Ids of the H2D MTP tail (``runner_utils.num_mtp_tokens(1)``).
MTP_TAIL_TOKENS = 32


def _next_pow2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


@dataclass
class RuntimeConfig:
    """The fields the runner reads off ``runtime.config``."""

    chunk_size: int
    max_seq_len: int
    num_users: int
    first_layer_idx: int = 0
    num_layers: int = 32
    is_first_rank: bool = True
    is_last_rank: bool = True
    #: The runner's own trace machinery (``capture_trace``) is not used: the runtime captures its buckets itself.
    use_trace: bool = False
    pup: PupPrefillConfig = field(default_factory=PupPrefillConfig)


@dataclass
class _Prefix:
    """One system-turn snapshot (device buffers preallocated before any capture)."""

    index: int
    rec: list  # per GDN layer [1, Nv, Dk, Dv] fp32
    hist: list  # per GDN layer [1, K-1, C] bf16 RM
    k: list  # per K / V row (attention layers, then the MTP layer) [1, 1, prefix_max, hd] (cache dtype)
    v: list
    tokens: torch.Tensor | None = None  # [P + mtp levels] int32 (the key); None = free
    P: int = 0
    last_used: float = 0.0
    hits: int = 0


@dataclass
class _Bucket:
    """Persistent inputs of one traced bucket (``ColumnPrefill.add_bucket``'s, plus the image staging)."""

    Tb: int
    tok: object  # [1, Tb] uint32 RM
    csi: object  # [1] int32 RM: the tail's start P
    full_pt: object  # [1, buf_blocks] int32 RM
    chunk_pt: object  # [1, Tb / block] int32 RM
    cos: object  # [1, 1, Tb, rd] bf16
    sin: object
    bg: object  # [1, Tb, 1] fp32: 1 for the real rows
    qkv: object  # the same in bf16
    conv_sel: object  # [1, K-1, Tb] bf16: one-hot of the last K-1 real rows
    vis_rm: object  # [1, 1, Tb, dim] bf16 RM, hidden dim sharded over the column
    vmask: object  # [1, 1, Tb, 1] bf16: 1 at image rows
    mtp_tok: object = None  # [1, Tb] uint32 RM: row i's MTP token, prompt[P + i + 1] (None: no MTP)
    export_rows: int = 0
    traces: list = field(default_factory=list)  # [(trace id, layer start, layer end)]
    outs: list = field(default_factory=list)  # segment outputs kept alive (the next segment's input)
    host_keys: dict = field(default_factory=dict)  # what each staged buffer holds now


def gdn_masks_torch(Tb: int, n: int, n_hist: int = _N_HIST):
    """(bg [1, Tb, 1] 1 for t < n, conv_sel [1, n_hist, Tb] one-hot of rows n - n_hist .. n - 1)."""
    assert n_hist <= n <= Tb, (n_hist, n, Tb)
    bg = torch.zeros(1, Tb, 1)
    bg[:, :n, :] = 1.0
    conv_sel = torch.zeros(1, n_hist, Tb)
    for j in range(n_hist):
        conv_sel[0, j, n - n_hist + j] = 1.0
    return bg, conv_sel


def mtp_token_row(ids, lookahead, P: int, n: int, Tb: int):
    """[1, Tb] int32: the MTP layer's token for rows [P, P + n) of ``ids`` [1, L], row i -> ``ids[P + i + 1]``, the
    one past the prompt -> ``lookahead``; zeros past n (padded rows, whose K / V land in the trash block)."""
    L = int(ids.shape[1])
    row = torch.zeros(1, Tb, dtype=torch.int32)
    m = min(n, L - P - 1)
    row[0, :m] = ids[0, P + 1 : P + 1 + m].to(torch.int32)
    if m < n:
        assert m == n - 1 and P + n == L, (P, n, L)
        if lookahead is None:
            raise ValueError(f"MTP row {L - 1} needs prompt[{L}]: no lookahead token arrived with the chunk")
        row[0, m] = int(lookahead)
    return row


def lookahead_token(mtp_tokens):
    """The engine's lookahead ``prompt[actual_end]`` from the chunk's H2D MTP tail (one rank: chip 0's tail), or
    None when it is PAD (the prompt ends at the cut). ``mtp_tokens`` is a device tensor or a host tensor of ids."""
    if mtp_tokens is None:
        return None
    host = mtp_tokens if isinstance(mtp_tokens, torch.Tensor) else ttnn.to_torch(ttnn.get_device_tensors(mtp_tokens)[0])
    tok = int(host.flatten()[0]) & 0xFFFFFFFF
    return None if tok == MTP_PAD_TOKEN_ID else tok


def prefix_len(ids, *, end_token, align: int, max_len: int, image_token) -> int:
    """P for this prompt: its system turn (through the first ``end_token``; the whole chunk when the engine's cut falls
    inside the turn) floored to ``align``, at most the chunk minus 3 tokens (the resumed row needs K - 1 real rows); 0
    when that leaves no aligned prefix within ``max_len`` or an image token falls inside it."""
    if end_token is None:
        return 0
    L = int(ids.shape[1])
    hit = (ids[0] == int(end_token)).nonzero()
    end = int(hit[0, 0]) + 1 if hit.numel() else L
    P = min(end, L - _N_HIST) // align * align
    if P < align or P > max_len:
        return 0
    if image_token is not None and bool((ids[0, :P] == image_token).any()):
        return 0
    return P


class TtQwen35PupPrefillRuntime:
    def __init__(self, *, mesh_device, model, config: RuntimeConfig, media_reader=None, prefix_end_token=None):
        pc = config.pup
        assert config.num_users == 1, "the PUP prefill serves one slot (the K / V publish bakes slot 0 into the trace)"
        self.mesh_device = mesh_device
        self.model = model
        self.config = config
        self.media_reader = media_reader
        self.prefix_end_token = prefix_end_token
        self.args = model.args
        self.block = pc.block_size
        self.blocks_per_slot = config.max_seq_len // self.block
        self.buckets_rows = tuple(sorted(pc.buckets))
        self.segments = int(pc.publish_segments)
        self.prefix_max = int(pc.prefix_max)
        self.prefix_align = int(pc.prefix_align)
        self.n_prefix_slots = int(pc.prefix_slots)
        # the slot owns blocks [0, bps); block bps takes the padded rows of a bucket. A row's page table covers the
        # prefix + the largest bucket, in 32-block sticks (paged SDPA), so attention never pads it inside a trace.
        self.trash = self.blocks_per_slot
        self.buf_blocks = -(-(self.blocks_per_slot + self.buckets_rows[-1] // self.block) // 32) * 32
        self.attn_layer_ids = tuple(i for i, layer in enumerate(model.layers) if layer.is_full_attention)
        self.gdn_layer_ids = tuple(i for i, layer in enumerate(model.layers) if not layer.is_full_attention)
        self.dn_list = [model.layers[i].attention for i in self.gdn_layer_ids]
        n = len(model.layers)
        per = -(-n // self.segments)
        self.seg_bounds = [(s, min(n, s + per)) for s in range(0, n, per)]
        self.mtp_levels = int(pc.mtp_levels)
        self.mtp = getattr(model, "mtp", None) if self.mtp_levels else None
        assert (self.mtp is not None) == bool(self.mtp_levels), "mtp_levels=1 needs the model's MTP layer (and only then)"
        #: Layers on the table's layer axis and the acks: the trunk's, then the MTP row (id n)
        self.num_model_layers = n + self.mtp_levels
        #: The K / V rows the publish / snapshot / restore copy: (row id, attention module), the MTP layer's last
        self.kv_rows = [(i, model.layers[i].attention) for i in self.attn_layer_ids]
        if self.mtp is not None:
            self.kv_rows.append((n, self.mtp.attention))
        self.image_token = int(getattr(self.args.hf_config, "image_token_id", 0) or 0) or None
        self._sink = None
        self._kv = None
        self._buckets = {}
        self._prefixes = []
        self._slot_prefix = None  # the _Prefix whose K / V rows the slot's blocks hold (None: unknown)
        self._init_prefix = None  # the _Prefix loaded into the bound GDN init (0 = zeros)
        self._captured = False
        self._slot_scalar = None
        self._host_ids = None  # (device input, host ids) of the last make_chunk_input
        self.stats = dict(snapshots=0, restores=0, hits=0, misses=0)
        self.last_timing = {}

    # ------------------------------------------------------------------------------------------ runner contract --
    @staticmethod
    def paged_cache_blocks(pup: PupPrefillConfig) -> int:
        """Blocks of the model's working paged cache: the slot's, then the trash block, in 32-block sticks."""
        return -(-(pup.blocks_per_slot + 1) // 32) * 32

    def set_layer_completion_sink(self, sink) -> None:
        self._sink = sink

    def make_chunk_input(self, token_ids):
        """The chunk's tokens on device (the runner's H2D socket does this in serving; the harness calls it)."""
        ids = torch.as_tensor(token_ids, dtype=torch.int32).reshape(1, -1)
        dev = ttnn.from_torch(
            ids,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh_device,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )
        self._host_ids = (dev, ids)
        return dev

    def kv_migration_stages(self, kv_cache, first_layer_idx=None, num_my_layers=None):
        return kv_table.migration_stages(kv_cache)

    def build_kv_chunk_table(self, kv_cache, path, *, first_layer_idx=0, num_my_layers=None, stage_layouts=None):
        if stage_layouts is None:
            stage_layouts = kv_table.local_layouts(self.mesh_device, kv_cache, self.mesh_device.dram_grid_size().x)
        table = kv_table.build_table(
            stage_layouts=stage_layouts,
            num_users=kv_cache.num_users,
            max_seq_len=kv_cache.max_seq_len,
            head_dim=kv_cache.head_dim,
            num_kv_heads=int(self.mesh_device.shape[1]),
            attn_layer_ids=kv_cache.attn_layer_ids,
            gdn_layer_ids=kv_cache.gdn_layer_ids,
            num_model_layers=kv_cache.num_model_layers,
            geometry=kv_cache.gdn.geometry,
        )
        ttnn.experimental.disaggregation.export_to_protobuf_file(table, path)
        n_cfg = len(kv_table.config_specs(int(self.mesh_device.shape[1])))
        logger.info(f"[qwen35_9b_pup] KV chunk table -> {path} ({n_cfg} configs, entries {table.total_entries()})")
        return path

    # ------------------------------------------------------------------------------------------------- compile --
    def compile(self, kv_caches) -> None:
        """Every persistent buffer, then every program of the request path warmed eagerly (twice), before any capture:
        a device buffer allocated after a capture can land on a captured trace's freed intermediates and be overwritten
        by every replay."""
        m, dev = self.model, self.mesh_device
        self._kv = kv_caches
        t0 = time.perf_counter()
        self._slot_scalar = self._up(torch.tensor([0], dtype=torch.int64), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        dn0 = self.dn_list[0]
        C, K = dn0.qkv_dim_tp, dn0.K
        assert K - 1 == _N_HIST, K

        def gdn_state():
            return {
                id(dn): {
                    "rec": self._up(torch.zeros(1, dn.Nv, dn.Dk, dn.Dv), ttnn.float32, ttnn.TILE_LAYOUT),
                    "hist": self._up(
                        torch.zeros(1, K - 1, C, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT
                    ),
                }
                for dn in self.dn_list
            }

        self.init = gdn_state()  # the bound GDN init the traces read
        self.zero_init = gdn_state()
        # the row's final GDN state (forward_prefill_group writes it in place): what the publish and snapshot read
        self.scratch = {id(dn): dn.alloc_group_scratch(1) for dn in self.dn_list}
        att0 = m.layers[self.attn_layer_ids[0]].attention
        kdt, hd = att0.paged_k.dtype, int(att0.paged_k.shape[-1])

        assert tuple(r for r, _ in self.kv_rows) == tuple(kv_caches.attn_layer_ids), (
            "the engine caches' K / V rows differ from the model's (PREFILL_MTP_LEVELS on one side only?)",
            [r for r, _ in self.kv_rows],
            kv_caches.attn_layer_ids,
        )

        def kv_rows():
            return self._up(torch.zeros(1, 1, self.prefix_max, hd), kdt, ttnn.TILE_LAYOUT, mc=ttnn.DRAM_MEMORY_CONFIG)

        for i in range(self.n_prefix_slots):
            self._prefixes.append(
                _Prefix(
                    index=i,
                    rec=[ttnn.clone(self.zero_init[id(dn)]["rec"]) for dn in self.dn_list],
                    hist=[ttnn.clone(self.zero_init[id(dn)]["hist"]) for dn in self.dn_list],
                    k=[kv_rows() for _ in self.kv_rows],
                    v=[kv_rows() for _ in self.kv_rows],
                )
            )
        pb = self.prefix_max // self.block
        self.prefix_pt = self._up(torch.arange(pb, dtype=torch.int32).reshape(1, pb), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        for Tb in self.buckets_rows:
            self._buckets[Tb] = self._alloc_bucket(Tb)
        logger.info(
            f"[qwen35_9b_pup] buffers: {len(self._buckets)} buckets {self.buckets_rows}, {self.n_prefix_slots} "
            f"prefix slots x {self.prefix_max} rows, segments {self.seg_bounds}"
        )
        # warm: every program the request path runs, eagerly, twice
        self._build_rope(torch.zeros(1, 8, dtype=torch.int32), None)
        for Tb, b in self._buckets.items():
            self._stage(b, torch.zeros(1, Tb, dtype=torch.int32), P=0, n=Tb, vis=None, mtp_row=torch.zeros(1, Tb))
            for _ in range(2):
                x = None
                for s, (l0, l1) in enumerate(self.seg_bounds):
                    xn = self._segment(b, x, s, l0, l1)
                    if x is not None:
                        ttnn.deallocate(x)
                    x = xn
                ttnn.synchronize_device(dev)
        snap = self._prefixes[0]
        self._take_snapshot(snap)
        self._restore(snap)
        self._load_init(None)
        ttnn.synchronize_device(dev)
        self._warm_s = time.perf_counter() - t0
        logger.info(
            f"[qwen35_9b_pup] compiled in {self._warm_s:.1f} s: {len(self.attn_layer_ids)} attention + "
            f"{len(self.gdn_layer_ids)} GDN layers + {self.mtp_levels} MTP; traces are captured at the first request"
        )

    def _up(self, t, dtype, layout, mapper=None, mc=None):
        kw = {} if mc is None else {"memory_config": mc}
        mapper = mapper if mapper is not None else ttnn.ReplicateTensorToMesh(self.mesh_device)
        return ttnn.from_torch(t, dtype=dtype, layout=layout, device=self.mesh_device, mesh_mapper=mapper, **kw)

    def _alloc_bucket(self, Tb) -> _Bucket:
        rm, tile = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
        cos, sin = self.model._rope_tp_cos_sin_torch(0, Tb)
        bg, conv_sel = gdn_masks_torch(Tb, Tb)
        shard = ttnn.ShardTensor2dMesh(self.mesh_device, dims=(None, -1), mesh_shape=self.args.cluster_shape)
        return _Bucket(
            Tb=Tb,
            tok=self._up(torch.zeros(1, Tb, dtype=torch.int32), ttnn.uint32, rm),
            csi=self._up(torch.zeros(1, dtype=torch.int32), ttnn.int32, rm),
            full_pt=self._up(torch.zeros(1, self.buf_blocks, dtype=torch.int32), ttnn.int32, rm),
            chunk_pt=self._up(torch.zeros(1, Tb // self.block, dtype=torch.int32), ttnn.int32, rm),
            cos=self._up(cos, ttnn.bfloat16, tile),
            sin=self._up(sin, ttnn.bfloat16, tile),
            bg=self._up(bg, ttnn.float32, tile),
            qkv=self._up(bg, ttnn.bfloat16, tile),
            conv_sel=self._up(conv_sel, ttnn.bfloat16, tile),
            vis_rm=self._up(
                torch.zeros(1, 1, Tb, self.args.dim, dtype=torch.bfloat16),
                ttnn.bfloat16,
                rm,
                mapper=shard,
                mc=ttnn.DRAM_MEMORY_CONFIG,
            ),
            vmask=self._up(torch.zeros(1, 1, Tb, 1, dtype=torch.bfloat16), ttnn.bfloat16, tile),
            mtp_tok=self._up(torch.zeros(1, Tb, dtype=torch.int32), ttnn.uint32, rm) if self.mtp is not None else None,
            export_rows=min(self.config.max_seq_len, _next_pow2(self.prefix_max + Tb)),
        )

    def _capture(self):
        """Capture every bucket's segment traces. Deferred to the first request: the runner allocates its socket /
        migration buffers after compile(), and a buffer allocated after a capture can sit in memory the trace's
        intermediates reuse."""
        dev = self.mesh_device
        t1 = time.perf_counter()
        for b in self._buckets.values():
            x = None
            for s, (l0, l1) in enumerate(self.seg_bounds):
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                x = self._segment(b, x, s, l0, l1)
                ttnn.end_trace_capture(dev, tid, cq_id=0)
                b.traces.append((tid, l0, l1))
                b.outs.append(x)
            ttnn.synchronize_device(dev)
        for snap in self._prefixes:
            snap.tokens = None
        self._slot_prefix = None
        self._init_prefix = None
        self._captured = True
        self.model._log_trace_region("pup prefill captured")
        logger.info(
            f"[qwen35_9b_pup] captured {sum(len(b.traces) for b in self._buckets.values())} traces in "
            f"{time.perf_counter() - t1:.1f} s (warm {self._warm_s:.1f} s), export rows per bucket "
            f"{[b.export_rows for b in self._buckets.values()]}"
        )

    # ------------------------------------------------------------------------------------------------- the body --
    def _segment(self, b, x, s, l0, l1):
        """Layers [l0, l1) of the resumed bucket row + the publish of those layers. Segment 0 embeds the tokens and
        splices the image rows."""
        m, Tb = self.model, b.Tb
        if s == 0:
            x = m.embd(b.tok)
            x = ttnn.to_memory_config(ttnn.reshape(x, (1, 1, Tb, x.shape[-1])), ttnn.DRAM_MEMORY_CONFIG)
            vis = ttnn.to_layout(b.vis_rm, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            x2 = ttnn.where(b.vmask, vis, x)
            ttnn.deallocate(vis)
            ttnn.deallocate(x)
            x = x2
        resume = dict(
            Tb=Tb,
            gdn_masks={"bg": b.bg, "qkv": b.qkv, "conv_sel": b.conv_sel},
            gdn_scratch=self.scratch,
            gdn_init=self.init,
        )
        for li in range(l0, l1):
            xn = m.layers[li].forward(
                x,
                cos=b.cos,
                sin=b.sin,
                mode="prefill",
                page_table=b.full_pt,
                chunk_page_table=b.chunk_pt,
                chunk_start_idx=0,
                chunk_start_idx_tensor=b.csi,
                gdn_resume=resume,
            )
            if not (s > 0 and li == l0):  # the previous segment's output is a kept trace output: never freed
                ttnn.deallocate(x)
            x = xn
        self._publish_layers(b, l0, l1)
        if l1 == len(m.layers):
            if self.mtp is not None:
                # MTP level 1 over the bucket: row i = fc(enorm(embed(mtp_tok[i])), hnorm(final_norm(h_i))) through
                # the MTP layer, whose paged KV write (same page tables / rope / tail start as the trunk's attention)
                # is all that is kept
                h = m.spec_feed_rows(x)
                ttnn.deallocate(x)
                out = self.mtp.forward_prefill(
                    h,
                    b.mtp_tok,
                    b.cos,
                    b.sin,
                    b.full_pt,
                    chunk_page_table=b.chunk_pt,
                    chunk_start_idx=0,
                    chunk_start_idx_tensor=b.csi,
                )
                ttnn.deallocate(h)
                if out is not None:
                    ttnn.deallocate(out)
                self._publish_kv(b, len(self.kv_rows) - 1)
            else:
                ttnn.deallocate(x)  # no head: the last hidden state is not needed
            return None
        # the hand-off to the next segment lives in DRAM: a kept L1 buffer would sit under later programs' static CBs
        if x.memory_config().buffer_type == ttnn.BufferType.DRAM:
            return x
        xd = ttnn.to_memory_config(x, ttnn.DRAM_MEMORY_CONFIG)
        ttnn.deallocate(x)
        return xd

    def _publish_layers(self, b, l0, l1):
        """K / V rows [0, export_rows) of the slot's blocks -> the engine cache (K in the decode ring's RoPE order); the
        row's GDN state (the group scratch) -> the Snapshot slabs (slot read on device). Rows past the request's length
        are stale and never migrated."""
        m, kv = self.model, self._kv
        for li in range(l0, l1):
            layer = m.layers[li]
            if layer.is_full_attention:
                self._publish_kv(b, self.attn_layer_ids.index(li))
            else:
                dn = layer.attention
                gs = self.scratch[id(dn)]
                conv = ttnn.concat([gs.conv[k] for k in range(1, dn.K)], dim=1)  # [1, K-1, C]
                gdn_state.export_layer(kv.gdn, gs.rec, conv, self._slot_scalar, li)
                ttnn.deallocate(conv)

    def _publish_kv(self, b, pos):
        """K / V row ``pos`` (``kv_rows`` order: its index on the engine caches' layer axis) <- rows [0, export_rows) of
        that attention's paged cache (the slot's blocks), K in the decode ring's RoPE order."""
        kv, n = self._kv, b.export_rows
        nb = n // self.block
        att = self.kv_rows[pos][1]
        for src, dst in ((att.paged_k, kv.k), (att.paged_v, kv.v)):
            hd = int(src.shape[-1])
            blk = ttnn.slice(src, [0, 0, 0, 0], [nb, 1, self.block, hd])
            x = ttnn.reshape(blk, [1, 1, n, hd])
            if dst is kv.k:
                z = kv_table.rotate_half_to_interleaved(x)
                ttnn.deallocate(x)
                x = z
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                dst,
                x,
                slot_idx=0,
                layer_idx=pos,
                num_layers=kv.num_attn_layers,
                kv_actual_global=0,
                cluster_axis=0,
            )
            ttnn.deallocate(x)

    # ------------------------------------------------------------------------------------- snapshot / restore --
    def _take_snapshot(self, snap):
        """The row's GDN state (group scratch: after its last real row) + K / V rows [0, prefix_max) of the slot's
        blocks -> snap's buffers."""
        m = self.model
        for i, dn in enumerate(self.dn_list):
            gs = self.scratch[id(dn)]
            rec = gs.rec if gs.rec.dtype == ttnn.float32 else ttnn.typecast(gs.rec, ttnn.float32)
            ttnn.copy(rec, snap.rec[i])
            if rec is not gs.rec:
                ttnn.deallocate(rec)
            h = ttnn.concat([gs.conv[k] for k in range(1, dn.K)], dim=1)
            hr = ttnn.to_layout(h, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.copy(hr, snap.hist[i])
            ttnn.deallocate(h)
            ttnn.deallocate(hr)
        pb = self.prefix_max // self.block
        for pos, (_, att) in enumerate(self.kv_rows):
            for src, dst in ((att.paged_k, snap.k[pos]), (att.paged_v, snap.v[pos])):
                hd = int(src.shape[-1])
                blk = ttnn.slice(src, [0, 0, 0, 0], [pb, 1, self.block, hd])
                x = ttnn.reshape(blk, [1, 1, self.prefix_max, hd])
                ttnn.copy(x, dst)
                ttnn.deallocate(x)

    def _restore(self, snap):
        """The snapshot's K / V rows [0, prefix_max) back into the slot's blocks (rows past P are overwritten by the
        tail or never read)."""
        for pos, (_, att) in enumerate(self.kv_rows):
            ttnn.experimental.paged_fill_cache(att.paged_k, snap.k[pos], self.prefix_pt, batch_idx=0)
            ttnn.experimental.paged_fill_cache(att.paged_v, snap.v[pos], self.prefix_pt, batch_idx=0)
        self._slot_prefix = snap

    def _load_init(self, snap):
        """The traces' bound GDN init <- the snapshot's state (or zeros for a request prefilled from 0)."""
        for i, dn in enumerate(self.dn_list):
            dst = self.init[id(dn)]
            if snap is None:
                src_r, src_h = self.zero_init[id(dn)]["rec"], self.zero_init[id(dn)]["hist"]
            else:
                src_r, src_h = snap.rec[i], snap.hist[i]
            ttnn.copy(src_r, dst["rec"])
            ttnn.copy(src_h, dst["hist"])
        self._init_prefix = snap if snap is not None else 0

    # ------------------------------------------------------------------------------------------------- staging --
    def _build_rope(self, ids, grid):
        self.model._req_image_grid_thw = grid
        self.model._req_video_grid_thw = None
        self.model.rope.build_request_rope(ids, image_grid_thw=grid, video_grid_thw=None)

    def _bucket_for(self, n):
        for Tb in self.buckets_rows:
            if Tb >= n:
                return self._buckets[Tb]
        return None

    def _row_table(self, P, n, Tb):
        """The slot's page table for a tail [P, P + n) on bucket Tb: the slot's blocks up to the last real one, then
        the trash block (the bucket's padded rows land there)."""
        row = torch.full((1, self.buf_blocks), self.trash, dtype=torch.int32)
        nreal = -(-(P + n) // self.block)
        row[0, :nreal] = torch.arange(nreal, dtype=torch.int32)
        cb0 = P // self.block
        return row, row[:, cb0 : cb0 + Tb // self.block].contiguous()

    def _stage(self, b, tail_ids, *, P, n, vis, mtp_row=None):
        """Host -> device copies of one request's tail [P, P + n) on bucket b. vis: None or [(position in the tail,
        rows [k, dim] bf16 as uint16)]. mtp_row: the MTP tokens (``mtp_token_row``; with MTP only). Returns the host
        tensors the copies read (kept until the replay is enqueued)."""
        Tb, rep = b.Tb, ttnn.ReplicateTensorToMesh(self.mesh_device)
        keep = []

        def put(t, dtype, layout, dst, mapper=rep):
            h = ttnn.from_torch(t, dtype=dtype, layout=layout, mesh_mapper=mapper)
            keep.append(h)
            ttnn.copy_host_to_device_tensor(h, dst)

        tok = torch.zeros(1, Tb, dtype=torch.int32)
        tok[0, :n] = tail_ids[0, :n].to(torch.int32)
        put(tok, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, b.tok)
        if b.mtp_tok is not None:
            put(mtp_row.to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, b.mtp_tok)
        if b.host_keys.get("pt") != (P, n):
            full, chunk = self._row_table(P, n, Tb)
            put(full, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, b.full_pt)
            put(chunk, ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, b.chunk_pt)
            put(torch.tensor([P], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT, b.csi)
            b.host_keys["pt"] = (P, n)
        cos, sin = self.model._rope_tp_cos_sin_torch(P, Tb)
        put(cos, ttnn.bfloat16, ttnn.TILE_LAYOUT, b.cos)
        put(sin, ttnn.bfloat16, ttnn.TILE_LAYOUT, b.sin)
        if b.host_keys.get("n") != n:
            bg, conv_sel = gdn_masks_torch(Tb, n)
            put(bg, ttnn.float32, ttnn.TILE_LAYOUT, b.bg)
            put(bg, ttnn.bfloat16, ttnn.TILE_LAYOUT, b.qkv)
            put(conv_sel, ttnn.bfloat16, ttnn.TILE_LAYOUT, b.conv_sel)
            b.host_keys["n"] = n
        if vis is not None:
            rows = torch.zeros(1, 1, Tb, self.args.dim, dtype=torch.bfloat16)
            mask = torch.zeros(1, 1, Tb, 1, dtype=torch.bfloat16)
            for s0, r in vis:
                k = int(r.shape[0])
                rows[0, 0, s0 : s0 + k] = torch.from_numpy(np.ascontiguousarray(r).view(np.int16)).view(torch.bfloat16)
                mask[0, 0, s0 : s0 + k, 0] = 1.0
            shard = ttnn.ShardTensor2dMesh(self.mesh_device, dims=(None, -1), mesh_shape=self.args.cluster_shape)
            put(rows, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, b.vis_rm, mapper=shard)
            put(mask, ttnn.bfloat16, ttnn.TILE_LAYOUT, b.vmask)
            b.host_keys["vis"] = True
        elif b.host_keys.get("vis", True):
            put(torch.zeros(1, 1, Tb, 1, dtype=torch.bfloat16), ttnn.bfloat16, ttnn.TILE_LAYOUT, b.vmask)
            b.host_keys["vis"] = False
        return keep

    def _run(self, b, slot_id, actual_start, actual_end, report):
        """Replay the bucket's segments back to back; report each layer group when its event completes."""
        evs = []
        for tid, l0, l1 in b.traces:
            ttnn.execute_trace(self.mesh_device, tid, cq_id=0, blocking=False)
            evs.append((ttnn.record_event(self.mesh_device, 0), l0, l1))
        n = len(self.model.layers)
        for ev, l0, l1 in evs:
            ttnn.event_synchronize(ev)
            if report and self._sink is not None:
                # the last group carries the MTP row (layer n), published inside it
                self._sink.layers_completed(l0, self.num_model_layers if l1 == n else l1, slot_id, actual_start, actual_end)

    # ------------------------------------------------------------------------------------------------ the request --
    def _ids_for(self, input_tensor, n):
        if self._host_ids is not None and self._host_ids[0] is input_tensor:
            return self._host_ids[1][:, :n]
        # request mode: the tokens arrived over the H2D socket; one small read
        host = ttnn.to_torch(ttnn.get_device_tensors(input_tensor)[0]).reshape(1, -1)
        return host[:, :n].to(torch.int32)

    def _prefix_key(self, ids, P):
        """The tokens a snapshot at P depends on: [0, P), and prompt[P] with MTP (row P - 1's token)."""
        return ids[0, : P + self.mtp_levels]

    def _find_prefix(self, ids, P):
        key = self._prefix_key(ids, P)
        for snap in self._prefixes:
            if snap.tokens is not None and snap.P == P and torch.equal(snap.tokens, key):
                return snap
        return None

    def make_mtp_input(self, lookahead_ids):
        """The chunk's H2D MTP tail on device ([1, 1, 32] uint32, PAD past the given ids), as the runner's socket
        delivers it (the harness calls this)."""
        row = torch.full((1, 1, MTP_TAIL_TOKENS), MTP_PAD_TOKEN_ID, dtype=torch.int64)
        ids = list(lookahead_ids)[:MTP_TAIL_TOKENS]
        row[0, 0, : len(ids)] = torch.tensor(ids, dtype=torch.int64)
        return self._up(row.to(torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

    def prefill_chunk(
        self,
        input_tensor,
        kv_cache,
        *,
        slot_id,
        actual_start,
        actual_end,
        request_id=0,
        media_refs=None,
        d2h_service=None,
        metadata_msg=None,
        mtp_tokens=None,
        mtp_id_segments=None,
        provided_levels=None,
    ):
        # layer acks go through the completion sink (one rank); provided_levels is 0 for a chunk that ends inside its
        # window (the runner's rule), which every fold-cut PUP chunk does: the lookahead is read from the tail itself
        del d2h_service, metadata_msg, request_id, mtp_id_segments, provided_levels
        if actual_start != 0:
            raise NotImplementedError(
                f"qwen35_9b_pup: chunk [{actual_start}, {actual_end}) of slot {slot_id} resumes a request; one chunk "
                "per request (no engine resume of a recurrent model without a snapshot)"
            )
        assert slot_id == 0, f"qwen35_9b_pup serves one slot, got slot {slot_id}"
        L = int(actual_end)
        ids = self._ids_for(input_tensor, L).to(torch.int32)  # host copy first: nothing below reads the input tensor
        lookahead = lookahead_token(mtp_tokens) if self.mtp is not None else None
        if self.mtp is not None and lookahead is None:
            raise ValueError(
                f"qwen35_9b_pup: MTP row {L - 1} needs the lookahead prompt[{L}], but the chunk's MTP tail is "
                f"{'missing' if mtp_tokens is None else 'PAD'} (the engine sends it for a fold cut; num_mtp_tokens=1?)"
            )
        if not self._captured:
            self._capture()
        t0 = time.perf_counter()
        refs = pup_media.check_refs(
            pup_media.refs_in_chunk(media_refs, 0), actual_start, actual_end, ids[0].tolist(), self.image_token
        )
        grid, rows = None, None
        if refs:
            if self.media_reader is None:
                raise pup_media.MediaSpanError("media refs but no embedding store reader is configured")
            values = pup_media.fetch_values(self.media_reader, refs)
            grid = torch.tensor([list(h.grid_thw) for h, _ in values], dtype=torch.long)
            # copy now: a store view is valid only until the next fetch
            rows = [(int(r.start_pos), np.array(v)) for r, (_, v) in zip(refs, values)]
        t_media = time.perf_counter()
        P = prefix_len(
            ids,
            end_token=self.prefix_end_token,
            align=self.prefix_align,
            max_len=self.prefix_max,
            image_token=self.image_token,
        )
        snap = self._find_prefix(ids, P) if P else None
        t_snap = 0.0
        if P and snap is None:
            # first request with this system turn: prefill [0, P) from zero on its bucket, keep the snapshot
            ts = time.perf_counter()
            snap = min(self._prefixes, key=lambda s: (s.tokens is not None, s.last_used))
            snap.tokens, snap.P = None, P
            bp = self._bucket_for(P)
            self._build_rope(ids[:, :P], None)
            if self._init_prefix != 0:
                self._load_init(None)
            mrow = mtp_token_row(ids, None, 0, P, bp.Tb) if self.mtp is not None else None
            keep = self._stage(bp, ids[:, :P], P=0, n=P, vis=None, mtp_row=mrow)
            self._run(bp, slot_id, 0, P, report=False)
            keep.clear()
            self._take_snapshot(snap)
            ttnn.synchronize_device(self.mesh_device)
            snap.tokens = self._prefix_key(ids, P).clone()
            self._slot_prefix = snap
            self.stats["snapshots"] += 1
            t_snap = time.perf_counter() - ts
            logger.info(
                f"[qwen35_9b_pup] system-turn snapshot P={P} into prefix slot {snap.index} ({t_snap * 1e3:.1f} ms)"
            )
        if snap is None:
            P = 0
            self.stats["misses"] += 1
        else:
            snap.last_used = time.time()
            snap.hits += 1
            self.stats["hits"] += 1
        n = L - P
        b = self._bucket_for(n)
        if b is None or n < _N_HIST:
            raise NotImplementedError(f"qwen35_9b_pup: tail of {n} tokens (P={P}) has no bucket {self.buckets_rows}")
        # restore: the slot's K / V prefix rows and the traces' GDN init
        tr = time.perf_counter()
        restored = 0
        if snap is not None and self._slot_prefix is not snap:
            self._restore(snap)
            restored += 1
        want = snap if snap is not None else 0
        if self._init_prefix is not want:
            self._load_init(snap)
            restored += 1
        if restored:
            self.stats["restores"] += 1
        t_restore = time.perf_counter() - tr
        # rope over the whole prompt (M-RoPE from the stored grids), tail staging
        self._build_rope(ids, grid)
        vis = None
        if rows is not None:
            n_img = int((ids[0, P:] == self.image_token).sum())
            assert n_img == sum(int(r.shape[0]) for _, r in rows), (n_img, [tuple(r.shape) for _, r in rows])
            vis = [(s0 - P, r) for s0, r in rows]
        mrow = mtp_token_row(ids, lookahead, P, n, b.Tb) if self.mtp is not None else None
        keep = self._stage(b, ids[:, P:], P=P, n=n, vis=vis, mtp_row=mrow)
        t_stage = time.perf_counter()
        self._run(b, slot_id, actual_start, actual_end, report=True)
        keep.clear()
        if snap is None:
            self._slot_prefix = None  # a from-0 request overwrote the slot's prefix rows
        t_end = time.perf_counter()
        self.last_timing = dict(
            media_ms=(t_media - t0) * 1e3,
            snapshot_ms=t_snap * 1e3,
            restore_ms=t_restore * 1e3,
            stage_ms=(t_stage - tr - t_restore) * 1e3,
            prefill_ms=(t_end - t_stage) * 1e3,
            total_ms=(t_end - t0) * 1e3,
            images=len(refs),
            tokens=L,
            prefix=P,
            bucket=b.Tb,
        )
        logger.info(
            "[qwen35_9b_pup] PUPPRE "
            + " ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in self.last_timing.items())
        )
        return None  # one rank: the published caches are the output
