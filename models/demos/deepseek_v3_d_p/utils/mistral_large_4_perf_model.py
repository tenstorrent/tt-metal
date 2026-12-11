# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4 (ML4) prefill performance model: operation models of the ML4 graph on a 4x4 stage, and their
composition into a time per 2560-token chunk on ML4's default layout, two 4x4 stages on one Galaxy cut at layer 35.

Scenario (``Scenario`` fixes every assumption it varies; the rest is fixed below): one user (the manifest's
``PREFILL_NUM_USERS``), 2560-token chunks, traced, a 4x4 [LINE, RING] tray-half stage with SP 4 on axis 0 and TP 4 on
the ring (``manifests/mistral_large_4_4x4.json``), scaled-FP8 KVPE cache, the chunk at context position ``prefix``
(tokens already cached for the user, 0 .. 1,048,576 - 2560). The layout is ``SPLIT``, the manifest's
``PREFILL_PP_LAYER_COUNTS``: stage 0 = layers [0, 35), stage 1 = [35, 72), one per tray half, the production prefill
runner under tt-run (``run_multirank_pcc.sh mistral_large_4 sc1_4x4``). Only the activation crosses the cut at 35
(layer 35, the KV source, sits on stage 1 with all its consumers; ``boundary_payload`` covers other cuts); layer 71 is
KV-only (``kv_only_last_layer``) and prefill builds no LM head; the LM head (vocab 204,800, softcap 30) runs once per
request on the sanity path only and is modelled per request.

How a stage time is built (``stage_time``), per layer, then summed, then the stage's D2D transfers added:

* **Measured anchor, GLM-5.3 on the same stage**: GLM-5.3 ``sc1_4x4`` (two 4x4 stages of 39 layers on one Galaxy, SP
  axis 0, traced, 2560-token chunks, real weights, the CI 1M request) on current code, at 130 W
  (``GLM53_SC1_4X4_130W``), on bh-glx-120-b06u02, not on the host of the ML4 anchor (see Hosts below). GLM-5.3 shares
  ML4's skeleton (absorbed MLA over the 576-wide latent, the DSA indexer of 32 x 128 heads and top-2048, the MoE block,
  the stage runner), so its measured stage carries what this model does not resolve per op (norms, residual adds, KV
  write and ack, launches, host gaps between chunks, real-routing effects, and the measured components' own error) as
  a per-layer ``residual`` calibrated at the first probe, and the growth with context as a per-full-indexer-layer
  ``depth`` term (``fit_glm53``), both calibrated on GLM-5.3's period (the max over its two stages).
* **Measured components** of a layer, isolated on a 4x4 stage: the MoE block per op (``BLOCK_US``: ML4 at SP axis 0;
  GLM-5.3 at SP axis 1, the closest row) and the sparse MLA attention half (``test_sparse_mla_perf`` "Galaxy 4x4"
  targets): ML4's own full-indexer RoPE layer for ML4's full layers (``ML4_MLA_4X4_MS``, SP axis 0, measured), and
  GLM-5.3's full and shared layers (estimates scaled from one Galaxy, SP on axis 1) for GLM-5.3 and for ML4's shared
  layers, which have no ML4 row.
* **Modelled deltas** (the op functions below): an ML4 full layer against ML4's anchor layer (NoPE layers' wider q
  and wkv_b1, KV consumers without a KV branch), an ML4 shared layer against GLM-5.3's (direct Q, qk 64/64 and v 128,
  SSMax), the dense layer (I 24576 against 12288) and ML4's D2D payloads, as theoretical per-chip
  bounds scaled by the scenario's time-per-ideal multipliers.
* **ML4 calibration, measured on ML4's own stage pair at cut 35** (``ML4_SC1_4X4_130W``, ``fit_ml4``): the composition
  above under-predicts ML4 at the same power by ~1.2 ms on every layer at short context (per-layer acks: shared
  layers 3.2-3.8 against GLM-5.3's 2.5 ms), not attributed to an op here. A full layer's growth with context is
  GLM-5.3's (``depth_ratio`` 1.01): ML4's full layers overlap their top-k with the KV gather as GLM-5.3's do
  (``sparse_mla_overlap_profile``). Serial, before that, ML4 grew 1.5x GLM-5.3's (14 ms a full layer to 1M against
  9.3; tt_metal_tracker-5nmd.3.10). Two numbers absorb the differences: ``excess_ms`` per layer, fitted at the first
  probe, and ``depth_ratio`` on the GLM-5.3 depth, fitted at the deepest; the other probes (positions, stages, layer
  kinds) validate the model's shape (``tests/test_mistral_large_4_perf_model.py``).

The depth shape is borrowed from GLM-5.3: a full-indexer layer's context-dependent work (indexer score over the visible
prefix, top-k over it, index-K and KVPE prefix gathers into every chip) has the same dimensions in both models (32 x 128
index heads, top-2048, 576-wide KVPE rows, the same 160 queries per chip); ML4 pays ``depth_ratio`` times GLM-5.3's at
every position, against an overlapped floor of ~8.3 ms per full layer at 1M (``depth_floor_ms``).

Prediction = the central scenario; the band = the optimistic and conservative scenarios. Acceptance tolerance on the
central value: ``ACCEPTANCE_TOLERANCE``. Below ~252K the GLM-5.3 depth over-attributes stage-1 shared-layer growth
to full layers, so the measured ML4 periods at @100k and @252k fall below the band (157.7 and 189.0 ms against
optimistic edges of 168.4 and 194.3), still within the tolerance.

Hosts: every measured number here is at TDP limit 130 W (the "14 kW" power class), on Blackhole Galaxies. The
GLM-5.3 anchor is from bh-glx-120-b06u02 (2026-12-09). ML4's anchor and its probe tables (2026-12-11, full layers
overlapped) and its MoE block (``MOE_BLOCK_US``, test_moe_block_models.BLOCK_US, 2026-12-11) are both from
bh-glx-120-b09u08; there the block's routed_experts_combine reads ~8% above an earlier host's (bh-glx-110-c10u14; a
host offset, GLM-5.3's combine moved alike), which ``excess_ms`` absorbs. The ML4 anchor moved host twice: a
same-request serial ML4 run on b09u08 read every probe within 1.4% of the serial b08u08 anchor before it (2026-12-10),
and a cut-36 run on b08u08 within 0.6% per stage of the b06u02 cut-36 run the model was first calibrated on, so the host
changes are not expected to move the calibration beyond that; GLM-5.3 was not rerun on b08u08 or b09u08. The model
does not transfer to the 75 W ("8 kW") class without a curve measured there.

Operation models (``OpBound``: one op on one chip for one 2560-token chunk, one layer) are theoretical lower bounds
against aggregate per-chip capability: FPU matmul time, DRAM time and fabric time, assumed to overlap. Work is the
op's total over the stage divided equally over its 16 chips; weights count one read of the chip's TP shard (weights
are replicated over SP). Activations count one read of the input rows and one write of the output shard.

Hardware (``BLACKHOLE``), per chip: 120 Tensix cores (Galaxy compute grid 12x10, knowledge note "Per-chip proxies
validate only the invariants they preserve"); AICLK 1.35 GHz (requested clock: knowledge note "Profiler timestamps
under a power cap skew collectives", evidence tt-metal_tracker-8hf.12); matrix engine 4096 FLOP per cycle per core at
LoFi, halved per extra fidelity phase, and 128 elementwise results per cycle (``tech_reports/matrix_engine/
matrix_engine.md``, which states its numbers apply to Wormhole and Blackhole); DRAM 512 GB/s decimal
(``ttnn/core/operation.cpp`` ``peak_dram_bandwidth_gb_per_s``); Ethernet 25 GB/s per link per direction
(``tech_reports/CCLs/CCL_bandwidth.md``: Blackhole Galaxy links run at half rate), 2 links per neighbour and 3
neighbours on a line-edge chip of [LINE, RING] (assumption) for gathers. SFPU primitives (exp, rsqrt, ln, tanh, top-k)
are counted in ``OpBound.sfpu``, not timed. D2D relay rates are the measured intra-Galaxy proxy rates per page kind
(knowledge note "D2D relay time follows relay cables and page size not link count", 4 cables): bf16 tiles 52 GB/s, 8 KB
top-k pages 84 GB/s, 704 B KV rows 21 GB/s; a boundary transfer is serial with compute on both stages (note "A
stage-boundary D2D transfer is serial with compute on both stages"). Measured at cut 35 (``ML4_SC1_4X4_130W``), the
inbound activation plus hand-off adds ~1.9 ms (1.8-1.9) to layer 35 against the 0.60 ms modelled (at cut 36, with
layer 35's KV record, ~2.2 ms against 0.95 modelled, serial, b08u08); the residual and excess carry the difference.

Not modelled: MTP (none for ML4 prefill); routing imbalance beyond the conservative scenario's routed-expert factor;
the slower stage-1 tray half at short context (+0.2-0.6 ms a layer at @2k: the stage-1 layer kinds against stage 0's in
the probe tables of ``tests/test_mistral_large_4_perf_model.py``; GLM-5.3 shows it too; within the tolerance); the
KV-only layer's fixed cost (layer 71 measures 2.5-3.0 ms per chunk against 0.07 ms modelled, its KV branch and index
key only, with no per-layer launch, ack and sync cost; GLM-5.3's KV-only layer 77 measures 1.3-1.9 ms), under 2% of
stage 1.
"""

from __future__ import annotations

import types
from dataclasses import dataclass, field

from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config, glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tt.mla import kv_sharing
from models.demos.deepseek_v3_d_p.tt.runners import mistral_large_4_capacity as capacity
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

CHUNK = 2560
SP = 4
TP = 4
CHIPS = SP * TP
ROWS = CHUNK // SP  # token rows per chip for the projections (TP splits their output)
QUERIES = CHUNK // CHIPS  # queries per chip for the indexer and sparse attention (heads -> sequence reshard)
MAX_PREFIX = MistralLarge4Config.MAX_POSITION_EMBEDDINGS - CHUNK

FIDELITY_PHASES = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
# Bytes per element as stored: bf16, block-float tiles (16 mantissas share an exponent byte), fp8, uint32.
BYTES = {"bf16": 2.0, "bfp8": 1088 / 1024, "bfp4": 576 / 1024, "fp8": 1.0, "u32": 4.0}
# Cache rows as the capacity model sizes them: the scaled-FP8 KVPE row (656 B padded to the 64 B DRAM alignment, 704 B;
# the same for GLM-5.3) and the bf8 tile row of the 128-wide index key (136 B).
KVPE_ROW_BYTES = capacity.kvpe_row_bytes(mistral_large_4_hf_config(), MlaKvCacheFormat.SCALED_FP8)
INDEX_K_ROW_BYTES = capacity._row_bytes(MistralLarge4Config.INDEX_HEAD_DIM, "bfloat8_b", tile=True)

# The model's 72 layers (and GLM-5.3's 78) on the runner's two stages: compute_layer_split with the adapters'
# boundaries and the manifests' layer counts.
SPLIT = ((0, 35), (35, 37))  # the manifest's PREFILL_PP_LAYER_COUNTS
GLM53_SPLIT = ((0, 39), (39, 39))  # GLM-5.3 sc1_4x4


@dataclass(frozen=True)
class BlackholeChip:
    cores: int = 120
    clock_ghz: float = 1.35
    matmul_flop_per_cycle_core: int = 4096  # LoFi
    eltwise_per_cycle_core: int = 128
    dram_bytes_per_ns: float = 512.0
    link_bytes_per_ns: float = 25.0  # per link per direction
    links_per_neighbour: int = 2
    gather_neighbours: int = 3  # a line-edge chip of the [LINE, RING] stage

    @property
    def gather_ingress_bytes_per_ns(self) -> float:
        return self.link_bytes_per_ns * self.links_per_neighbour * self.gather_neighbours


BLACKHOLE = BlackholeChip()
# Measured D2D relay rates, bytes/ns, by page kind (q171.3.2 intra-Galaxy proxy, 4 cables).
D2D_BYTES_PER_NS = {"activation": 52.0, "topk": 84.0, "kv_record": 21.0}


@dataclass(frozen=True)
class OpBound:
    """One op on one chip for one chunk. ``compute_ns`` (FPU), ``dram_ns`` and ``fabric_ns`` are theoretical and
    assumed to overlap; ``ideal_ns`` is their max."""

    name: str
    compute_ns: float = 0.0
    dram_ns: float = 0.0
    fabric_ns: float = 0.0
    matmul_flop: float = 0.0
    eltwise: float = 0.0
    dram_bytes: float = 0.0
    sfpu: dict = field(default_factory=dict)

    @property
    def ideal_ns(self) -> float:
        return max(self.compute_ns, self.dram_ns, self.fabric_ns)


def _op(
    name: str,
    *,
    matmul_flop: float = 0.0,
    fidelity: str = "HiFi2",
    eltwise: float = 0.0,
    dram_bytes: float = 0.0,
    fabric_ns: float = 0.0,
    sfpu: dict | None = None,
    hw: BlackholeChip = BLACKHOLE,
) -> OpBound:
    cycles = matmul_flop * FIDELITY_PHASES[fidelity] / hw.matmul_flop_per_cycle_core
    cycles += eltwise / hw.eltwise_per_cycle_core
    return OpBound(
        name,
        compute_ns=cycles / (hw.cores * hw.clock_ghz),
        dram_ns=dram_bytes / hw.dram_bytes_per_ns,
        fabric_ns=fabric_ns,
        matmul_flop=matmul_flop,
        eltwise=eltwise,
        dram_bytes=dram_bytes,
        sfpu=sfpu or {},
    )


def _linear(name: str, k: int, n: int, *, weight: str = "bfp8", tp_split: bool = True, fidelity: str = "HiFi2"):
    """``[CHUNK, k] @ [k, n]`` over the stage, its weight TP-sharded on ``n`` (or replicated, ``tp_split=False``)."""
    shard = TP if tp_split else 1
    return _op(
        name,
        matmul_flop=2 * CHUNK * k * n / CHIPS,
        fidelity=fidelity,
        dram_bytes=k * n / shard * BYTES[weight] + ROWS * (k + n / shard) * BYTES["bf16"],
    )


# --- layer shapes --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Layer:
    """What a layer's cost depends on. ``kind``: ``dense`` / ``moe`` / ``kv_only`` (the last layer of the last stage:
    its KV branch only, no attention output and no FFN)."""

    index: int
    kind: str
    full_indexer: bool
    nope: bool = False
    owns_kv: bool = True


def layers_of(hf_config, first: int, count: int, last_stage: bool) -> list[Layer]:
    """The layers ``[first, first + count)`` of ``hf_config`` (a ``*_hf_config()`` namespace) as ``Layer`` shapes."""
    n = hf_config.num_hidden_layers
    if not (0 <= first and count >= 1 and first + count <= n):
        raise ValueError(f"layers [{first}, {first + count}) outside the model's {n}")
    uses_rope = getattr(hf_config, "no_rope_layers", None)
    out = []
    for i in range(first, first + count):
        kind = "dense" if i < hf_config.first_k_dense_replace else "moe"
        if last_stage and i == n - 1:
            kind = "kv_only"
        out.append(
            Layer(
                i,
                kind,
                hf_config.indexer_types[i] == "full",
                nope=uses_rope is not None and not uses_rope[i],
                owns_kv=kv_sharing.owns_kv(hf_config, i),
            )
        )
    return out


# --- operation models (per chip, one chunk, one layer) -------------------------------------------------------------


def attention_ops(cfg, layer: Layer) -> list[OpBound]:
    """The attention half's projections and query-side elementwise ops, except the sparse attention core and the
    context-dependent indexer work (``sparse_attention_core``, ``indexer_depth_ops``), which ML4 and GLM-5.3 share.

    Q: GLM-5.3 ``q_a`` (6144 -> 2048, replicated) and ``q_b`` (2048 -> 64 x 256); ML4 direct ``q_proj`` (6144 -> 64 x
    128; a NoPE layer's is padded to 64 x 192 with zero rope rows, ``ttMLA.pad_nope_layer_weights``). KV branch
    ``kv_a`` (6144 -> 576, replicated) on a layer that owns its KV. Absorbed attention: ``wkv_b1`` (per head qk_nope ->
    512, bf16; 128 wide on a NoPE layer, ``ttMLA.layer_config``) and ``wkv_b2`` (per head 512 -> v), ``o_proj`` (64 x v
    -> 6144). Indexer on a full layer: query ``wq_b`` (GLM-5.3 from the 2048 q latent; ML4 from LayerNorm(hidden), 6144
    -> 32 x 128, plus that LayerNorm), key ``wk`` (6144 -> 128, LayerNorm) and ``weights_proj`` (6144 -> 32). SSMax
    (ML4): one ``[CHUNK, 2] @ [2, heads x qk]`` matmul and one multiply on the attention query, the same on the
    indexer query of a full layer (``ssmax`` work items .2.8 / .2.9). LeRoPE and YaRN shape the rope tables, built on
    the host: no device work. A ``kv_only`` layer runs only its KV branch and, on a full layer, the index key.
    """
    h, heads = cfg.hidden_size, cfg.num_attention_heads
    nope = cfg.qk_nope_head_dim + (cfg.qk_rope_head_dim if layer.nope else 0)
    qk = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
    q_width = heads * (qk + (cfg.qk_rope_head_dim if layer.nope else 0))
    latent, v = cfg.kv_lora_rank, cfg.v_head_dim
    ih, idim = cfg.index_n_heads, cfg.index_head_dim
    direct_q = cfg.q_lora_rank is None
    ssmax = bool(getattr(cfg, "ssmax_scaling", False))
    ops = []
    if layer.owns_kv:
        ops.append(_linear("kv_a", h, latent + cfg.qk_rope_head_dim, tp_split=False))
    if layer.full_indexer:
        ops.append(_linear("index_wk", h, idim, weight="bf16", tp_split=False))
        ops.append(_linear("index_weights_proj", h, ih, weight="bf16", tp_split=False))
    if layer.kind == "kv_only":
        return ops
    if direct_q:
        ops.append(_linear("q_proj", h, q_width))
    else:
        ops.append(_linear("q_a", h, cfg.q_lora_rank, tp_split=False))
        ops.append(_linear("q_b", cfg.q_lora_rank, q_width))
    ops.append(
        _op(
            "wkv_b1",
            matmul_flop=2 * CHUNK * heads * nope * latent / CHIPS,
            dram_bytes=heads * nope * latent / TP * BYTES["bf16"],
        )
    )
    ops.append(
        _op(
            "wkv_b2",
            matmul_flop=2 * CHUNK * heads * latent * v / CHIPS,
            dram_bytes=heads * latent * v / TP * BYTES["bfp8"],
        )
    )
    ops.append(_linear("o_proj", heads * v, h))
    if ssmax:
        ops.append(_op("ssmax_q", matmul_flop=2 * CHUNK * 2 * heads * qk / CHIPS, eltwise=CHUNK * heads * qk / CHIPS))
    if layer.full_indexer:
        q_in = h if direct_q else cfg.q_lora_rank
        ops.append(_linear("index_wq_b", q_in, ih * idim))
        if direct_q:
            ops.append(_op("index_q_norm", eltwise=6 * ROWS * h, sfpu={"rsqrt": ROWS}))
        if ssmax:
            ops.append(
                _op("ssmax_index_q", matmul_flop=2 * CHUNK * 2 * ih * idim / CHIPS, eltwise=CHUNK * ih * idim / CHIPS)
            )
    return ops


def sparse_attention_core(cfg, prefix: int) -> OpBound:
    """``sparse_sdpa`` over the top-2048 selected latent rows (the whole visible prefix when shorter): q.k over the
    576-wide row, p.v over the 512 latent, for this chip's 160 queries and all heads (absorbed MLA, identical work for
    ML4 and GLM-5.3). DRAM, a lower bound: the selected rows read once per chip with full cross-query reuse (every
    query selects the same top-k, at most the visible prefix). Without reuse each query reads its own 2048 rows:
    160 x 2048 x 704 B = 230.7 MB, 450 us a layer; on real text 32 consecutive queries selected 3.21x one query's
    rows (note "Roofline terms must state their reuse assumption"). Compute-bound either way at reuse."""
    heads, latent, rope = cfg.num_attention_heads, cfg.kv_lora_rank, cfg.qk_rope_head_dim
    # The worst chip holds the chunk's last 160 queries; query at position x attends min(x + 1, top-k) keys.
    keys = sum(min(prefix + CHUNK - QUERIES + q + 1, cfg.index_topk) for q in range(QUERIES))
    union_rows = min(prefix + CHUNK, cfg.index_topk)
    return _op(
        "sparse_attention",
        matmul_flop=2 * keys * heads * (2 * latent + rope),
        eltwise=3 * keys * heads,
        dram_bytes=union_rows * KVPE_ROW_BYTES + QUERIES * heads * (2 * latent + rope) * BYTES["bf16"],
        sfpu={"exp": keys * heads},
    )


def indexer_depth_ops(cfg, prefix: int, hw: BlackholeChip = BLACKHOLE) -> list[OpBound]:
    """A full-indexer layer's context-dependent work for the chunk at ``prefix`` (the depth term's theoretical floor):
    gather the visible index keys and KVPE rows every chip lacks (caches deduped over the 16 chips) at the chip's
    fabric ingress, write and read them once; score (relu(q.k) per index head, LoFi as GLM-5.3, weighted head sum)
    over the chip's 160 queries; top-k over each query's visible scores (counted, not timed: no documented rate)."""
    visible = prefix + CHUNK
    missing = visible * (CHIPS - 1) / CHIPS
    ih, idim = cfg.index_n_heads, cfg.index_head_dim
    pairs = QUERIES * visible
    width = -(-visible // 32) * 32
    return [
        _op(
            "index_k_gather",
            dram_bytes=2 * missing * INDEX_K_ROW_BYTES,
            fabric_ns=missing * INDEX_K_ROW_BYTES / hw.gather_ingress_bytes_per_ns,
        ),
        _op(
            "index_score",
            matmul_flop=2 * pairs * ih * idim,
            fidelity="LoFi",
            eltwise=3 * pairs * ih,
            dram_bytes=QUERIES * width * BYTES["bf16"],
        ),
        _op(
            "index_topk",
            dram_bytes=QUERIES * width * BYTES["bf16"] + QUERIES * cfg.index_topk * BYTES["u32"],
            sfpu={"topk": QUERIES * width},
        ),
        _op(
            "kvpe_gather",
            dram_bytes=2 * missing * KVPE_ROW_BYTES,
            fabric_ns=missing * KVPE_ROW_BYTES / hw.gather_ingress_bytes_per_ns,
        ),
    ]


def moe_ops(cfg) -> list[OpBound]:
    """MoE block (router, dispatch, routed experts, shared expert, combine) on one chip.

    Routed experts: ``n_routed / 16`` experts per chip, gate / up / down in bfp4 (LoFi), each read once; tokens
    ``CHUNK x top_k`` spread equally. Shared expert: TP-sharded bfp8. Router: ``[CHUNK, 6144] @ [6144, n_routed]``,
    replicated bf16 weight. Dispatch and combine: each chip's ``ROWS / TP`` token rows x top_k leave and return over
    the fabric (all destinations remote, the conservative count), at the chip's gather ingress."""
    h, inter, e, k = cfg.hidden_size, cfg.moe_intermediate_size, cfg.n_routed_experts, cfg.num_experts_per_tok
    per_chip = e // CHIPS
    routed_rows = CHUNK * k / CHIPS
    moved = (ROWS / TP) * k * h * BYTES["bf16"]
    return [
        _op(
            "router",
            matmul_flop=2 * CHUNK * h * e / CHIPS,
            dram_bytes=h * e * BYTES["bf16"],
            sfpu={"exp_or_sigmoid": CHUNK * e / CHIPS},
        ),
        _op("dispatch", fabric_ns=moved / BLACKHOLE.gather_ingress_bytes_per_ns, dram_bytes=2 * moved),
        _op(
            "routed_experts",
            matmul_flop=2 * routed_rows * 3 * h * inter,
            fidelity="LoFi",
            dram_bytes=per_chip * 3 * h * inter * BYTES["bfp4"] + routed_rows * (2 * h + 2 * inter) * BYTES["bf16"],
        ),
        _op(
            "shared_expert",
            matmul_flop=2 * CHUNK * 3 * h * inter / CHIPS,
            dram_bytes=3 * h * inter / TP * BYTES["bfp8"],
        ),
        _op("combine", fabric_ns=moved / BLACKHOLE.gather_ingress_bytes_per_ns, dram_bytes=2 * moved),
    ]


def dense_ffn(cfg) -> OpBound:
    """Dense SwiGLU FFN (gate, up, down; bfp8, TP-sharded on the intermediate dim) on one chip."""
    h, inter = cfg.hidden_size, cfg.intermediate_size
    return _op(
        "dense_ffn",
        matmul_flop=2 * CHUNK * 3 * h * inter / CHIPS,
        dram_bytes=3 * h * inter / TP * BYTES["bfp8"] + ROWS * (h + inter / TP) * 2 * BYTES["bf16"],
        sfpu={"silu": ROWS * inter / TP},
    )


def lm_head(cfg, rows: int = 1) -> OpBound:
    """LM head on ``rows`` final rows (the sanity path's last token; prefill itself builds none), column-parallel
    over TP (vocab / 4 per chip, bfp8), then softcap ``tanh(x / 30) * 30`` (ML4). Per request, not per chunk."""
    h, vocab = cfg.hidden_size, cfg.vocab_size
    cap = getattr(cfg, "final_logit_softcapping", None)
    return _op(
        "lm_head",
        matmul_flop=2 * rows * h * vocab / TP,
        dram_bytes=h * vocab / TP * BYTES["bfp8"],
        eltwise=2 * rows * vocab / TP if cap else 0.0,
        sfpu={"tanh": rows * vocab / TP} if cap else {},
    )


def d2d_ns(payload: dict) -> float:
    """One chunk's boundary transfer, ``payload`` = {page kind: bytes per chunk} at the measured relay rates."""
    return sum(b / D2D_BYTES_PER_NS[kind] for kind, b in payload.items())


def boundary_payload(cfg, boundary: int) -> dict:
    """Bytes per chunk crossing the cut before layer ``boundary``: the activation; the top-k when that layer reuses the
    previous layer's (``receives_indexer_indices``); the KV record when a later layer attends to a source below the cut
    (``kv_sharing.kv_record_crosses``: the TP-replicated pack, ``ROWS`` rows of every chip)."""
    out = {"activation": CHUNK * cfg.hidden_size * BYTES["bf16"]}
    if cfg.indexer_types[boundary] == "shared":
        out["topk"] = CHUNK * cfg.index_topk * BYTES["u32"]
    if kv_sharing.kv_record_crosses(cfg, boundary):
        out["kv_record"] = CHIPS * ROWS * KVPE_ROW_BYTES
    return out


# --- measured anchors ----------------------------------------------------------------------------------------------

# Both curves below: run_multirank_pcc.sh <model> sc1_4x4, one Blackhole Galaxy at TDP limit 130 W
# (perf_gate.power_class() "14kw"), traced, real weights, one slot, the 1,044,480-token request (408 chunks; ML4 with
# PREFILL_REQUEST_LEN=1044480: its 8192-token golden prompt repeated), PCC GATE PASS 2/2, one run each. GLM-5.3:
# bh-glx-120-b06u02, head acadf474256, 2026-12-09 (tt_metal_tracker-5nmd.3.3). ML4: bh-glx-120-b09u08, head
# 7a196529cc2, 2026-12-11, the default cut 35 (PREFILL_PP_LAYER_COUNTS=35,37), full-indexer top-k overlapped with the
# KV gather (tt_metal_tracker-5nmd.3.10; serial at 94885e989ff on the same host: 17,542 / 5,228 tok/s at @2k / @1020k,
# stage 0 483 ms at @1020k). The serial b08u08 anchor before it (b17e612c853, 2026-12-10, 17,776 / 5,208 tok/s) read
# within 1.4% of the serial b09u08 run at every probe; the cut-36 runs before that (b06u02, acadf474256) repeated
# within 2.0% on one host and matched a b08u08 cut-36 run within 0.6%
# per stage. Probe chunk index -> throughput tok/s (summarize_ci_run.py: up to 8 retires centred on the probe) and, for
# ML4 (whose stage split the tests check), per-stage chunk_time ms (a stage's first to last layer ack, scaled to all its
# layers; the inbound D2D and queues excluded). Prefix of a probe = chunk index x 2560.
GLM53_SC1_4X4_130W = {
    "source": "run_multirank_pcc.sh glm53 sc1_4x4, bh-glx-120-b06u02 at 130 W, head acadf474256, 2026-12-09",
    "tok_s": {0: 24_668.5, 19: 23_425.8, 39: 21_213.6, 100: 19_029.2, 203: 15_957.0, 407: 11_783.2},
}
ML4_SC1_4X4_130W = {
    "source": "run_multirank_pcc.sh mistral_large_4 sc1_4x4 PREFILL_REQUEST_LEN=1044480 PREFILL_PP_LAYER_COUNTS=35,37, "
    "bh-glx-120-b09u08 at 130 W, head 7a196529cc2 (sparse MLA overlap), 2026-12-11",
    "tok_s": {0: 18_057.6, 19: 17_302.0, 39: 16_233.8, 100: 13_543.5, 203: 9_910.7, 407: 6_775.4},
    "stage_ms": {  # stage 0 = layers [0, 35), stage 1 = [35, 72)
        0: (126.8, 143.3),
        19: (136.9, 147.7),
        39: (149.9, 158.2),
        100: (192.7, 187.9),
        203: (254.2, 231.8),
        407: (372.8, 315.6),
    },
}
# MoE block per op, traced device time, us (slowest chip, median of 5 replays) at 2560 tokens on a 4x4 tray half:
# test_moe_block_models.BLOCK_US (moe_head, sparse_dispatch_2d, routed_experts_combine, moe_tail).
MOE_BLOCK_US = {
    "mistral_large_4": (290.8, 141.6, 1400.4, 58.1),  # "mistral_large_4-4x4-2560", synthetic weights, b09u08
    "glm_5_3": (317.3, 182.6, 998.2, 73.1),  # "glm53-4x4-2560" (measured with SP on axis 1, kept by #68747)
}
# GLM-5.3 sparse MLA attention half, traced host time ms, 4x4 tray half ("Galaxy 4x4"): test_sparse_mla_perf._TARGETS_MS
# -> (warm @ 51,200 cached, long @ 512,000 cached). The long full point stays the gathering target, 5.99 (the table's
# "glm_5_3" long traced up to 1575029e5d4, #69249; #68628 re-centred it to 3.56 for full layers dispatching their KV
# from 165K): the GLM-5.3 calibration periods (fit_glm53) were measured gathering, and ML4 gathers.
GLM53_MLA_4X4_MS = {"full": (2.16, 5.99), "shared": (1.47, 1.49)}
# ML4's own sparse MLA attention half, the same measure on its stage (SP on axis 0, scaled-FP8 KV, the model's fabric
# payload and L1_SMALL, synthetic weights, top-k overlapped with the KV gather as GLM-5.3's): the full-indexer RoPE
# layer 16, test_sparse_mla_perf._TARGETS_MS "Galaxy 4x4" "mistral_large_4" -> (warm, long). ML4 has no shared-layer
# row: its shared layers keep GLM-5.3's.
ML4_MLA_4X4_MS = {"full": (1.91, 6.14)}
ML4_MLA_ANCHOR_LAYER = 16
MLA_WARM_PREFIX, MLA_LONG_PREFIX = 51_200, 512_000  # tests/sparse_mla/perf_cases.py WARM_/LONG_CACHE_TOKENS


def _at_prefix_0(warm_ms: float, long_ms: float) -> float:
    """A full layer's attention half at prefix 0, extrapolated linearly from the warm and long points. The depth growth
    itself comes from the stack (``fit_glm53``, ``fit_ml4``), not from these points."""
    slope = (long_ms - warm_ms) / (MLA_LONG_PREFIX - MLA_WARM_PREFIX)
    return warm_ms - slope * MLA_WARM_PREFIX


def glm53_attention_anchor_ms() -> dict:
    """GLM-5.3's attention half at prefix 0: shared as measured (flat), full extrapolated to 0 (``_at_prefix_0``)."""
    return {"shared": GLM53_MLA_4X4_MS["shared"][0], "full": _at_prefix_0(*GLM53_MLA_4X4_MS["full"])}


def ml4_attention_anchor_ms() -> float:
    """ML4's full-indexer RoPE layer's attention half at prefix 0 (``_at_prefix_0`` of its own row)."""
    return _at_prefix_0(*ML4_MLA_4X4_MS["full"])


# --- scenarios ------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Scenario:
    """The assumptions this model cannot resolve, each as a multiplier or a cost.

    ``saved_per_ideal`` / ``added_per_ideal``: device time per ns of ideal for attention work ML4 removes / adds
    against GLM-5.3 (a matmul runs at 1/x of the FPU roof; 0 = the removal saves nothing). ``launch_ns``: per added
    small op (traced Galaxy 3 us, LoudBox 6.7 us; note "Small data-movement chains cost launches not bytes").
    ``dense_per_ideal``: dense FFN time per ideal (both models). ``routed_factor``: on the measured routed-expert op
    (real routing against the synthetic weights it was measured with; K3 real-weight layer 1 was 1.21x synthetic,
    ``BLOCK_US`` kimi_k3-8x4-5120 vs -weka-L1). ``depth_factor``: on ML4's per-full-layer depth cost, both curves
    being one run each: 1.13 (conservative) is the CI host spread on the GLM-5.3 full layer (``test_sparse_mla_perf``
    targets note, up to ~13%), 1 / 1.13 (optimistic) the same spread the other way. Whatever the factor, ML4's depth
    never goes below its overlapped floor (``depth_floor_ms``)."""

    name: str
    saved_per_ideal: float
    added_per_ideal: float
    launch_ns: float
    dense_per_ideal: float
    routed_factor: float
    depth_factor: float


CENTRAL = Scenario("central", 2.0, 2.0, 3_000.0, 2.0, 1.0, 1.0)
CONSERVATIVE = Scenario("conservative", 0.0, 3.0, 6_700.0, 3.0, 1.2, 1.13)
# Acceptance tolerance of the central prediction at a held-out probe: +-25%, the default of the knowledge note
# "Performance models are estimates with a tolerance band not oracles".
ACCEPTANCE_TOLERANCE = 0.25


# --- composition ----------------------------------------------------------------------------------------------------

ML4 = mistral_large_4_hf_config()
# GLM-5.3's HF-attribute config leaves out the MoE shape the MoE block reads from GLM53Config.
GLM53 = types.SimpleNamespace(
    **vars(glm_5_3_hf_config()),
    moe_intermediate_size=GLM53Config.MOE_INTERMEDIATE_SIZE,
    num_experts_per_tok=GLM53Config.NUM_EXPERTS_PER_TOKEN,
    n_shared_experts=GLM53Config.NUM_SHARED_EXPERTS,
)


def _ms(ns: float) -> float:
    return ns / 1e6


def _by_name(ops: list[OpBound]) -> dict:
    return {o.name: o.ideal_ns for o in ops}


def _ops_delta_ms(base: list[OpBound], ops: list[OpBound], sc: Scenario) -> float:
    """``ops`` minus ``base``: per op, the ideal saved times ``saved_per_ideal`` and the ideal added times
    ``added_per_ideal``, plus a launch per op ``base`` does not run."""
    base, ops = _by_name(base), _by_name(ops)
    delta = 0.0
    for name in set(base) | set(ops):
        d = ops.get(name, 0.0) - base.get(name, 0.0)
        delta += d * (sc.added_per_ideal if d > 0 else sc.saved_per_ideal)
        if name not in base:
            delta += sc.launch_ns
    return _ms(delta)


def attention_delta_ms(layer: Layer, sc: Scenario) -> float:
    """ML4's attention half minus GLM-5.3's of the same indexer kind, per layer (``_ops_delta_ms``)."""
    glm = attention_ops(GLM53, Layer(layer.index, layer.kind, layer.full_indexer))
    return _ops_delta_ms(glm, attention_ops(ML4, layer), sc)


def ml4_full_delta_ms(layer: Layer, sc: Scenario) -> float:
    """An ML4 full-indexer layer's attention half minus the anchor layer's (``ML4_MLA_ANCHOR_LAYER``: RoPE, owns its
    KV): a NoPE layer's wider q and ``wkv_b1``, a KV consumer's missing KV branch (``_ops_delta_ms``)."""
    anchor = layers_of(ML4, ML4_MLA_ANCHOR_LAYER, 1, last_stage=False)[0]
    return _ops_delta_ms(attention_ops(ML4, anchor), attention_ops(ML4, layer), sc)


def moe_block_ms(model: str, sc: Scenario) -> float:
    head, dispatch, routed, tail = MOE_BLOCK_US[model]
    factor = sc.routed_factor if model == "mistral_large_4" else 1.0
    return (head + dispatch + routed * factor + tail) / 1e3


def layer_base_ms(cfg, layer: Layer, sc: Scenario) -> dict:
    """A layer's measured-anchored terms at prefix 0 (before residual and depth), ms: ``attention`` and ``ffn``."""
    ml4 = cfg is ML4
    if layer.kind == "kv_only":
        ops = attention_ops(cfg, layer)
        return {"attention": _ms(sum(o.ideal_ns for o in ops) * sc.added_per_ideal), "ffn": 0.0}
    if ml4 and layer.full_indexer:
        attention = ml4_attention_anchor_ms() + ml4_full_delta_ms(layer, sc)
    else:
        attention = glm53_attention_anchor_ms()["full" if layer.full_indexer else "shared"]
        if ml4:
            attention += attention_delta_ms(layer, sc)
    if layer.kind == "dense":
        ffn = _ms(dense_ffn(cfg).ideal_ns * sc.dense_per_ideal)
    else:
        ffn = moe_block_ms("mistral_large_4" if ml4 else "glm_5_3", sc)
    return {"attention": attention, "ffn": ffn}


@dataclass(frozen=True)
class StageTime:
    first_layer: int
    num_layers: int
    terms: dict  # name -> ms per chunk

    @property
    def total_ms(self) -> float:
        return sum(self.terms.values())


def _stage_d2d_ms(cfg, first: int, count: int) -> float:
    """Inbound and outbound boundary transfers, both serial with this stage's compute."""
    n = cfg.num_hidden_layers
    cuts = [b for b in (first, first + count) if 0 < b < n]
    return _ms(sum(d2d_ns(boundary_payload(cfg, b)) for b in cuts))


def _stage_parts(cfg, first: int, count: int, sc: Scenario) -> tuple[dict, int, int]:
    """(terms without residual and depth, layers that take the residual, full-indexer layers that take depth)."""
    last_stage = first + count == cfg.num_hidden_layers
    layers = layers_of(cfg, first, count, last_stage)
    terms = {"attention": 0.0, "moe": 0.0, "dense_ffn": 0.0, "kv_only": 0.0}
    for layer in layers:
        base = layer_base_ms(cfg, layer, sc)
        if layer.kind == "kv_only":
            terms["kv_only"] += base["attention"]
            continue
        terms["attention"] += base["attention"]
        terms["dense_ffn" if layer.kind == "dense" else "moe"] += base["ffn"]
    terms["d2d"] = _stage_d2d_ms(cfg, first, count)
    residual_layers = sum(1 for la in layers if la.kind != "kv_only")
    full = sum(1 for la in layers if la.full_indexer and la.kind != "kv_only")
    return terms, residual_layers, full


@dataclass(frozen=True)
class Glm53Fit:
    """Per-layer residual (ms) and the per-full-indexer-layer depth cost (ms) at each probe prefix, fitted to GLM-5.3's
    measured sc1_4x4 period under one scenario."""

    scenario: str
    residual_ms: float
    depth_ms: dict  # prefix -> ms

    def depth_at(self, prefix: int) -> float:
        """Linear between probe prefixes, flat below the first and extrapolated past the last."""
        pts = sorted(self.depth_ms.items())
        if prefix <= pts[0][0]:
            return pts[0][1]
        for (p0, d0), (p1, d1) in zip(pts, pts[1:]):
            if prefix <= p1:
                return d0 + (d1 - d0) * (prefix - p0) / (p1 - p0)
        (p0, d0), (p1, d1) = pts[-2], pts[-1]
        return d1 + (d1 - d0) * (prefix - p1) / (p1 - p0)


def _periods_ms(curve: dict) -> dict:
    """A measured curve's period, ms per chunk (from the probe's throughput), by probe chunk index."""
    return {idx: CHUNK / tok_s * 1e3 for idx, tok_s in curve["tok_s"].items()}


def glm53_periods_ms() -> dict:
    return _periods_ms(GLM53_SC1_4X4_130W)


def ml4_periods_ms() -> dict:
    return _periods_ms(ML4_SC1_4X4_130W)


def _glm53_solver(sc: Scenario):
    """(residual ms per layer calibrated at the first probe, the depth solver): max_s(c_s + n_s x) = m is solved by
    x = min_s (m - c_s) / n_s, each stage increasing in x."""
    periods = glm53_periods_ms()
    parts = [_stage_parts(GLM53, f, c, sc) for f, c in GLM53_SPLIT]
    residual = min((periods[min(periods)] - sum(t.values())) / g for t, g, _ in parts)
    consts = [(sum(t.values()) + g * residual, f) for t, g, f in parts]
    return residual, lambda m: min((m - c) / f for c, f in consts)


def fit_glm53(sc: Scenario) -> Glm53Fit:
    """Calibrate ``residual`` at the first probe and ``depth`` at every probe so that the slower GLM-5.3 stage
    reproduces the 130 W period. One free number per measured period: this is a calibration, not a validation."""
    residual, solve = _glm53_solver(sc)
    depth = {idx * CHUNK: solve(m) for idx, m in glm53_periods_ms().items()}
    return Glm53Fit(sc.name, residual, depth)


@dataclass(frozen=True)
class Ml4Fit:
    """ML4's measured excess over the GLM-5.3-anchored composition: ``excess_ms`` on every layer that takes the
    residual, and ``depth_ratio`` on GLM-5.3's per-full-layer depth."""

    excess_ms: float
    depth_ratio: float


def fit_ml4() -> Ml4Fit:
    """Calibrate ML4's two numbers on its measured period under the central scenario, ``excess_ms`` at the first probe
    (depth 0 there) and ``depth_ratio`` at the deepest, by the same max-over-stages solve as ``fit_glm53``. The
    scenarios then vary the deltas and ``depth_factor`` around them. Two numbers for six measured periods: the four
    middle probes, the stage split and the layer kinds are held out."""
    glm = fit_glm53(CENTRAL)
    periods = ml4_periods_ms()
    first, last = min(periods), max(periods)
    parts = [_stage_parts(ML4, f, c, CENTRAL) for f, c in SPLIT]
    base = [(sum(t.values()) + g * glm.residual_ms, g, f) for t, g, f in parts]
    excess = min((periods[first] - b) / g for b, g, _ in base)
    depth = glm.depth_at(last * CHUNK)
    ratio = min((periods[last] - b - g * excess) / (f * depth) for b, g, f in base)
    return Ml4Fit(excess, ratio)


OPTIMISTIC = Scenario("optimistic", 3.0, 1.5, 3_000.0, 1.5, 1.0, 1 / 1.13)
SCENARIOS = {s.name: s for s in (OPTIMISTIC, CENTRAL, CONSERVATIVE)}


def depth_floor_ms(cfg, prefix: int) -> float:
    """The floor of a full-indexer layer's depth growth from prefix 0 (where the residual holds it) to ``prefix``: the
    score, then the top-k overlapped with the index-K and KVPE gathers (the sparse-MLA overlap sub-device split in
    ``tt/mla/mla.py``)."""

    def overlapped(p):
        ops = _by_name(indexer_depth_ops(cfg, p))
        return ops["index_score"] + max(ops["index_k_gather"] + ops["kvpe_gather"], ops["index_topk"])

    return _ms(overlapped(prefix) - overlapped(0))


def stage_time(
    cfg,
    first: int,
    count: int,
    prefix: int,
    sc: Scenario,
    fit: Glm53Fit | None = None,
    ml4: Ml4Fit | None = None,
) -> StageTime:
    """Time per chunk of the stage ``[first, first + count)`` of ``cfg`` (``ML4`` or ``GLM53``) at ``prefix``. ML4's
    stages take ``ml4`` (default ``fit_ml4()``): ``excess`` per layer and ``depth_ratio`` x ``depth_factor`` on the
    GLM-5.3 depth, never below the overlapped floor."""
    if not 0 <= prefix <= MAX_PREFIX:
        raise ValueError(f"prefix {prefix} outside [0, {MAX_PREFIX}]")
    fit = fit_glm53(sc) if fit is None else fit
    terms, residual_layers, full = _stage_parts(cfg, first, count, sc)
    terms["residual"] = residual_layers * fit.residual_ms
    depth = fit.depth_at(prefix)
    if cfg is ML4:
        ml4 = fit_ml4() if ml4 is None else ml4
        terms["excess"] = residual_layers * ml4.excess_ms
        depth = max(depth * ml4.depth_ratio * sc.depth_factor, depth_floor_ms(cfg, prefix))
    terms["depth"] = full * depth
    return StageTime(first, count, terms)


@dataclass(frozen=True)
class Prediction:
    prefix: int
    stages: dict  # scenario -> [StageTime]

    def period_ms(self, scenario: str = "central") -> float:
        return max(s.total_ms for s in self.stages[scenario])

    def pacing_stage(self, scenario: str = "central") -> int:
        times = [s.total_ms for s in self.stages[scenario]]
        return times.index(max(times))

    @property
    def band_ms(self) -> tuple:
        """Max over stages of each scenario's stage times (note: the band of a max is the max of the bands)."""
        return self.period_ms("optimistic"), self.period_ms("conservative")

    def tok_s(self, scenario: str = "central") -> float:
        return CHUNK / self.period_ms(scenario) * 1e3


def predict(prefix: int) -> Prediction:
    """ML4 stage times for the chunk at ``prefix`` on ``SPLIT``, under every scenario."""
    ml4 = fit_ml4()
    stages = {}
    for name, sc in SCENARIOS.items():
        fit = fit_glm53(sc)
        stages[name] = [stage_time(ML4, f, c, prefix, sc, fit, ml4) for f, c in SPLIT]
    return Prediction(prefix, stages)


def ttft_s(prompt_tokens: int, sc: Scenario) -> float:
    """Indicative ML4 TTFT on ``SPLIT``: the sum over the prompt's chunks of the slowest stage's time, plus the last
    chunk's passage through the other stage (note "Compose pipelined prefill TTFT from retire periods plus a fill")."""
    if prompt_tokens % CHUNK or not 0 < prompt_tokens <= MAX_PREFIX + CHUNK:
        raise ValueError(f"prompt of {prompt_tokens} tokens: a multiple of {CHUNK} up to {MAX_PREFIX + CHUNK}")
    fit, ml4 = fit_glm53(sc), fit_ml4()
    total = 0.0
    for d in range(prompt_tokens // CHUNK):
        times = [stage_time(ML4, f, c, d * CHUNK, sc, fit, ml4).total_ms for f, c in SPLIT]
        total += max(times)
    total += sum(times) - max(times)
    return total / 1e3


def main() -> None:  # pragma: no cover - report entry point
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prefix", type=int, nargs="*", default=[i * CHUNK for i in ML4_SC1_4X4_130W["tok_s"]])
    args = ap.parse_args()
    measured = ml4_periods_ms()
    for p in args.prefix:
        pr = predict(p)
        lo, hi = pr.band_ms
        s = pr.stages["central"][pr.pacing_stage()]
        terms = ", ".join(f"{k} {v:.1f}" for k, v in sorted(s.terms.items(), key=lambda kv: -kv[1]) if v)
        m = measured.get(p // CHUNK) if p % CHUNK == 0 else None
        seen = f" measured {m:.1f}" if m else ""
        print(f"prefix {p:>9}: {pr.period_ms():7.1f} ms [{lo:.1f}, {hi:.1f}]{seen} stage {pr.pacing_stage()} | {terms}")


if __name__ == "__main__":
    main()
