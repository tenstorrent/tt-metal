# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Kimi-K3.1 stacks on synthetic weights, with the caches the runner allocates for them.

For the K3.1 checks that need no reference: what the stack wrote (carries stored, rows past the last
chunk untouched), that a repeated request is bit-identical, and that a split stack matches the undivided
one. K3.1 is K3 with Gated DSA on its 24 full-attention layers, run through
K3's stack; accuracy against vLLM is the golden tests' job (`test_k31_golden.py`, the depth ladder's
K3.1 rungs).

One deliberate substitution: every layer's FFN is K3's dense FFN (`DENSE_FFN_CONFIG`). A synthetic
LatentMoE layer is 896 routed experts at 33 M parameters each, ~59 GB per layer; the MoE is the same
in K3 and K3.1 and covered by K3's own tests. Attention, norms, AttnRes and KDA are the model's own.

A stack that needs the model's own LatentMoE without a checkpoint builds with `KimiK31Config` and
`synthetic_state_dict(..., moe_chips=...)`, then `use_synthetic_moe`: the MoE block (the model's MoE) on
random weights, one chip's worth of routed experts repeated on every chip (see `synthetic_moe_weights`).

Weights are drawn per GLOBAL layer index, so every window sees the same weights: a pipeline rank
built from layers [12, 16) holds exactly what an undivided [0, 16) stack holds there.

Every helper takes its layout from the mesh it runs on (`stage_layout`): an 8x4 stage (one Galaxy) or a
4x4 stage (one tray half, tests/run_4x4_stage_tests.sh), as the K3.1 manifests lay them out.
"""

import pytest
import torch

import ttnn
from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32 import random_mla_weights
from models.demos.deepseek_v3_d_p.reference.kimi_k3.attn_res.weights import layer_query_names, output_query_names
from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import KimiK31Config, kimi_k3_1_hf_config
from models.demos.deepseek_v3_d_p.reference.kimi_k3_config import KimiK3Config, kimi_k3_kda_config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    SKIP_8X4_SP_AXIS_1,
    fabric2d_device_params,
    torus_x_device_params,
)
from models.demos.deepseek_v3_d_p.tests.kda.utils import random_weights as random_kda_weights
from models.demos.deepseek_v3_d_p.tests.kimi_k3.k31_stage import STAGE_LAYOUTS, StageLayout
from models.demos.deepseek_v3_d_p.tt.attn_res.weights import CHECKPOINT_PREFIX
from models.demos.deepseek_v3_d_p.tt.kimi_k3.transformer import TtKimiK3Transformer
from models.demos.deepseek_v3_d_p.tt.mla.utils import blockcyclic_positions
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import (
    create_gate_weights,
    create_latent_weights,
    create_shared_expert_weights,
)
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import TtMoEBlockFfn
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_device_params
from models.demos.deepseek_v3_d_p.tt.runners.input_prep import prepare_prefill_input_tensor
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding
from models.demos.deepseek_v3_d_p.utils.test_utils import gather_cache_natural


def stage_layout(mesh_device) -> StageLayout:
    """The K3.1 layout of the mesh's shape (`k31_stage.STAGE_LAYOUTS`): one Galaxy as one 8x4 stage (SP=8 on
    axis 0), or one tray half as one 4x4 stage (SP=4 on the axis-1 ring, TP=4 on the axis-0 line, unless the
    SP-axis knob swaps them)."""
    return STAGE_LAYOUTS[tuple(mesh_device.shape)]


# Cache capacity: a multiple of the allocator's 8192-token paging and of every layout's chunk (the cache
# write), as the runner's max_seq_len must be for K3.1. On 4x4 it is also a multiple of 20480 (16 TP-deduped
# stripes x 256 rows for bank alignment, and the chunk).
CACHE_LEN = 40960
STD = 0.02

# K3.1's config with every layer's FFN dense: the one substitution (see the module docstring).
DENSE_FFN_CONFIG = type("KimiK31ConfigDenseFfn", (KimiK31Config,), {"NUM_DENSE_LAYERS": KimiK31Config.NUM_LAYERS})


def hf_config():
    """K3.1's HF config at the synthetic stacks' cache capacity."""
    return kimi_k3_1_hf_config(CACHE_LEN)


def placements(moe_block: bool = False, **device_params) -> list:
    """`(mesh_device, device_params)` for each `STAGE_LAYOUTS` mesh at K3.1's L1_SMALL; extra `device_params`
    (e.g. a trace test's `trace_region_size`) are added or override (a test's own `l1_small_size`). `moe_block`:
    for a stack with the model's MoE (`use_synthetic_moe`), the fabric payload raised to one combine row of the
    MoE block, as the runner raises it.

    8x4 on Fabric2D. 4x4 on the stage's Linear/Ring fabric; it needs the Galaxy narrowed to one tray half
    (TT_VISIBLE_DEVICES and the 4x4 descriptor, set by tests/run_4x4_stage_tests.sh). Unnarrowed, the system
    mesh is 8x4 and requires_mesh_topology skips that row, and the 8x4 row skips on a tray half."""
    with_moe = (lambda params: moe_block_device_params(KimiK31Config, params)) if moe_block else (lambda params: params)
    return [
        pytest.param(
            (8, 4),
            with_moe(
                fabric2d_device_params(
                    fabric_payload_size=KimiK31Config.FABRIC_PAYLOAD_SIZE,
                    **{"l1_small_size": KimiK31Config.L1_SMALL_SIZE, **device_params},
                )
            ),
            marks=[pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"), SKIP_8X4_SP_AXIS_1],
            id="fabric2d-8x4",
        ),
        pytest.param(
            (4, 4),
            # The runner's packet size (the adapter's): at the arch maximum, the KDA layers' fused TP gather
            # (all_gather_minimal_matmul_async, on the Linear axis 0 here) overflows L1 with its mux buffers.
            with_moe(
                torus_x_device_params(
                    fabric_payload_size=get_adapter("kimi_k3_1").fabric_payload_size(),
                    **{"l1_small_size": KimiK31Config.L1_SMALL_SIZE, **device_params},
                )
            ),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            id=f"4x4-sp{STAGE_LAYOUTS[(4, 4)].sp_axis}",
        ),
    ]


def _lin(generator, out_features, in_features):
    return (torch.randn(out_features, in_features, generator=generator) * STD).to(torch.bfloat16)


def synthetic_moe_weights(layer_idx: int, chips: int) -> dict:
    """One layer's LatentMoE on random weights, in the state-dict form `TtMoEBlockFfn` takes: the router (gate
    weight and score bias), the shared expert, the latent pair with its norm, and the 896 routed experts.

    The routed experts are one chip's worth (896 / chips, at 33 M parameters each) repeated on every chip: 896
    distinct ones would take the host ~59 GB per layer in bf16. The router's 896 rows are all distinct, so tokens
    still spread over every expert of every chip; with random gate rows the spread is near uniform, not a trained
    router's skew. Router, shared expert and latent pair come from the MoE tests' creators (init_helpers)."""
    K = KimiK31Config
    hidden, latent, inter = K.EMB_SIZE, K.ROUTED_EXPERT_HIDDEN_SIZE, K.MOE_INTERMEDIATE_SIZE
    experts_per_chip = K.NUM_ROUTED_EXPERTS // chips
    generator = torch.Generator().manual_seed(4052 + layer_idx)
    pool = [
        {
            "gate_proj": _lin(generator, inter, latent),
            "up_proj": _lin(generator, inter, latent),
            "down_proj": _lin(generator, latent, inter),
        }
        for _ in range(experts_per_chip)
    ]
    return {
        "gate_weights": create_gate_weights(K.NUM_ROUTED_EXPERTS, hidden, seed=6078 + layer_idx),
        "shared_expert_weights": create_shared_expert_weights(
            hidden, K.SHARED_EXPERT_INTERMEDIATE_SIZE, seed=8104 + layer_idx
        ),
        "latent_weights": create_latent_weights(hidden, latent, seed=10130 + layer_idx),
        # The same objects on every chip: TtMoEBlockFfn then uploads one chip's experts replicated.
        "routed_expert_weights": [pool[e % experts_per_chip] for e in range(K.NUM_ROUTED_EXPERTS)],
    }


def use_synthetic_moe(transformer, layer_states: list) -> None:
    """Point every MoE layer of a stack built with `KimiK31Config` at its layer's `synthetic_moe_weights`
    (`layer_states`: the stack's window of `synthetic_state_dict(..., moe_chips=...)["layers"]`).

    `TtKimiK3Block` builds its MoE block layer to read the checkpoint and the TTNN weight cache; `TtMoEBlockFfn`
    also takes a state dict (the MoE block tests' way), so each layer's is rebuilt with one here. The block loads
    its weights at its first call, so nothing was read yet. Call this before the first forward or compile()."""
    assert len(layer_states) == len(transformer.layers), (len(layer_states), len(transformer.layers))
    for layer, state in zip(transformer.layers, layer_states):
        if getattr(layer, "moe_block", False):
            assert "routed_expert_weights" in state, f"layer {layer.layer_idx}: no synthetic MoE weights"
            layer.ffn = TtMoEBlockFfn(
                layer.mesh_device, KimiK31Config, layer.layer_idx, state_dict=state, options=layer.ffn.options
            )


def synthetic_state_dict(first_layer_idx: int, num_layers: int, moe_chips: int | None = None) -> dict:
    """Embedding, final norm, AttnRes queries, and per layer: norms, DSA or KDA, dense FFN. With `moe_chips` (the
    mesh's chip count) the layers past K3.1's dense ones hold `synthetic_moe_weights` in place of the dense FFN,
    for a stack built with `KimiK31Config`.

    The FFN weights (dense here, MoE in `synthetic_moe_weights`) draw from generators of their own, so a layer's
    AttnRes queries are the same values in both builds."""
    config = hf_config()
    hidden, inter = config.hidden_size, config.intermediate_size
    mla_layers = set(KimiK3Config.mla_layer_ids())
    layers, attn_res = [], {}
    for layer_idx in range(first_layer_idx, first_layer_idx + num_layers):
        generator = torch.Generator().manual_seed(2026 + layer_idx)
        layer = {
            "attn_norm_weight": torch.ones(hidden, dtype=torch.bfloat16),
            "ffn_norm_weight": torch.ones(hidden, dtype=torch.bfloat16),
        }
        if moe_chips is not None and layer_idx >= KimiK31Config.NUM_DENSE_LAYERS:
            layer.update(synthetic_moe_weights(layer_idx, moe_chips))
        else:
            ffn_generator = torch.Generator().manual_seed(12156 + layer_idx)
            layer["ffn_weights"] = {
                "gate_proj": _lin(ffn_generator, inter, hidden),
                "up_proj": _lin(ffn_generator, inter, hidden),
                "down_proj": _lin(ffn_generator, hidden, inter),
            }
        if layer_idx in mla_layers:
            layer["mla_weights"] = random_mla_weights(config, seed=layer_idx)
        else:
            layer["kda_weights"] = random_kda_weights(kimi_k3_kda_config())
        layers.append(layer)
        for name in layer_query_names(layer_idx, CHECKPOINT_PREFIX):
            attn_res[name] = _query(name, hidden, generator)

    generator = torch.Generator().manual_seed(2025)
    for name in output_query_names(CHECKPOINT_PREFIX):
        attn_res[name] = _query(name, hidden, generator)
    return {
        # Drawn in fp32 and cast, as `_lin`: torch's bf16 randn is several times slower on the host.
        "embed_weight": torch.randn(config.vocab_size, hidden, generator=generator).to(torch.bfloat16),
        "norm_weight": torch.ones(hidden, dtype=torch.bfloat16),
        "attn_res_weights": attn_res,
        "layers": layers,
    }


def _query(name, hidden, generator):
    if name.endswith("_norm.weight"):
        return torch.ones(hidden, dtype=torch.float32)
    return torch.randn(1, hidden, generator=generator) * STD


def window(state_dict: dict, first_layer_idx: int, num_layers: int) -> dict:
    """Layers [first_layer_idx, +num_layers) of a state dict that starts at global layer 0."""
    return {**state_dict, "layers": state_dict["layers"][first_layer_idx : first_layer_idx + num_layers]}


def build_stack(
    mesh_device,
    state_dict: dict,
    first_layer_idx: int,
    num_layers: int,
    *,
    is_first_rank: bool = True,
    is_last_rank: bool = True,
    kv_only_last_layer: bool = False,
    num_users: int = 1,
    forward_chunks: int = 1,
    residual_factory=None,
):
    """A rank's `TtKimiK3Transformer` and its caches from the serving allocator (`allocate_kv_cache`).

    TP-deduped scaled-FP8 kvpe, the bf8 indexer key cache, and the KDA slabs, attached to the model as
    the runner's compile() does. `num_users` is the slot count of every cache and slab and the model's
    user slots. The model's sequence is the layout's chunk. `forward_chunks` builds the model for packed
    forwards of that many chunks; `residual_factory` replaces the AttnRes stream (e.g. PlainResidualStream, the
    bisection arm).
    """
    layout = stage_layout(mesh_device)
    adapter = get_adapter("kimi_k3_1")
    config = hf_config()
    params = run_params(
        mesh_device,
        first_layer_idx,
        num_layers,
        is_first_rank=is_first_rank,
        is_last_rank=is_last_rank,
        kv_only_last_layer=kv_only_last_layer,
        num_users=num_users,
        forward_chunks=forward_chunks,
    )
    extra = {} if residual_factory is None else {"residual_factory": residual_factory}
    transformer = TtKimiK3Transformer(
        mesh_device,
        config,
        DENSE_FFN_CONFIG,
        state_dict,
        num_layers=num_layers,
        seq_len=layout.chunk,
        first_layer_idx=first_layer_idx,
        is_first_rank=is_first_rank,
        is_last_rank=is_last_rank,
        kv_only_last_layer=kv_only_last_layer,
        sp_axis=layout.sp_axis,
        tp_axis=layout.tp_axis,
        max_seq_len=CACHE_LEN,
        is_chunked=True,
        slot_num=num_users,
        sparse_kv_cache_format=adapter.resolve_sparse_kv_cache_format(params.sparse_kv_cache_format),
        tp_shard_kv=True,
        forward_chunks=forward_chunks,
        **extra,
    )
    if is_first_rank and first_layer_idx > 0:
        # The transformer reads a first rank past layer 0 as a capacity probe (PREFILL_PP_LAYER_OFFSET) and
        # gives it a one-tile random stand-in table, into which every id >= 32 clamps to one row. These windows
        # are real first ranks that embed their tokens, so they take the layer-0 rank's embedding instead.
        ttnn.deallocate(transformer.embed.weight)
        transformer.embed = TtParallelEmbedding(
            mesh_device=mesh_device,
            vocab_size=config.vocab_size,
            emb_dim=config.hidden_size,
            torch_weight=state_dict["embed_weight"],
            sp_axis=layout.sp_axis,
            tp_axis=layout.tp_axis,
        )
    caches = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=config, params=params)
    transformer.kda_states = caches.kda_states
    return transformer, caches


def run_params(
    mesh_device,
    first_layer_idx: int,
    num_layers: int,
    *,
    is_first_rank: bool = True,
    is_last_rank: bool = True,
    kv_only_last_layer: bool = False,
    num_users: int = 1,
    forward_chunks: int = 1,
    use_trace: bool = False,
) -> PrefillRunParams:
    """The `PrefillRunParams` the serving allocator sizes a synthetic rank's caches from, at the mesh's layout. A
    traced packed rank (`use_trace` with `forward_chunks` > 1) gets one more KV slot, the scratch slot of an empty
    chunk position."""
    layout = stage_layout(mesh_device)
    return PrefillRunParams(
        mesh_shape=tuple(mesh_device.shape),
        num_layers=num_layers,
        first_layer_idx=first_layer_idx,
        is_first_rank=is_first_rank,
        is_last_rank=is_last_rank,
        max_seq_len=CACHE_LEN,
        chunk_size=layout.chunk,
        num_users=num_users,
        capacity_factor=2,
        num_links=1,
        gate_mode_name="DEVICE_FP32",
        kv_only_last_layer=kv_only_last_layer,
        weight_cache_path=None,
        sp_axis=layout.sp_axis,
        tp_axis=layout.tp_axis,
        tp_shard_kv=True,
        sparse_kv_cache_format=None,
        use_trace=use_trace,
        forward_chunks=forward_chunks,
    )


def release(transformer, caches) -> None:
    if caches.kda_states is not None:
        caches.kda_states.deallocate()
    transformer.release_sub_device_managers()


def token_ids(num_tokens: int, seed: int = 7) -> list[int]:
    return torch.randint(
        0, KimiK31Config.VOCAB_SIZE, (num_tokens,), generator=torch.Generator().manual_seed(seed)
    ).tolist()


def upload_tokens(mesh_device, ids: list[int]) -> ttnn.Tensor:
    """One chunk's ids, SP-sharded the way the runner places them (natural order, contiguous per chip)."""
    shape, sp_axis = tuple(mesh_device.shape), stage_layout(mesh_device).sp_axis
    return prepare_prefill_input_tensor(ids, mesh_device, shape[sp_axis], False, shape, sp_axis)


def compose(mesh_device, tensor: ttnn.Tensor, rows: int) -> torch.Tensor:
    """A `[1, 1, seq/sp, hidden/tp]`-sharded activation as host `[rows, hidden]` in token order."""
    layout = stage_layout(mesh_device)
    dims = [0, 0]
    dims[layout.sp_axis], dims[layout.tp_axis] = 2, 3
    composer = ttnn.ConcatMesh2dToTensor(mesh_device, dims=tuple(dims), mesh_shape=tuple(mesh_device.shape))
    return ttnn.to_torch(tensor, mesh_composer=composer).reshape(-1, KimiK3Config.EMB_SIZE)[:rows]


def cache_rows(mesh_device, cache, chunk: int, rows: int) -> torch.Tensor:
    """Every slot of a TP-deduped kvpe (`MlaKvCache`) or index cache as logical float32 `[slots, rows, dim]`
    in token order, un-rotated from the block-cyclic layout `chunk`-token writes leave. The write grid
    need not divide the cache's per-chip rows."""
    gathered, stripes = gather_cache_natural(
        cache, mesh_device, tp_shard_kv=True, sp_axis=stage_layout(mesh_device).sp_axis
    )
    positions = blockcyclic_positions(stripes, chunk, gathered.shape[1])
    held = positions < rows
    natural = torch.zeros(gathered.shape[0], rows, gathered.shape[-1])
    natural[:, positions[held]] = gathered[:, held]
    return natural
