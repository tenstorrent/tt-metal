# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from math import sqrt
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from ttml.formats.hf import HfSpec

import numpy as np
import ttnn
import ttml
from ttml.common.utils import build_rope_params_from_config, round_up_to_tile, validate_positive_int
from ttml.modules import (
    AbstractModuleBase,
    ColumnParallelLinear,
    Embedding,
    FeatureParallelEmbedding,
    LinearLayer,
    ModuleList,
    VocabParallelEmbedding,
)

from .. import EmbeddingPlacement, RunnerType, WeightTyingType, memory_efficient_runner
from ttml.parallel import SEQUENCE_DIM, TPStrategy, mark_partial
from .transformer import LlamaBlock, RMSNormLayer, compute_swiglu_intermediate_size


@dataclass(frozen=True)
class LlamaRopeScalingConfig:
    """Llama 3.x RoPE frequency scaling configuration."""

    scaling_factor: float = 0.0  # 0.0 means no scaling
    high_freq_factor: float = 4.0
    low_freq_factor: float = 1.0
    original_context_length: int = 0  # 0 means no scaling


@dataclass(frozen=True)
class LlamaConfig:
    """Llama model hyper-parameters.

    When ``tp_strategy`` enables tensor parallelism, the open mesh's ``"tp"`` axis size must
    evenly divide ``num_attention_heads``, ``num_key_value_heads``, and ``intermediate_size``
    with tile-aligned per-device MLP width (validated device-free at ``tp_size=1`` in
    ``__post_init__`` and against the live mesh in ``Llama.__init__`` via
    :meth:`check_tensor_parallel`).  The vocab does
    *not* need to be TP-divisible: the embedding and LM-head weights are padded internally
    to a multiple of ``32 * tp_size``, exposed as ``Llama.padded_vocab_size``. Under TP,
    the logits keep the padded columns, masked to -1e4.

    ``embedding_placement`` selects how the token-embedding table is placed across the
    TP axis (see :class:`EmbeddingPlacement`); it defaults to ``Replicated`` (no
    sharding) and is ignored when tensor parallelism is disabled.

    ``use_composite_sdpa`` runs the attention of the forward without a KV cache through
    ``scaled_dot_product_attention_composite``, which also accepts non-broadcast masks such as
    ``(B, 1, S, S)``. The KV-cache forward picks its SDPA from the mask shape.

    Context parallelism follows the parallelism context: turn CP on before the model is built, since the RoPE tables
    and the attention op are chosen then, and train at ``max_position_embeddings``.
    """

    hidden_size: int = 384
    intermediate_size: Optional[int] = None
    num_hidden_layers: int = 6
    num_attention_heads: int = 6
    num_key_value_heads: int = 2
    vocab_size: int = 256
    max_position_embeddings: int = 256
    rope_theta: float = 10000.0
    attention_bias: bool = False
    rms_norm_eps: float = 1e-5
    attention_dropout: float = 0.0
    mlp_dropout: float = 0.0
    runner_type: RunnerType = RunnerType.Default
    weight_tying: WeightTyingType = WeightTyingType.Disabled
    rope_scaling: LlamaRopeScalingConfig = field(default_factory=LlamaRopeScalingConfig)
    tp_strategy: TPStrategy = TPStrategy.NONE
    embedding_placement: EmbeddingPlacement = EmbeddingPlacement.Replicated
    use_composite_sdpa: bool = False

    def __post_init__(self):
        if self.max_position_embeddings % 32 != 0:
            raise ValueError(
                "Max position embeddings must be divisible by 32 due to current limitations in tensor. "
                f"Provided max_position_embeddings={self.max_position_embeddings}"
            )
        if self.hidden_size % 32 != 0:
            raise ValueError(
                "Hidden size must be divisible by 32 due to current limitations in tensor. "
                f"Provided hidden_size={self.hidden_size}"
            )
        if self.num_attention_heads <= 0:
            raise ValueError(
                "Number of attention heads must be a positive integer. "
                f"Provided num_attention_heads={self.num_attention_heads}"
            )
        if self.num_key_value_heads <= 0:
            raise ValueError(
                "Number of key/value heads must be a positive integer. "
                f"Provided num_key_value_heads={self.num_key_value_heads}"
            )
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                "Hidden size must be divisible by the number of attention heads. "
                f"Provided hidden_size={self.hidden_size}, num_attention_heads={self.num_attention_heads}"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "Number of attention heads must be divisible by the number of key/value heads. "
                f"Provided num_attention_heads={self.num_attention_heads}, num_key_value_heads={self.num_key_value_heads}"
            )
        if self.intermediate_size is not None:
            object.__setattr__(
                self, "intermediate_size", validate_positive_int(self.intermediate_size, what="intermediate_size")
            )
            if self.intermediate_size % ttnn.TILE_SIZE != 0:
                raise ValueError(
                    f"Intermediate size ({self.intermediate_size}) must be a multiple of {ttnn.TILE_SIZE} "
                    "so the packed gate|up halves stay tile-aligned"
                )
        if self.tp_strategy.tensor_parallel:
            self.check_tensor_parallel(1)

    def check_tensor_parallel(self, tp_size: int) -> None:
        """Raise ``ValueError`` unless *tp_size* devices on the ``"tp"`` axis can split this model: weight tying
        needs the vocab-parallel embedding, *tp_size* must divide ``num_attention_heads``, ``num_key_value_heads``,
        and ``intermediate_size`` with tile-aligned per-device MLP width, ``FeatureParallel`` embeddings must keep
        ``hidden_size // tp_size`` tile-aligned, and sequence parallelism requires ``max_position_embeddings``
        divisible by ``32 * tp_size``. Needs no device: ``__post_init__`` runs it at ``tp_size=1`` when tensor
        parallel is on, ``Llama.__init__`` checks the open mesh's ``"tp"`` size, and ``ttml.models.check_hf`` checks
        before a device opens."""
        tp_size = validate_positive_int(tp_size, what="tp_size")
        if (
            self.weight_tying == WeightTyingType.Enabled
            and self.embedding_placement != EmbeddingPlacement.VocabParallel
        ):
            raise ValueError(
                "weight tying ties the token embedding to the vocab-parallel LM head, so "
                "the embedding must share that layout: embedding_placement must be "
                f"VocabParallel, got {self.embedding_placement.name}. Set "
                "embedding_placement=VocabParallel or weight_tying=Disabled."
            )
        if self.num_attention_heads % tp_size != 0:
            raise ValueError(
                "Number of attention heads must be divisible by TP size. "
                f"num_attention_heads={self.num_attention_heads}, tp_size={tp_size}"
            )
        if self.num_key_value_heads % tp_size != 0:
            raise ValueError(
                "Number of key/value heads must be divisible by TP size. "
                f"num_key_value_heads={self.num_key_value_heads}, tp_size={tp_size}"
            )
        intermediate_size = self.intermediate_size
        if intermediate_size is None:
            intermediate_size = compute_swiglu_intermediate_size(self.hidden_size)
        if intermediate_size % tp_size != 0:
            raise ValueError(
                "Intermediate size must be divisible by TP size. "
                f"intermediate_size={intermediate_size}, tp_size={tp_size}"
            )
        if (intermediate_size // tp_size) % ttnn.TILE_SIZE != 0:
            raise ValueError(
                f"intermediate_size per device ({intermediate_size // tp_size}) must be a "
                f"multiple of {ttnn.TILE_SIZE} so the packed gate|up halves stay tile-aligned"
            )
        if (
            self.embedding_placement == EmbeddingPlacement.FeatureParallel
            and (self.hidden_size // tp_size) % ttnn.TILE_SIZE != 0
        ):
            raise ValueError(
                f"hidden_size per device ({self.hidden_size // tp_size}) must be a multiple of "
                f"{ttnn.TILE_SIZE} for FeatureParallel embedding."
            )
        if self.tp_strategy.sequence_parallel and self.max_position_embeddings % (ttnn.TILE_SIZE * tp_size) != 0:
            raise ValueError(
                f"sequence_parallel requires max_position_embeddings divisible by {ttnn.TILE_SIZE}*tp_size "
                f"(got max_position_embeddings={self.max_position_embeddings}, tp_size={tp_size})"
            )

    @classmethod
    def from_hf(cls, hf_config: str | os.PathLike | Mapping, max_position_embeddings: int, **overrides) -> LlamaConfig:
        """The architecture of a HuggingFace Llama checkpoint, read from its ``config.json``."""
        from ttml.formats.hf import check_hf_config, parse_rope_config, read_hf_config

        if not isinstance(hf_config, Mapping):
            hf_config = read_hf_config(hf_config)
        check_hf_config(hf_config, model_type="llama", model_label="Llama", hidden_act="silu")
        # The model has no MLP bias, and the loader cannot load attention biases.
        for bias in ("attention_bias", "mlp_bias"):
            if hf_config.get(bias, False) or overrides.get(bias, False):
                raise ValueError(f"{bias}=true is not supported")
        hidden_size = hf_config["hidden_size"]
        num_heads = hf_config["num_attention_heads"]
        head_dim = hf_config.get("head_dim", hidden_size // num_heads)
        if head_dim * num_heads != hidden_size:
            raise ValueError(f"head_dim {head_dim} * num_attention_heads {num_heads} != hidden_size {hidden_size}")

        rope_theta, llama3 = parse_rope_config(hf_config, default_theta=10000.0)
        rope_scaling = LlamaRopeScalingConfig(**llama3) if llama3 is not None else LlamaRopeScalingConfig()

        architecture = dict(
            hidden_size=hidden_size,
            intermediate_size=hf_config["intermediate_size"],
            num_hidden_layers=hf_config["num_hidden_layers"],
            num_attention_heads=num_heads,
            num_key_value_heads=hf_config.get("num_key_value_heads", num_heads),
            vocab_size=hf_config["vocab_size"],
            max_position_embeddings=max_position_embeddings,
            rope_theta=rope_theta,
            rms_norm_eps=hf_config.get("rms_norm_eps", 1e-6),  # HF's default
            weight_tying=(
                WeightTyingType.Enabled if hf_config.get("tie_word_embeddings", False) else WeightTyingType.Disabled
            ),
            rope_scaling=rope_scaling,
        )
        return cls(**{**architecture, **overrides})


class Llama(AbstractModuleBase):
    """Llama decoder-only transformer (Python implementation)."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()

        self.config = config
        sequence_parallel = config.tp_strategy.sequence_parallel

        if config.tp_strategy.tensor_parallel:
            # Pad the vocab so the LM head's sharded output rows are
            # tile-aligned: ColumnParallelLinear shards dim 2 across TP, so
            # each shard needs to be divisible by 32 -- i.e. the padded global
            # size must be a multiple of 32 * tp_size. forward() masks the
            # padded logits, so ``config.vocab_size`` can be anything.
            mesh = ttml.mesh()
            self.tp_size = mesh.axis_size("tp")
            config.check_tensor_parallel(self.tp_size)
            self._tp_axis = mesh.axis_index("tp")
            self.padded_vocab_size = round_up_to_tile(config.vocab_size, ttnn.TILE_SIZE * self.tp_size)
            self._tp_vocab_pad_bias: Optional[ttnn.Tensor] = None
            # No gather after LM head, because vocab_parallel_cross_entropy_loss
            # expects a vocab-sharded tensor. Under SP the head input is sequence-sharded
            # and the column-parallel input gather restores the full sequence, so the
            # logits come out exactly as in classic TP.
            self.fc = ColumnParallelLinear(
                config.hidden_size,
                self.padded_vocab_size,
                has_bias=False,
                gather_output=False,
                sequence_parallel=sequence_parallel,
                axis_name="tp",
            )
            if config.embedding_placement == EmbeddingPlacement.VocabParallel:
                self.tok_emb = VocabParallelEmbedding(
                    self.padded_vocab_size,
                    config.hidden_size,
                    weight_init=ttml.init.normal(0.0, 0.02),
                    sequence_parallel=sequence_parallel,
                    axis_name="tp",
                )
            elif config.embedding_placement == EmbeddingPlacement.FeatureParallel:
                self.tok_emb = FeatureParallelEmbedding(
                    self.padded_vocab_size,
                    config.hidden_size,
                    weight_init=ttml.init.normal(0.0, 0.02),
                    axis_name="tp",
                )
            else:
                self.tok_emb = Embedding(
                    self.padded_vocab_size,
                    config.hidden_size,
                    weight_init=ttml.init.normal(0.0, 0.02),
                )
        else:
            self.padded_vocab_size = round_up_to_tile(config.vocab_size)
            self.fc = LinearLayer(
                config.hidden_size,
                self.padded_vocab_size,
                False,
            )
            self.tok_emb = Embedding(
                self.padded_vocab_size,
                config.hidden_size,
                weight_init=ttml.init.normal(0.0, 0.02),
            )

        if config.weight_tying == ttml.models.WeightTyingType.Enabled:
            self.tok_emb.weight = self.fc.weight
        # The vocab is padded to a multiple of 32 (times the TP size), so the padded extent depends on the parallel
        # configuration; the logical row count lets ttml.distributed_checkpointing reshard the weight across it.
        self.fc.weight.checkpoint_layout = {"logical_extent": (2, config.vocab_size)}
        self.tok_emb.weight.checkpoint_layout = {"logical_extent": (2, config.vocab_size)}

        # Block 0 needs a sequence-sharded residual. Embeddings that emit the full sequence
        # on every rank are sliced locally; the vocab-parallel one already lands sharded.
        # At tp=1 there is nothing to slice.
        self._slice_sequence = (
            sequence_parallel and self.tp_size > 1 and not isinstance(self.tok_emb, VocabParallelEmbedding)
        )

        rope_params = build_rope_params_from_config(config, config.hidden_size // config.num_attention_heads)

        # Depth-scaled init for the residual-writing projections (attention out-proj, MLP
        # down-proj): each of them adds its output into the residual stream, so the stream's
        # variance at init grows ~linearly with the number of such additions.
        # Std is the usual 1/sqrt(fan_in) damped by 1/sqrt(N), where N is the total number of
        # residual additions. Each block adds into the stream twice (after attention and after
        # the MLP), so N = 2 * num_hidden_layers. fan_in differs between the two: hidden_size
        # for out-proj, intermediate_size for down-proj.
        intermediate_size = config.intermediate_size or compute_swiglu_intermediate_size(config.hidden_size)
        num_residual_writes = 2 * config.num_hidden_layers
        out_proj_init = ttml.init.normal(0.0, 1.0 / sqrt(config.hidden_size * num_residual_writes))
        down_proj_init = ttml.init.normal(0.0, 1.0 / sqrt(intermediate_size * num_residual_writes))

        # Transformer blocks (ModuleList auto-registers all blocks)
        self.blocks = ModuleList(
            [
                LlamaBlock(
                    hidden_size=config.hidden_size,
                    num_attention_heads=config.num_attention_heads,
                    num_key_value_heads=config.num_key_value_heads,
                    rope_params=rope_params,
                    attention_dropout=config.attention_dropout,
                    mlp_dropout=config.mlp_dropout,
                    intermediate_size=config.intermediate_size,
                    attention_bias=config.attention_bias,
                    rms_norm_eps=config.rms_norm_eps,
                    tp_strategy=config.tp_strategy,
                    out_proj_init=out_proj_init,
                    down_proj_init=down_proj_init,
                    use_composite_sdpa=config.use_composite_sdpa,
                )
                for _ in range(config.num_hidden_layers)
            ]
        )

        self.ln_fc = RMSNormLayer(config.hidden_size, config.rms_norm_eps)
        if sequence_parallel:
            mark_partial(self.ln_fc, "tp")

    def project_logits(self, hidden: ttml.autograd.Tensor) -> ttml.autograd.Tensor:
        logits = self.fc(hidden)
        if self.padded_vocab_size != self.config.vocab_size:
            if self.config.tp_strategy.tensor_parallel:
                # Vocab-sharded logits can't be sliced, so mask the padded columns: at -1e4 they get zero probability
                # and zero gradient.
                logits = ttml.ops.binary.add(
                    logits, self._vocab_pad_bias(logits.get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype)
                )
            else:
                logits = ttml.ops.reshape.slice(logits, -1, 0, self.config.vocab_size)
        return logits

    def forward(
        self,
        input: ttml.autograd.Tensor,
        mask: ttml.autograd.Tensor,
        kv_cache: Optional[ttml.models.KvCache] = None,
        new_tokens: Optional[int] = None,
        unpadded_token_positions: Optional[ttml.autograd.Tensor] = None,
        return_hidden: bool = False,
    ) -> ttml.autograd.Tensor:
        """``unpadded_token_positions``: [B, S] UINT32 ROW_MAJOR, sharded like input, ids < max_position_embeddings."""
        # Token IDs must be padded to the tile boundary so the embedding lookup
        # produces a tile-aligned tensor.  The padding is stripped after lookup.
        TILE_SIZE = 32
        input_shape = input.shape()
        actual_seq_len = input_shape[-1]
        padded_seq_len = ((actual_seq_len + TILE_SIZE - 1) // TILE_SIZE) * TILE_SIZE

        if self.config.tp_strategy.sequence_parallel:
            if kv_cache is not None:
                raise NotImplementedError(
                    "sequence_parallel does not support the KV-cache path: single-token decode has "
                    "no sequence to shard. Run inference with TPStrategy.TENSOR."
                )
            if actual_seq_len % (TILE_SIZE * self.tp_size) != 0:
                raise ValueError(
                    "sequence_parallel requires the input sequence length divisible by 32*tp_size "
                    f"(got seq_len={actual_seq_len}, tp_size={self.tp_size})"
                )

        input_padded = input
        if padded_seq_len != actual_seq_len:
            padding = [(0, 0), (0, 0), (0, 0), (0, padded_seq_len - actual_seq_len)]
            input_val_padded = ttnn.pad(input.get_value(), padding=padding, value=0.0)
            input_padded = ttml.autograd.create_tensor(input_val_padded)

        tok_emb_out = self.tok_emb(input_padded)

        out = tok_emb_out
        if padded_seq_len != actual_seq_len:
            slice_start = [0, 0, 0, 0]
            slice_end = [
                tok_emb_out.shape()[0],
                tok_emb_out.shape()[1],
                actual_seq_len,
                tok_emb_out.shape()[3],
            ]
            step = [1, 1, 1, 1]
            out_val = ttnn.slice(tok_emb_out.get_value(), slice_start, slice_end, step)
            out = ttml.autograd.create_tensor(out_val)

        if self._slice_sequence:
            out = ttml.ops.distributed.scatter(out, SEQUENCE_DIM, self._tp_axis)

        rope_positions = None
        if unpadded_token_positions is not None:
            rope_positions = ttml.ops.rope.RotaryEmbeddingPositions(unpadded_token_positions)
        for layer_idx, block in enumerate(self.blocks):
            extra_args = () if kv_cache is None else (kv_cache, layer_idx, new_tokens)
            if self.config.runner_type == ttml.models.RunnerType.MemoryEfficient:
                out = memory_efficient_runner(block, out, mask, *extra_args, rope_positions=rope_positions)
            elif self.config.runner_type == ttml.models.RunnerType.Default:
                out = block(out, mask, *extra_args, rope_positions=rope_positions)
            else:
                raise ValueError("Unknown runner type. Supported runner types ['default', 'memory_efficient']")

        out = self.ln_fc(out)
        if return_hidden:
            return out
        return self.project_logits(out)

    def _vocab_pad_bias(self, dtype: ttnn.DataType) -> ttml.autograd.Tensor:
        """The mask added to the vocab-sharded logits: 0 on real columns, -1e4 on padded ones, in ``dtype``."""
        if self._tp_vocab_pad_bias is None or self._tp_vocab_pad_bias.dtype != dtype:
            bias = np.zeros((1, 1, 1, self.padded_vocab_size), dtype=np.float32)
            bias[..., self.config.vocab_size :] = -1e4
            mapper = ttml.mesh().axis_mapper("tp", tdim=3)
            self._tp_vocab_pad_bias = ttml.autograd.Tensor.from_numpy(bias, ttnn.Layout.TILE, dtype, mapper).get_value(
                ttml.autograd.PreferredPrecision.NATIVE
            )
        return ttml.autograd.create_tensor(self._tp_vocab_pad_bias, requires_grad=False)

    @classmethod
    def hf_spec(
        cls,
        config: LlamaConfig,
        parameter_names: Optional[Iterable[str]] = None,
        root: Optional[str] = None,
    ) -> HfSpec:
        """The HuggingFace conversion spec for a Llama built from *config*."""
        return _build_hf_spec(config, parameter_names, root=root)


from .hf_format import _build_hf_spec, load_from_safetensors, patch_hf_config
from .flops import calculate_flops_per_token

__all__ = [
    "Llama",
    "LlamaConfig",
    "LlamaRopeScalingConfig",
    "calculate_flops_per_token",
    "load_from_safetensors",
    "patch_hf_config",
]
