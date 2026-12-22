# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Stage 2c TTNN model modules for Mol-1 (all 14 modules with strict state-dict loading)."""

from .atom import (
    TTAtomAttentionDecoder,
    TTAtomAttentionEncoder,
    TTAtomSmallMLP,
    TTAtomTransformer,
    TTInputFeatureEmbedder,
    prepare_atom_index_cache,
    release_atom_index_cache,
)
from .common import (
    MolAdaptiveLayerNorm,
    MolAttentionPairBias,
    MolConditionedTransitionBlock,
    MolLayerNormModule,
    MolLinear,
    MolMSAPairWeightedAveraging,
    MolOuterProductMean,
    MolTransition,
    MolTriangleAttention,
    MolTriangleMultiplication,
    ensure_mesh_device,
)
from .confidence import TTConfidenceHead, prepare_atom_to_token_idx
from .diffusion import TTDiffusionModule
from .diffusion_conditioning import TTDiffusionConditioning
from .diffusion_transformer import (
    TTDiffusionTransformer,
    TTDiffusionTransformerBlock,
    TTProjectedPairBiases,
)
from .distogram import TTDistogramHead
from .embedders import (
    TTFourierEmbedding,
    TTRelativePositionEncoding,
    TTTrunkRecyclingInit,
)
from .msa_template import (
    TTMSABlock,
    TTMSAModule,
    TTMSAStack,
    TTTemplateEmbedder,
)
from .pairformer import (
    MolModuleDict,
    TTPairformerBlock,
    TTPairformerStack,
    TTPairformerWidthAdapter,
    TTPairMixerBlock,
)

__all__ = [
    "MolAdaptiveLayerNorm",
    "MolAttentionPairBias",
    "MolConditionedTransitionBlock",
    "MolLayerNormModule",
    "MolLinear",
    "MolMSAPairWeightedAveraging",
    "MolModuleDict",
    "MolOuterProductMean",
    "MolTransition",
    "MolTriangleAttention",
    "MolTriangleMultiplication",
    "TTAtomAttentionDecoder",
    "TTAtomAttentionEncoder",
    "TTAtomSmallMLP",
    "TTAtomTransformer",
    "TTConfidenceHead",
    "TTDiffusionConditioning",
    "TTDiffusionModule",
    "TTDiffusionTransformer",
    "TTDiffusionTransformerBlock",
    "TTDistogramHead",
    "TTFourierEmbedding",
    "TTInputFeatureEmbedder",
    "TTMSABlock",
    "TTMSAModule",
    "TTMSAStack",
    "TTPairMixerBlock",
    "TTPairformerBlock",
    "TTPairformerStack",
    "TTPairformerWidthAdapter",
    "TTProjectedPairBiases",
    "TTRelativePositionEncoding",
    "TTTemplateEmbedder",
    "TTTrunkRecyclingInit",
    "ensure_mesh_device",
    "prepare_atom_index_cache",
    "prepare_atom_to_token_idx",
    "release_atom_index_cache",
]
