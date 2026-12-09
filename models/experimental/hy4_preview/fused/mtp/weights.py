# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MTP layer's weights (``model.mtp_layers.0``) in the forms the fused layer programs read.

The checkpoint's MTP layer has every tensor of a full-indexer backbone layer under the same names, except the iHC
sites (it has none), and four of its own (enorm, hnorm, eh_proj, final_layernorm). So it is loaded by the backbone's
loaders under the name of a layer that does not exist: MTP_LAYER = 78, "LayerState 78".

    attention, indexer    fused/projections prepare.py's names, read from the MTP prefix (``attention_weights``)
    iHC sites             constants that make a site a plain residual (``residual_site`` / ``head_site``)
    routed experts        fused/moe prepare.py prepare_layer(out, 78, split) with the names mapped
                          (``prepare_experts``; host only, about 30 s and 5.3 GB a split):

    TT_METAL_MOCK_CLUSTER_DESC_PATH=... python -m models.experimental.hy4_preview.fused.mtp.weights \
        --out <dir> --split tp8g4
"""

from __future__ import annotations

import argparse
import os
from contextlib import contextmanager

import torch

MTP_LAYER = 78  # the layer slot behind the backbone's 78
PREFIX = "model.mtp_layers.0."
STREAMS_ENV = "HY4_MTP_STREAMS"  # where the layer's expert streams are (prepare_experts' --out)
DEFAULT_STREAMS = os.environ.get(STREAMS_ENV, "generated/hy4_preview/moe_streams_mtp")
# the layer's experts in the SHARED order (a model with expert_order="shared": fused/moe prepare.py format 2 of layer
# 78, made by fused/serve/agentx/prepare_mtp_shared.py)
SHARED_STREAMS_ENV = "HY4_MTP_SHARED_STREAMS"
DEFAULT_SHARED_STREAMS = os.environ.get(SHARED_STREAMS_ENV, "generated/hy4_preview/weights/moe_mtp_shared")


def require_mtp():
    """Refuse a checkpoint without an MTP layer (tencent/Hy4) before reading or converting the layer."""
    from models.demos.deepseek_v3_d_p.reference.hy4_identity import require_mtp_layer

    require_mtp_layer(os.environ["HY4_HF_MODEL"], "the MTP layer's weights (fused/mtp)")


def tensors(names):
    """Tensors of the MTP layer by their names under ``model.mtp_layers.0.``, fp32."""
    from models.experimental.hy4_preview.fused.projections import prepare as PP

    require_mtp()

    return PP.checkpoint_tensors([PREFIX + n for n in names])


def attention_weights():
    """(attention dict, indexer dict, sink [64]) as fused/projections layout.layer_weights takes them."""
    from models.experimental.hy4_preview.fused.projections import prepare as PP

    att = tensors(["self_attn." + n for n in PP.ATTENTION_NAMES])
    attention = {
        n.removesuffix(".weight") if n != "learnable_sink_param" else n: t for n, t in zip(PP.ATTENTION_NAMES, att)
    }
    indexer = dict(zip(PP.INDEXER_NAMES, tensors(["self_attn.indexer." + n for n in PP.INDEXER_NAMES])))
    return attention, indexer, attention["learnable_sink_param"].float().flatten()


def norms():
    """{name: weight [6144]} of the layer's five RMSNorms."""
    names = ("input_layernorm", "post_attention_layernorm", "final_layernorm", "enorm", "hnorm")
    return dict(zip(names, tensors([n + ".weight" for n in names])))


def router():
    """(weight [256, 6144], bias [256])."""
    return tuple(tensors(["mlp.gate.weight", "mlp.gate.e_score_correction_bias"]))


def residual_site(hidden: int = 6144, n: int = 4, large: float = 16.0):
    """An iHC site (fn, base, scale) that is a plain residual on stream 0: fn = 0, so the coefficients are the
    sigmoids of the bases: pre = (1, 0, 0, 0) and post = (1, 0, 0, 0) to 1e-6 (post = 2 sigmoid(0) + eps on stream
    0). With x in stream 0 the sublayer's input is x and stream 0 becomes x + F."""
    base = torch.tensor([large] + [-large] * (n - 1) + [0.0] + [-large] * (n - 1))
    return torch.zeros(2 * n, n * hidden), base, torch.ones(2)


def head_site(hidden: int = 6144, n: int = 4, large: float = 16.0):
    """The head's site as fused/model ends_fused.head_site takes it (fn [n, n C], base [n], scale [1]): its pre-mix
    is stream 0."""
    return torch.zeros(n, n * hidden), torch.tensor([large] + [-large] * (n - 1)), torch.ones(1)


@contextmanager
def _mapped_names():
    """fused/moe prepare.py reads ``model.layers.<MTP_LAYER>.`` from the MTP prefix."""
    from models.experimental.hy4_preview.fused.moe import prepare as MP

    plain = MP.checkpoint_tensors
    MP.checkpoint_tensors = lambda names: plain([n.replace(f"model.layers.{MTP_LAYER}.", PREFIX) for n in names])
    try:
        yield
    finally:
        MP.checkpoint_tensors = plain


def prepare_experts(out, split="tp8g4"):
    """The layer's 256 routed experts and its shared expert as the split's stream files under
    <out>/layer78/<split>/ (fused/moe prepare.py's container and stamp)."""
    from models.experimental.hy4_preview.fused.moe import prepare as MP

    require_mtp()
    with _mapped_names():
        return MP.prepare_layer(out, MTP_LAYER, split)


def load_experts(mesh_device, split="tp8g4", root=None):
    """[gate | up stream, down stream] as mesh tensors (fused/layer_mlp program.load_streams)."""
    from models.experimental.hy4_preview.fused.layer_mlp import program as M

    return M.load_streams(mesh_device, MTP_LAYER, split=split, root=root or DEFAULT_STREAMS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_STREAMS)
    ap.add_argument("--split", default="tp8g4")
    args = ap.parse_args()
    assert os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"), "host only: set TT_METAL_MOCK_CLUSTER_DESC_PATH"
    torch.set_num_threads(16)
    info = prepare_experts(args.out, args.split)
    print(
        f"HY4_G50D MTP experts [{args.split}]: {info['bytes']} B in {info['seconds_total']} s under {args.out}",
        flush=True,
    )
