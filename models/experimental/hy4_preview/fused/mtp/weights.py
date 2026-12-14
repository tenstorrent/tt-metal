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

The layer's expert files carry a model record (fused/moe/prepare.py docstring): ``model_record()``, the preview's
identity, written at conversion and asked for by ``load_experts``. tencent/Hy4 has no MTP layer: model_record()
refuses it. Files converted before the record get it with

    ... python -m models.experimental.hy4_preview.fused.mtp.weights --out <dir> --adopt-model [--split tp8g4]

(both splits by default; fused/model/convert.py's adoption with the source check, under the layer's names; it also
writes the files.json these directories lack). ``--verify-source`` is convert.py's --verify --source of the layer
under its names (convert.py itself refuses layer 78 for both: it reads model.layers.<L>.*).
"""

from __future__ import annotations

import argparse
import os
import sys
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


def tensors(names):
    """Tensors of the MTP layer by their names under ``model.mtp_layers.0.``, fp32."""
    from models.experimental.hy4_preview.fused.projections import prepare as PP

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
    """fused/moe prepare.py reads ``model.layers.<MTP_LAYER>.`` from the MTP prefix (every read of that module: the
    conversion, the source hashes and the source check)."""
    from models.experimental.hy4_preview.fused.moe import prepare as MP

    with MP.renamed(lambda name: name.replace(f"model.layers.{MTP_LAYER}.", PREFIX)):
        yield


def model_record() -> dict:
    """The identity the MTP layer's expert files are written with and checked against (fused/moe prepare.py's
    ``model=``): the run's checkpoint, which must have an MTP layer."""
    from models.experimental.hy4_preview import checkpoint as CK

    ck = CK.checkpoint()
    if "mtp" not in ck.forms:
        raise CK.CheckpointError(f"{ck.name} has no MTP layer ({ck.root}): its expert files neither exist nor load")
    return ck.stamp()


def prepare_experts(out, split="tp8g4"):
    """The layer's 256 routed experts and its shared expert as the split's stream files under
    <out>/layer78/<split>/ (fused/moe prepare.py's container and stamp, and the MTP record)."""
    from models.experimental.hy4_preview.fused.moe import prepare as MP

    with _mapped_names():
        return MP.prepare_layer(out, MTP_LAYER, split, model=model_record())


def adopt_experts(out, split="tp8g4", threads=16):
    """fused/model/convert.py adopt_layer of the layer's format-1 files (the record after the source check; the
    missing files.json written): (status, message)."""
    from models.experimental.hy4_preview.fused.model import convert

    with _mapped_names():
        return convert.adopt_layer(
            out, MTP_LAYER, split, model=model_record(), dense=False, make_files_json=True, threads=threads
        )


def verify_experts(out, split="tp8g4", threads=16) -> list:
    """fused/model/convert.py's --verify --source of the layer's format-1 files under the layer's names: the files
    complete against files.json (sha256 again), the record ``model_record()``, its source hashes the checkpoint's,
    the sampled entries derived again equal. [] when all hold, else the problems."""
    from models.experimental.hy4_preview.fused.model import convert

    found, _ = convert.state(out, MTP_LAYER, rehash=True, threads=threads, split=split)
    if found != "complete":
        return [f"not complete: {found}"]
    with _mapped_names():
        return convert.verify_source(out, MTP_LAYER, split, model=model_record(), dense=False)


def load_experts(mesh_device, split="tp8g4", root=None):
    """[gate | up stream, down stream] as mesh tensors (fused/layer_mlp program.load_streams; the files' record must
    be ``model_record()``)."""
    from models.experimental.hy4_preview.fused.layer_mlp import program as M

    return M.load_streams(mesh_device, MTP_LAYER, split=split, root=root or DEFAULT_STREAMS, model=model_record())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_STREAMS)
    ap.add_argument("--split", default=None, help="tp8g4 (the default of a conversion), tp32; --adopt-model: both")
    ap.add_argument(
        "--adopt-model",
        action="store_true",
        help="no conversion: the model record (and files.json) for files converted before it, after the source check",
    )
    ap.add_argument(
        "--verify-source",
        action="store_true",
        help="no conversion: convert.py --verify --source of the layer (both splits unless --split)",
    )
    args = ap.parse_args(argv)
    if args.adopt_model and args.verify_source:
        ap.error("--adopt-model or --verify-source")
    assert os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"), "host only: set TT_METAL_MOCK_CLUSTER_DESC_PATH"
    torch.set_num_threads(16)
    if args.verify_source:
        bad = 0
        for split in [args.split] if args.split else ["tp8g4", "tp32"]:
            problems = verify_experts(args.out, split)
            bad += bool(problems)
            print(
                f"HY4_G50D MTP experts verify --source [{split}] under {args.out}: {'; '.join(problems) or 'equal'}",
                flush=True,
            )
        return 1 if bad else 0
    if args.adopt_model:
        bad = 0
        for split in [args.split] if args.split else ["tp8g4", "tp32"]:
            status, message = adopt_experts(args.out, split)
            bad += status not in ("adopted", "already")
            print(f"HY4_G50D MTP experts adopt-model [{split}] under {args.out}: {status}: {message}", flush=True)
        return 1 if bad else 0
    split = args.split or "tp8g4"
    info = prepare_experts(args.out, split)
    print(
        f"HY4_G50D MTP experts [{split}]: {info['bytes']} B in {info['seconds_total']} s under {args.out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
