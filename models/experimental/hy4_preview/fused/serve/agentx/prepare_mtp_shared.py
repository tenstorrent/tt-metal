# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MTP (draft) layer's routed experts in the SHARED order (fused/moe prepare.py format 2, gate | up and down).

A model that shares MoE layers with the prefill stack (PrefillDecodeModel(shared_layers=...)) runs every MoE layer
of the decode side in the shared order, the MTP layer's too, so DecodeModel(mtp=True) reads these files with
expert_order="shared" ($HY4_MTP_SHARED_STREAMS). fused/mtp weights.py prepare_experts writes the same layer in the
other container (format 1, $HY4_MTP_STREAMS).

Host only, on the simulated mesh (no board); 5.6 GB (5.22 GiB):

    TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_galaxy.yaml \
        python models/experimental/hy4_preview/fused/serve/agentx/prepare_mtp_shared.py [out] \
            [--adopt-model | --verify-source]

Writes <out>/layer78/tp8g4/chip<cc>.{gate_up,down}.shared.tensorbin, manifest.shared.json and files.shared.json
(default out: $HY4_MTP_SHARED_STREAMS, else generated/hy4_preview/weights/moe_mtp_shared), with the MTP layer's model
record (fused/mtp weights.py model_record: the preview's identity; tencent/Hy4 has no MTP layer and is refused).
--adopt-model: no conversion; files written before the record get it (and files.shared.json) after the source
check, by fused/model/convert.py's adoption under the layer's names (manifest.shared.json is first copied to
manifest.shared.json.pre_adopt). --verify-source: convert.py's --order shared --verify --source of the layer under
its names (convert.py refuses layer 78 itself).
"""
import argparse
import os
import sys

import torch

SPLIT = "tp8g4"
KINDS = ("gate_up", "down")


def prepare(out):
    from models.experimental.hy4_preview.fused.moe import prepare as MP
    from models.experimental.hy4_preview.fused.mtp import weights as MW

    with MW._mapped_names():
        return MP.prepare_shared_layer(out, MW.MTP_LAYER, SPLIT, kinds=KINDS, model=MW.model_record())


def adopt(out, threads=16):
    """(status, message) of fused/model/convert.py adopt_layer on the layer's format-2 files."""
    from models.experimental.hy4_preview.fused.model import convert
    from models.experimental.hy4_preview.fused.mtp import weights as MW

    with MW._mapped_names():
        return convert.adopt_layer(
            out, MW.MTP_LAYER, SPLIT, order="shared", model=MW.model_record(), dense=False, threads=threads
        )


def verify(out, threads=16) -> list:
    """fused/model/convert.py's --order shared --verify --source of the layer under its names: the files complete
    against files.shared.json (sha256 again), the record the MTP layer's, its source hashes the checkpoint's, the
    sampled entries derived again equal. [] when all hold, else the problems."""
    from models.experimental.hy4_preview.fused.model import convert
    from models.experimental.hy4_preview.fused.mtp import weights as MW

    found, _ = convert.shared_state(out, MW.MTP_LAYER, SPLIT, rehash=True, threads=threads)
    if found != "complete":
        return [f"not complete: {found}"]
    with MW._mapped_names():
        return convert.verify_source(out, MW.MTP_LAYER, SPLIT, order="shared", model=MW.model_record(), dense=False)


def main(argv=None) -> int:
    from models.experimental.hy4_preview.fused.mtp import weights as MW

    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=MW.DEFAULT_SHARED_STREAMS)
    ap.add_argument("--adopt-model", action="store_true", help="no conversion: the record after the source check")
    ap.add_argument("--verify-source", action="store_true", help="no conversion: convert.py --verify --source")
    args = ap.parse_args(argv)
    if args.adopt_model and args.verify_source:
        ap.error("--adopt-model or --verify-source")
    assert os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"), "host only: set TT_METAL_MOCK_CLUSTER_DESC_PATH"
    torch.set_num_threads(16)
    if args.verify_source:
        problems = verify(args.out)
        print(f"MTP experts, shared order, verify --source under {args.out}: {'; '.join(problems) or 'equal'}")
        return 1 if problems else 0
    if args.adopt_model:
        status, message = adopt(args.out)
        print(f"MTP experts, shared order, adopt-model under {args.out}: {status}: {message}", flush=True)
        return 0 if status in ("adopted", "already") else 1
    info = prepare(args.out)
    print(
        f"MTP experts, shared order: {info['bytes']} B in {info['seconds_total']} s under {args.out}; {info}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
