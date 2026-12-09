# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MTP (draft) layer's routed experts in the SHARED order (fused/moe prepare.py format 2, gate | up and down).

A model that shares MoE layers with the prefill stack (PrefillDecodeModel(shared_layers=...)) runs every MoE layer
of the decode side in the shared order, the MTP layer's too, so DecodeModel(mtp=True) reads these files with
expert_order="shared" ($HY4_MTP_SHARED_STREAMS). fused/mtp weights.py prepare_experts writes the same layer in the
other container (format 1, $HY4_MTP_STREAMS).

Host only, on the simulated mesh (no board); 5.6 GB (5.22 GiB):

    TT_METAL_MOCK_CLUSTER_DESC_PATH=tt_metal/third_party/umd/tests/cluster_descriptor_examples/blackhole_galaxy.yaml \
        python models/experimental/hy4_preview/fused/serve/agentx/prepare_mtp_shared.py [out]

Writes <out>/layer78/tp8g4/chip<cc>.{gate_up,down}.shared.tensorbin (default out: $HY4_MTP_SHARED_STREAMS, else
generated/hy4_preview/weights/moe_mtp_shared).
"""
import os
import sys

import torch

assert os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"), "host only: set TT_METAL_MOCK_CLUSTER_DESC_PATH"
from models.experimental.hy4_preview.fused.moe import prepare as MP
from models.experimental.hy4_preview.fused.mtp import weights as MW

out = sys.argv[1] if len(sys.argv) > 1 else MW.DEFAULT_SHARED_STREAMS
torch.set_num_threads(16)
MW.require_mtp()  # (tencent/Hy4 has no MTP layer)
with MW._mapped_names():
    info = MP.prepare_shared_layer(out, MW.MTP_LAYER, "tp8g4", kinds=("gate_up", "down"))
print(f"MTP experts, shared order: {info['bytes']} B in {info['seconds_total']} s under {out}; {info}", flush=True)
