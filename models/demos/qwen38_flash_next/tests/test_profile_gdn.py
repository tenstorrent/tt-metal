# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Device profile of TPGatedDeltaNet on Galaxy (8, 4) at Flash-Next dims, random weights.

Decode: N=32 users per row as in Task 32, and N=1 as the decoder layer runs it. Prefill: T=128 at B=1.
2 warm-up calls, then 3 profiled calls between the PROFILE_START / PROFILE_END signposts.
Run each mode in its own process (Tracy post-processing fails on mixed runs):

    python -m tracy -r -p --no-op-info-cache -m pytest \
        models/demos/qwen38_flash_next/tests/test_profile_gdn.py -k decode-32
"""
import os

import pytest
import torch
from tracy import signpost

import ttnn
from models.demos.blackhole.qwen36.tt.gdn.tp import TPGatedDeltaNet, load_gdn_weights_tp
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, to_rows
from models.demos.qwen38_flash_next.tt.gdn import Qwen38GatedDeltaNet
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.tt_transformers.tt.ccl import TT_CCL

WARMUP_CALLS = 2
PROFILED_CALLS = 3


def _build_gdn(mesh_device, batch):
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=256)
    # Model args assert one user per row since TEN-14; Task 32 profiled decode at 32 users per row (da7b94f9a1),
    # and TPGatedDeltaNet reads the batch only from args.max_batch_size.
    args.max_batch_size = batch
    hf_gdn = ref.gdn(ref.text_config())
    impl = os.environ.get("TEN53_GDN_IMPL", "baseline").lower()

    implementations = {
        "baseline": TPGatedDeltaNet,
        "current": Qwen38GatedDeltaNet,
    }

    if impl not in implementations:
        raise ValueError(f"Unknown TEN53_GDN_IMPL: {impl}")

    gdn_cls = implementations[impl]

    gdn = gdn_cls(
        mesh_device,
        args,
        load_gdn_weights_tp(
            mesh_device,
            ref.state_dict(hf_gdn),
            args,
        ),
        TT_CCL(mesh_device),
    )

    print(
        f"TEN-53 PROFILE: impl={impl}, " f"wide_conv={os.environ.get('QWEN38_GDN_WIDE_PREFILL_CONV', '0')}",
        flush=True,
    )
    gdn.reset_state()
    return gdn, args


def _profile(mesh_device, call):
    for _ in range(WARMUP_CALLS):
        ttnn.deallocate(call())
    ttnn.synchronize_device(mesh_device)
    signpost("PROFILE_START")
    for _ in range(PROFILED_CALLS):
        ttnn.deallocate(call())
    ttnn.synchronize_device(mesh_device)
    signpost("PROFILE_END")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("mode, batch", [("decode", 32), ("decode", 1), ("prefill", 1)])
def test_profile_gdn(mesh_device, mode, batch):
    rows = mesh_device.shape[0]
    gdn, args = _build_gdn(mesh_device, batch)
    tokens = batch if mode == "decode" else 128
    x = to_rows(mesh_device, torch.randn(rows, 1, tokens, args.dim).to(torch.bfloat16))
    call = gdn.forward_decode if mode == "decode" else gdn.forward_prefill
    _profile(mesh_device, lambda: call(x))
