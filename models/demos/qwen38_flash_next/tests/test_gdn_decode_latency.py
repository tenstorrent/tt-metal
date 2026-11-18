import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen36.tt.gdn.tp import load_gdn_weights_tp
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, to_rows
from models.demos.qwen38_flash_next.tt.gdn import Qwen38GatedDeltaNet
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.tt_transformers.tt.ccl import TT_CCL


@pytest.mark.parametrize("fused", [False, True], ids=["unfused", "fused"])
@parametrize_galaxy()
@torch.no_grad()
def test_gdn_decode_latency(mesh_device, fused):
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")

    args = Qwen38FlashNextModelArgs(
        mesh_device,
        max_batch_size=1,
        max_seq_len=256,
    )
    args.max_batch_size = 32

    hf_gdn = ref.gdn(ref.text_config())

    gdn = Qwen38GatedDeltaNet(
        mesh_device,
        args,
        load_gdn_weights_tp(
            mesh_device,
            ref.state_dict(hf_gdn),
            args,
        ),
        TT_CCL(mesh_device),
    )

    gdn.decode_fused = fused
    gdn._stable_state = True
    gdn.reset_state()

    rows = mesh_device.shape[0]

    x = to_rows(
        mesh_device,
        torch.randn(rows, 1, 32, args.dim).to(torch.bfloat16),
    )

    warmup = 10
    iterations = 30

    def step():
        y = gdn.forward_decode(x)
        ttnn.synchronize_device(mesh_device)
        ttnn.deallocate(y)

    for _ in range(warmup):
        step()

    samples = []

    for _ in range(iterations):
        start = time.perf_counter()
        step()
        samples.append((time.perf_counter() - start) * 1000)

    samples.sort()

    print(
        f"\nTEN-53 LATENCY fused={fused} "
        f"stable={gdn._stable_state} "
        f"mean={statistics.mean(samples):.3f} ms "
        f"median={statistics.median(samples):.3f} ms "
        f"p90={samples[int(0.9 * (len(samples) - 1))]:.3f} ms",
        flush=True,
    )
