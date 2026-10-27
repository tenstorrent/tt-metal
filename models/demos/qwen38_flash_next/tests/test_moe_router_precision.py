"""Task 33: compare Gather-free MoE routing against the FP32-Gather baseline.

Run: pytest models/demos/qwen38_flash_next/tests/test_moe_router_precision.py -v
"""

import pytest
import torch

import ttnn

E, K = 512, 10


@pytest.fixture(scope="module")
def bh_device():
    device = ttnn.open_device(device_id=0)
    try:
        yield device
    finally:
        ttnn.close_device(device)


def _select(logits, optimized):
    bf16 = ttnn.typecast(logits, ttnn.bfloat16)
    values, indices = ttnn.topk(bf16, k=K, dim=-1, largest=True, sorted=True)
    if optimized:
        kept = ttnn.typecast(values, ttnn.float32)
    else:
        kept = ttnn.gather(logits, dim=-1, index=indices)
    return indices, kept


@pytest.mark.parametrize("n", [32, 128])
@pytest.mark.parametrize("case", ["random", "near_ties", "bf16_boundaries"])
def test_router_precision(bh_device, n, case):
    generator = torch.Generator().manual_seed(3300 + n)
    scores = torch.randn((1, 1, n, E), generator=generator, dtype=torch.float32)
    if case == "near_ties":
        # Deliberately close candidates around the selection boundary.
        scores[..., :24] = 4.0 + torch.arange(24, dtype=torch.float32) * 0.0001
    elif case == "bf16_boundaries":
        scores = scores * 0.01
        scores[..., :24] = 6.0 + torch.arange(24, dtype=torch.float32) * 0.001

    logits = ttnn.from_torch(scores, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=bh_device)
    base_indices, base_logits = _select(logits, optimized=False)
    opt_indices, opt_logits = _select(logits, optimized=True)

    bi = ttnn.to_torch(base_indices).to(torch.int64)[..., :K]
    oi = ttnn.to_torch(opt_indices).to(torch.int64)[..., :K]
    assert torch.equal(bi, oi), "Expert indices changed"

    # Compare softmax on host to isolate the precision effect of the selected
    # logits; this is NOT a test of TTNN's softmax kernel.
    b = ttnn.to_torch(base_logits).float()[..., :K]
    o = ttnn.to_torch(opt_logits).float()[..., :K]
    bw = torch.softmax(b, dim=-1)
    ow = torch.softmax(o, dim=-1)
    max_abs = (bw - ow).abs().max().item()
    max_rel = ((bw - ow).abs() / bw.clamp_min(1e-8)).max().item()
    print(f"N={n} case={case}: weight max_abs={max_abs:.8f}, max_rel={max_rel:.6f}")

    # A loose smoke-test guard only; use the project's reference/HF router
    # tolerances to determine whether this optimization is acceptable.
    assert torch.isfinite(ow).all()
    assert max_abs <= 0.05, f"Large routing-weight deviation: {max_abs}"
