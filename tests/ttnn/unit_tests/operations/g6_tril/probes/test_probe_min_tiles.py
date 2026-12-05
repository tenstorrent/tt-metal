# Headroom probe (verifier): c1 device ns vs MIN_TILES_PER_CORE. Run with --profile --no-py-zones.
import pytest, torch, ttnn
import ttnn.operations.g6_tril.g6_tril_program_descriptor as pdm
from ttnn.operations.g6_tril import g6_tril, g6_tril_plan


@pytest.mark.parametrize("mtpc", [1, 2, 4, 8, 16])
def test_probe(device, mtpc):
    saved = pdm.MIN_TILES_PER_CORE
    pdm.MIN_TILES_PER_CORE = mtpc
    pdm.compute_plan.cache_clear()
    try:
        x = ttnn.from_torch(
            torch.randn(1, 1, 512, 512).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
        for _ in range(3):
            g6_tril(x, 0)
        ttnn.synchronize_device(device)
        print(f"PROBE mtpc={mtpc} cores={g6_tril_plan(x, 0).num_cores}")
    finally:
        pdm.MIN_TILES_PER_CORE = saved
        pdm.compute_plan.cache_clear()
