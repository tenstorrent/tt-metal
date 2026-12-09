# Mimic what failed stock-fill tests leave allocated: 4 x (3 guards + 1 non-default-tile target), (1,1,64,256), L1.
import pytest, torch, ttnn

_HOLD = []


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_call(item):
    if "zeros_like" in item.nodeid and not _HOLD:
        dev = item.funcargs["device"]
        for dt, tile in [
            (ttnn.bfloat16, (16, 32)),
            (ttnn.bfloat16, (32, 16)),
            (ttnn.float32, (16, 32)),
            (ttnn.float32, (8, 32)),
        ]:
            for i in range(3):
                _HOLD.append(
                    ttnn.from_torch(
                        torch.full((1, 1, 64, 256), 2.0),
                        dtype=dt,
                        layout=ttnn.TILE_LAYOUT,
                        device=dev,
                        memory_config=ttnn.L1_MEMORY_CONFIG,
                    )
                )
                if i == 0:
                    _HOLD.append(
                        ttnn.from_torch(
                            torch.full((1, 1, 64, 256), -1.0),
                            dtype=dt,
                            layout=ttnn.TILE_LAYOUT,
                            device=dev,
                            memory_config=ttnn.L1_MEMORY_CONFIG,
                            tile=ttnn.Tile(tile),
                        )
                    )
