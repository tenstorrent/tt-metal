# Probe: L1 bank count, compute grid, and the L1 bank -> logical core map as the host sees it.
import pytest
import ttnn


@pytest.mark.use_module_device
def test_probe_banks(device):
    import torch

    grid = device.compute_with_storage_grid_size()
    l1 = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    dram = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    print(f"\nPROBE grid={grid.x}x{grid.y} l1_banks={l1.num_banks} dram_banks={dram.num_banks}")
    t = ttnn.from_torch(
        torch.zeros(1, 1, 32, 32 * 300, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    addr = t.buffer_address()
    pages = [p for p in ttnn._ttnn.reports.get_buffer_pages(device) if p.address == addr]
    pages.sort(key=lambda p: p.page_index)
    nb = l1.num_banks
    m = [(p.page_index, p.core_x, p.core_y, p.page_address) for p in pages[: nb + 2]]
    print("PROBE map", m)
    cores = {(c[1], c[2]) for c in m[:nb]}
    print("PROBE distinct cores for banks", len(cores), "pages", len(pages))
    # page nb sits in bank 0 at base + page
    print("PROBE page0 addr", m[0][3], "page nb addr", m[nb][3], "base", addr)
