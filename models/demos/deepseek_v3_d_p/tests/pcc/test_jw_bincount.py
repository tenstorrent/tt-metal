# jw: device time of masked_bincount at the V4.1 per-chip routing shape (fixed overhead vs per-token)
import pytest
import torch
import ttnn
from loguru import logger

KER = "DEVICE KERNEL DURATION [ns]"


def _progs(device):
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    data = ttnn.get_latest_programs_perf_data()
    out = []
    for pl in data.values():
        for p in pl:
            if KER in p.program_analyses_results:
                out.append(int(p.program_analyses_results[KER].duration))
    return out


@pytest.mark.parametrize("S", [512, 4096])
@pytest.mark.parametrize("K", [6])
def test_jw_bincount(device, S, K):
    E = 256
    torch.manual_seed(0)
    idx = torch.stack([torch.randperm(E)[:K] for _ in range(S)]).to(torch.int32)
    table = torch.where(torch.arange(E) < 64, torch.zeros(E, dtype=torch.int32), -torch.ones(E, dtype=torch.int32))
    ti = ttnn.from_torch(idx, dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG)
    tt = ttnn.from_torch(table, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    h = ttnn.experimental.deepseek_prefill.masked_bincount(ti, tt, E, K)
    got = ttnn.to_torch(h).flatten()[:E].to(torch.int64)
    ref = torch.bincount(idx.flatten().long(), minlength=E)
    ref[64:] = 0
    ok = torch.equal(got, ref)
    _progs(device)
    for _ in range(3):
        ttnn.experimental.deepseek_prefill.masked_bincount(ti, tt, E, K)
    ns = _progs(device)
    logger.info(f"JWBC S={S} K={K}: correct={ok} per-call us {[round(n / 1e3, 1) for n in ns]}")
    assert ok
