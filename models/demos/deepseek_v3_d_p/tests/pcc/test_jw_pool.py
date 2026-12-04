# jw: V4.1 compressor softmax pooling (rate 4): current [b, n, rate, W] path (8x tile padding) vs an unpadded column-slice path
import pytest
import torch
import ttnn
from loguru import logger

KER = "DEVICE KERNEL DURATION [ns]"


def _ns(device):
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    data = ttnn.get_latest_programs_perf_data()
    return sum(int(p.program_analyses_results[KER].duration) for pl in data.values() for p in pl if KER in p.program_analyses_results)


def cur(gate, kv, rate, W, dtype):
    b, S = 1, int(gate.shape[2]); n = S // rate
    g = ttnn.typecast(ttnn.reshape(gate, [b, n, rate, W]), ttnn.float32)
    wts = ttnn.softmax(g, dim=2, numeric_stable=True)
    k = ttnn.typecast(ttnn.reshape(kv, [b, n, rate, W]), ttnn.float32)
    pooled = ttnn.typecast(ttnn.sum(ttnn.multiply(k, wts), dim=2), dtype)
    return ttnn.reshape(pooled, [b, 1, n, W])


def fast(gate, kv, rate, W, dtype):
    b, S = 1, int(gate.shape[2]); n = S // rate
    def cols(x):
        x = ttnn.to_layout(ttnn.reshape(ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT), [b, 1, n, rate * W]), ttnn.TILE_LAYOUT)
        x = ttnn.typecast(x, ttnn.float32)
        return [ttnn.slice(x, [0, 0, 0, r * W], [b, 1, n, (r + 1) * W]) for r in range(rate)]
    g, k = cols(gate), cols(kv)
    m = g[0]
    for r in range(1, rate):
        m = ttnn.maximum(m, g[r])
    e = [ttnn.exp(ttnn.subtract(g[r], m)) for r in range(rate)]
    den, num = e[0], ttnn.multiply(e[0], k[0])
    for r in range(1, rate):
        den = ttnn.add(den, e[r])
        num = ttnn.add(num, ttnn.multiply(e[r], k[r]))
    return ttnn.typecast(ttnn.divide(num, den), dtype)


@pytest.mark.parametrize("S", [512])
def test_jw_pool(device, S):
    rate, W = 4, 512
    torch.manual_seed(0)
    gt, kt = torch.randn(1, 1, S, W) * 3, torch.randn(1, 1, S, W)
    dev = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    gate, kv = dev(gt), dev(kt)
    gb, kb = ttnn.to_torch(gate).float(), ttnn.to_torch(kv).float()
    gold = (torch.softmax(gb.view(S // rate, rate, W), dim=1) * kb.view(S // rate, rate, W)).sum(1).view(1, 1, S // rate, W)
    a = ttnn.to_torch(cur(gate, kv, rate, W, ttnn.bfloat16)).float()
    b = ttnn.to_torch(fast(gate, kv, rate, W, ttnn.bfloat16)).float()
    _ns(device)
    cur(gate, kv, rate, W, ttnn.bfloat16); ta = _ns(device)
    fast(gate, kv, rate, W, ttnn.bfloat16); tb = _ns(device)
    gq = gold.to(torch.bfloat16).float()
    err = lambda x: ((x - gold).abs().max().item(), (x != gq).float().mean().item())
    logger.info(f"JWPOOL S={S}: cur {ta/1e3:.1f} us err {err(a)}  fast {tb/1e3:.1f} us err {err(b)}  identical {torch.equal(a, b)} "
                f"diff-frac {(a != b).float().mean().item():.4f}")
