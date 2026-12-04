# jw: in-place partial RoPE vs slice + rotary_embedding_llama + concat (bit identity + device time)
import pytest
import torch
import ttnn
from loguru import logger
from models.demos.deepseek_v3_d_p.tt.v41 import jw_prope as P

KER = "DEVICE KERNEL DURATION [ns]"


def _dev_ns(device):
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    data = ttnn.get_latest_programs_perf_data()
    return sum(int(p.program_analyses_results[KER].duration) for pl in data.values() for p in pl if KER in p.program_analyses_results)


@pytest.mark.parametrize("H,S", [(16, 512), (64, 128)])
@pytest.mark.parametrize("neg", [False, True])
def test_jw_prope(device, H, S, neg):
    D, RD = 512, 64
    torch.manual_seed(0)
    dev = lambda x: ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    x = torch.randn(1, H, S, D)
    cos_t, sin_t = torch.randn(1, 1, S, RD).clamp(-1, 1), torch.randn(1, 1, S, RD).clamp(-1, 1)
    tm_t = torch.zeros(1, 1, 32, 32)
    tm_t[..., torch.arange(0, 32, 2), torch.arange(1, 32, 2)] = 1
    tm_t[..., torch.arange(1, 32, 2), torch.arange(0, 32, 2)] = -1
    cos, sin, tm = dev(cos_t), dev(sin_t), dev(tm_t)

    def ref():
        t = dev(x)
        nope = ttnn.slice(t, [0, 0, 0, 0], [1, H, S, D - RD])
        rope = ttnn.slice(t, [0, 0, 0, D - RD], [1, H, S, D])
        rope = ttnn.experimental.rotary_embedding_llama(rope, cos, ttnn.neg(sin) if neg else sin, tm, is_decode_mode=False)
        return ttnn.concat([nope, rope], dim=-1)

    def new():
        t = dev(x)
        return P.partial_rope_(t, cos, sin, tm, neg=neg)

    a, b = ttnn.to_torch(ref()), ttnn.to_torch(new())
    ident = torch.equal(a, b)
    diff = (a.float() - b.float()).abs().max().item()
    _dev_ns(device)
    ref(); ta = _dev_ns(device)
    new(); tb = _dev_ns(device)
    logger.info(f"JWPROPE H={H} S={S} neg={neg}: bit-identical={ident} maxdiff={diff:.3e}  ref {ta/1e3:.1f} us  new {tb/1e3:.1f} us (incl. host->dev copy of x)")
    assert diff < 0.05
