# jw: V4.1 sliding-window attention as native causal SDPA with sliding_window_size (K-loop bounded to the window)
# vs the current full-width band-masked SDPA. Per chip: H_l heads, keys = [halo (sw) | own rows (S_l)], MQA (1 kv head).
import pytest
import torch
import ttnn
from loguru import logger

SW, D = 128, 512
KER = "DEVICE KERNEL DURATION [ns]"


def _dev_ns(device, n):
    ttnn.synchronize_device(device)
    ttnn.ReadDeviceProfiler(device)
    data = ttnn.get_latest_programs_perf_data()
    progs = sorted((int(p.program_execution_uid.runtime_id), int(p.program_analyses_results[KER].duration))
                   for plist in data.values() for p in plist if KER in p.program_analyses_results)
    return progs[-n:]


@pytest.mark.parametrize("S", [512, 2048])
def test_jw_swa_native(device, S):
    H = 16
    torch.manual_seed(0)
    q_t = torch.randn(1, H, S, D)
    kv_t = torch.randn(1, 1, SW + S, D)
    sink_t = torch.randn(1, H, 1, 1) * 0.5
    i = torch.arange(S).view(S, 1)
    j = torch.arange(SW + S).view(1, SW + S)
    band = torch.where((j > i) & (j <= i + SW), 0.0, float("-inf")).view(1, 1, S, SW + S)
    scale = D ** -0.5
    # torch reference (sink as an extra logit per head)
    lg = (q_t @ kv_t.transpose(-1, -2)) * scale + band
    lg = torch.cat([lg, sink_t.expand(1, H, S, 1)], dim=-1)
    ref = torch.softmax(lg, dim=-1)[..., :-1] @ kv_t

    dev = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)
    q, kv = dev(q_t), dev(kv_t)
    mask = dev(band.expand(1, 1, S, SW + S).contiguous())
    sinks = dev(sink_t.view(1, H, 1, 1).expand(1, H, 32, 32).contiguous() if False else sink_t.view(1, H, 1, 1))
    grid = device.compute_with_storage_grid_size()
    pc = ttnn.SDPAProgramConfig(compute_with_storage_grid_size=grid, q_chunk_size=128, k_chunk_size=128, exp_approx_mode=False)

    def old():
        return ttnn.transformer.scaled_dot_product_attention(q, kv, kv, attn_mask=mask, is_causal=False, scale=scale,
                                                              attention_sink=sinks, program_config=pc)

    zpad = dev(torch.zeros(1, H, SW, D))

    def new():
        qp = ttnn.concat([zpad, q], dim=2)
        o = ttnn.transformer.scaled_dot_product_attention(qp, kv, kv, is_causal=True, sliding_window_size=SW,
                                                          scale=scale, attention_sink=sinks, program_config=pc)
        return ttnn.slice(o, [0, 0, SW, 0], [1, H, SW + S, D])

    res = {}
    for name, f in (("old", old), ("new", new)):
        try:
            out = ttnn.to_torch(f()).float()
            err = (out - ref).abs().mean().item()
            _dev_ns(device, 1)
            for _ in range(3):
                f()
            ns = _dev_ns(device, 3 * (1 if name == "old" else 3))
            tot = sum(d for _, d in ns) / 3
            res[name] = (err, tot)
            logger.info(f"JWSWA S={S} {name}: mean|err| {err:.3e}  device {tot/1e3:.1f} us/call (all programs)")
        except Exception as e:  # noqa: BLE001
            logger.info(f"JWSWA S={S} {name}: FAILED {str(e)[:300]}")
            res[name] = (None, None)
    if res["old"][0] is not None and res["new"][0] is not None:
        logger.info(f"JWSWA S={S} new/old err {res['new'][0]/res['old'][0]:.3f}, speedup {res['old'][1]/res['new'][1]:.2f}x")
