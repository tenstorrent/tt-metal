import torch
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import kv as KV


def test_pack_roundtrip():
    k, v = torch.randn(3, 128, 128), torch.randn(3, 128, 128)
    b = KV.pack(k, v)
    assert torch.equal(b[1, 2 * 4 + 3, 5, 6], k[1, 3 * 32 + 5, 2 * 32 + 6])  # K: tile d * 4 + j
    assert torch.equal(b[1, 16 + 3 * 4 + 2, 5, 6], v[1, 3 * 32 + 5, 2 * 32 + 6])  # V: tile 16 + j * 4 + d
    k2, v2 = KV.unpack(b)
    assert torch.equal(k, k2) and torch.equal(v, v2)
