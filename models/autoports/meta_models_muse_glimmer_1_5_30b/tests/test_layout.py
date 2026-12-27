"""Host-only: every weight tile is in the streams exactly once, where DESIGN.md says, and the banks are balanced."""
import torch
from models.autoports.meta_models_muse_glimmer_1_5_30b.tt import layout as L


def test_streams():
    for t in ("A", "M"):
        lens = [L.stream_len(t, s) for s in range(26)]
        seen = set(); per_bank = [0] * 8
        for s in range(26):
            b, r = L.place(lens, s, torch.arange(lens[s]))
            for x in zip(b.tolist(), r.tolist()):
                assert x not in seen and x[1] < L.bank_rows(lens); seen.add(x); per_bank[x[0]] += 1
        assert max(per_bank) - min(per_bank) <= 24, per_bank
    n = sum(L.stream_len(t, s) for t in ("A", "M") for s in range(26))
    ideal = 208 * 72 + 32 * 208 + 2 * 208 * 156 + 156 * 208
    assert n / ideal < 1.003, n / ideal


def test_pack_real_layer():
    ck = L.Checkpoint(); l = 3
    out = L.layer_tensors(ck, l); c = 2
    lens = [L.stream_len("M", s) for s in range(26)]
    rd = lambda t, lens, s, i: (lambda b, r: out[t][c, 0, r * 32 : r * 32 + 32, b * 32 : b * 32 + 32])(*[int(v) for v in L.place(lens, s, torch.tensor(i))])
    down = ck.layer(l, "mlp.down_proj").T[c * 4992 : (c + 1) * 4992]
    for s, k, j in ((0, 0, 0), (13, 100, 5), (24, 155, 7), (25, 77, 2)):
        assert torch.equal(rd("M", lens, s, 2496 + k * 8 + j), down[k * 32 : k * 32 + 32, (s * 8 + j) * 32 : (s * 8 + j) * 32 + 32])
    lens = [L.stream_len("A", s) for s in range(26)]
    kw = ck.layer(l, "self_attn.k_proj").T[:, 128:256] * (1 + ck.layer(l, "input_layernorm"))[:, None]
    assert torch.equal(rd("A", lens, 21, 9 * 3 + 2), kw[9 * 32 : 10 * 32, 32:64])  # column 65 = k tile 1
