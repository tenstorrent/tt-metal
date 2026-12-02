"""CPU tests of the runner-side host row store (ssport, 12-02)."""
import random

import torch

from models.demos.deepseek_v3_d_p.tt.v41.ssport.row_store import SOURCES, RowStore


def _blob(tokens, lo, E):
    """rows whose values encode (layer, position): ent{L}[i] = L * 1e6 + (lo / r + i), key the same * -1."""
    b = {"lo": lo, "hi": E}
    for L, r in SOURCES:
        e = torch.arange(lo // r, E // r, dtype=torch.float32) + L * 1e6
        b[f"ent{L}"] = e[:, None].expand(-1, 512).clone()
        b[f"key{L}"] = (-e)[:, None].expand(-1, 128).clone()
    return b


def test_match_put_returning_turns():
    rng = random.Random(3)
    G = 4096
    st = RowStore(G, 1 << 34)
    toks = [rng.randrange(1000, 9000) for _ in range(40000)]
    E1 = 4 * G + 640  # first turn: 4 whole blocks + a partial one
    assert st.match(toks, E1) == (0, [])
    assert st.put(toks, 0, E1, _blob(toks, 0, E1)) == 4
    E2 = 5 * G + 256  # returning turn extends the prompt past block 4
    B, blocks = st.match(toks, E2)
    assert B == 4 * G and len(blocks) == 4
    part = RowStore.concat(blocks, 0, B)
    for L, r in SOURCES:  # the stored rows are the first turn's rows, in order
        assert torch.equal(part[f"ent{L}"][:, 0], torch.arange(0, B // r, dtype=torch.float32) + L * 1e6)
    assert st.put(toks, B, E2, _blob(toks, B, E2)) == 1  # block 4 now whole
    assert st.match(toks, E2)[0] == 5 * G
    other = list(toks)
    other[5000] += 1  # a different conversation sharing only block 0
    assert st.match(other, E2)[0] == G


def test_lru_bound():
    st = RowStore(2048, 3 * 2048 * 1100 * 2 * 2)  # roughly 2-3 blocks
    rng = random.Random(5)
    for i in range(6):
        t = [rng.randrange(1000, 9000) for _ in range(4096)]
        st.put(t, 0, 4096, _blob(t, 0, 4096))
    assert st.bytes <= st.max_bytes and len(st.blocks) >= 1
