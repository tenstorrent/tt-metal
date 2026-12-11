"""K1 (tbperf): CPU reference of the bfp8_b QSA KV cache format (QWEN4_KV_FMT=bfp8). No ttnn.

Token row = k (256) | v (256) bf16. bfp8_b: one shared exponent per 16 consecutive dims of a token (= a face row of a
[tokens, dims] tile), 7-bit magnitude + sign per value, nearest-even, clamp 127 (tt-metal host packer convert_u32_to_bfp;
qsa_common.hpp fq_row). 16 tiles per chunk of 32 tokens: tile t (0..7 k dims 32t.., 8..15 v dims 32(t-8)..).

Group page (4 tokens, GP = 2304 B; DRAM page of the kv tensor):
  [0, 128)      exponents: byte (t * 2 + h) * 4 + r  (tile t, face column half h, token r of the group)
  [128, 2176)   mantissas: byte 128 + (t * 2 + h) * 64 + r * 16 + c  (c = dim within the 16-dim half)
  [2176, 2304)  zero pad (256 pages * 2304 B = 589824 B >= the GDN state's 561152 B per VB-1024 block region)
A group in chunk slot j (0..7) lands in tile rows 4 j .. 4 j + 3: face f = (j >= 4) * 2 + h, face rows (j % 4) * 4 ..
bfp8_b tile (1088 B): 64 B exponents (face f row i at f * 16 + i), then 4 faces x 16 rows x 16 B mantissas.
"""
import torch

GP = 2304
TILE_B = 1088


def _bits(x):
    return x.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF


def encode(rows: torch.Tensor):
    """rows [..., 512] -> (exp uint8 [..., 32], man uint8 [..., 512]) (bf16-rounded first)"""
    h = _bits(rows).reshape(*rows.shape[:-1], 32, 16)
    s, e, m = (h >> 15) & 1, (h >> 7) & 0xFF, h & 0x7F
    E = e.amax(-1, keepdim=True)
    full = torch.where(e > 0, 0x80 | m, torch.zeros_like(m))
    sh = (E - e + 1).clamp(max=30)
    q = full >> sh
    rem, half = full & ((1 << sh) - 1), (1 << sh) >> 1
    q = (q + ((rem > half) | ((rem == half) & (half > 0) & (q & 1 == 1))).int()).clamp(max=127)
    q = torch.where(e > 0, q, torch.zeros_like(q))
    man = torch.where(q > 0, (s << 7) | q, q)
    return E.squeeze(-1).to(torch.uint8), man.reshape(*rows.shape[:-1], 512).to(torch.uint8)


def decode(exp: torch.Tensor, man: torch.Tensor) -> torch.Tensor:
    """(exp [..., 32], man [..., 512]) -> fp32 values [..., 512] (exact bfp8_b values, representable in bf16)"""
    m = man.to(torch.int32).reshape(*man.shape[:-1], 32, 16)
    q, sgn = (m & 0x7F).float(), torch.where((m >> 7) & 1 == 1, -1.0, 1.0)
    sc = torch.pow(2.0, exp.to(torch.float32).unsqueeze(-1) - 133.0)
    return (sgn * q * sc).reshape(*man.shape[:-1], 512)


def to_pages(exp: torch.Tensor, man: torch.Tensor) -> torch.Tensor:
    """tokens grouped by 4: exp [G, 4, 32], man [G, 4, 512] -> pages uint8 [G, GP]"""
    G = exp.shape[0]
    pg = torch.zeros(G, GP, dtype=torch.uint8)
    # exp[g, r, b] with b = t * 2 + h  ->  byte b * 4 + r
    pg[:, :128] = exp.permute(0, 2, 1).reshape(G, 128)
    # man[g, r, b * 16 + c] -> byte 128 + b * 64 + r * 16 + c
    pg[:, 128:2176] = man.reshape(G, 4, 32, 16).permute(0, 2, 1, 3).reshape(G, 2048)
    return pg


def from_pages(pg: torch.Tensor):
    G = pg.shape[0]
    exp = pg[:, :128].reshape(G, 32, 4).permute(0, 2, 1).contiguous()
    man = pg[:, 128:2176].reshape(G, 32, 4, 16).permute(0, 2, 1, 3).reshape(G, 4, 512).contiguous()
    return exp, man


def chunk_tiles(pg8: torch.Tensor) -> torch.Tensor:
    """8 group pages (chunk slots 0..7) -> 16 bfp8_b tiles uint8 [16, 1088] (what the decode gather assembles)"""
    out = torch.zeros(16, TILE_B, dtype=torch.uint8)
    for j in range(8):
        g = pg8[j]
        r4 = j % 4
        for t in range(16):
            for h in range(2):
                f = (j >= 4) * 2 + h
                b = t * 2 + h
                out[t, f * 16 + r4 * 4 : f * 16 + r4 * 4 + 4] = g[b * 4 : b * 4 + 4]
                out[t, 64 + f * 256 + r4 * 64 : 64 + f * 256 + r4 * 64 + 64] = g[128 + b * 64 : 128 + b * 64 + 64]
    return out


def tile_values(tile: torch.Tensor) -> torch.Tensor:
    """one bfp8_b tile uint8 [1088] -> fp32 [32, 32] (row-major)"""
    e = tile[:64].to(torch.int32)
    m = tile[64:].to(torch.int32).reshape(4, 16, 16)
    out = torch.zeros(32, 32)
    for f in range(4):
        q, sgn = (m[f] & 0x7F).float(), torch.where((m[f] >> 7) & 1 == 1, -1.0, 1.0)
        v = sgn * q * torch.pow(2.0, e[f * 16 : f * 16 + 16].float() - 133.0).unsqueeze(1)
        out[(f // 2) * 16 : (f // 2) * 16 + 16, (f % 2) * 16 : (f % 2) * 16 + 16] = v
    return out


def selftest():
    torch.manual_seed(0)
    rows = (torch.randn(64, 512) * torch.exp(torch.randn(64, 1))).bfloat16().float()
    exp, man = encode(rows)
    val = decode(exp, man)
    pg = to_pages(exp.reshape(16, 4, 32), man.reshape(16, 4, 512))
    e2, m2 = from_pages(pg)
    assert torch.equal(e2.reshape(64, 32), exp) and torch.equal(m2.reshape(64, 512), man), "page round trip"
    sel = [3, 0, 15, 7, 7, 1, 12, 9]  # any 8 groups (repeats allowed)
    tiles = chunk_tiles(pg[sel])
    toks = torch.cat([val.reshape(16, 4, 512)[g] for g in sel])  # [32, 512]
    for t in range(16):
        assert torch.equal(tile_values(tiles[t]), toks[:, 32 * t : 32 * t + 32]), f"tile {t}"
    rel = ((val - rows).norm() / rows.norm()).item()
    print(f"kvfmt selftest ok: page round trip, 16 chunk tiles == decoded rows; bfp8 rel err {rel:.4f}")


if __name__ == "__main__":
    selftest()
