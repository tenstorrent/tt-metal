"""Reference row-3 stamp of the M4 pool window (config "02"), v2 (t4-approved 12-16). Prefill writes it; decode's G-a readback checks it.

Logical window [4, 128] BF16 (row r = position 4g + r). Row 3 is never read by decode's pooling (at r == 3 the
kernel overwrites row 3 in L1 with the new key), so it carries the stamp. Every stamp word is 0x3F00 | byte
(a finite bf16 in [0.5, 1)), so no bf16 path can turn it into NaN/inf or canonicalize it. Row-3 channels:
  ch 0-3    'M' '4' 'P' 'S'        (0x4D 0x34 0x50 0x53)
  ch 4      version = 2
  ch 5      k = P % 4             (rows 0..k-1 hold data)
  ch 6-9    P = the window's end - 1 (decode's next position; len-1 at hand-off), uint32 little-endian
  ch 10-11  model layer id, uint16 little-endian
  ch 12-27  unused id slots, every word 0x3F00 (v1 carried token ids; prefill ranks never see them)
  ch 28-127 0x0000
Rows k..2 are zero. Packed (pool_state_cache_rows): channel c of row r is at byte
  (c // 32) * 256 + ((c % 32) // 16) * 128 + r * 32 + (c % 16) * 2   within the 1 KiB chunk.
"""
import struct

import torch

MAGIC = b"M4PS"
VERSION = 2


def stamp_bytes(P: int, layer: int) -> bytes:
    payload = MAGIC + bytes([VERSION, P % 4]) + struct.pack("<IH", P, layer) + bytes(16)
    assert len(payload) == 28
    return payload


def stamp_row(P: int, layer: int) -> torch.Tensor:
    """Row 3 as [128] bf16."""
    words = torch.zeros(128, dtype=torch.int32)
    words[:28] = torch.tensor([0x3F00 | b for b in stamp_bytes(P, layer)], dtype=torch.int32)
    return words.to(torch.int16).view(torch.bfloat16)


def read_stamp(row: torch.Tensor) -> dict | None:
    """Decode a read-back row 3 ([128] bf16): magic/version/k/P/layer, or None if any header word is not 0x3Fxx."""
    w = (row.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).tolist()
    if any(x >> 8 != 0x3F for x in w[:12]):
        return None
    b = bytes(x & 0xFF for x in w[:12])
    P, layer = struct.unpack("<IH", b[6:12])
    return {"magic": b[:4], "version": b[4], "k": b[5], "P": P, "layer": layer}


def check_row(row: torch.Tensor, P: int, layer: int) -> list[str]:
    """Problems with a read-back row 3 ([128] bf16); empty means a v2 stamp for (P, layer). Compares
    magic/version/k/P/layer; the id slots (ch 12-27) and ch 28-127 are reported only as a warning."""
    got = read_stamp(row)
    want = {"magic": MAGIC, "version": VERSION, "k": P % 4, "P": P, "layer": layer}
    if got != want:
        return [f"row3 stamp {got} != expected {want}"]
    w = (row.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF).tolist()
    if any(x != 0x3F00 for x in w[12:28]) or any(w[28:]):
        return [f"row3 header ok but tail words differ: {[hex(x) for x in w[12:28]]} / nonzero ch>=28"]
    return []


if __name__ == "__main__":
    for P in (4097, 4098, 4099, 4100):
        r = stamp_row(P, 7)
        assert torch.isfinite(r.float()).all() and not check_row(r, P, 7)
        assert check_row(r, P + 4, 7) and check_row(r, P, 8)
        print(P, [hex(int(w) & 0xFFFF) for w in r.view(torch.int16)[:12]])
