"""CPU: P's fp8 packing == D's conversion (pfdec's bf16_to_e4m3_np = row_scatter.cpp bf16_to_e4m3, device-verified on all 65,536 bf16 patterns [M pfdec .46]) on ALL
65,536 bf16 bit patterns: against pfdec's function when its tree is present (PFDEC_TREE), and always against the frozen table checksum. Also: saturation (not NaN) for
out-of-range values, which is where torch's float8_e4m3fn cast differs."""
import os
import zlib

import numpy as np

from pf_two_node import zc_emit as Z

TABLE_CRC32 = 0xB4CA6F38  # crc32 of bf16_to_e4m3_np(arange(65536)) == pfdec's table (computed 2026-11-30 from ssinghal/dsv4p1-zc-writer b37ca933972)
PFDEC = os.environ.get("PFDEC_TREE", "/mnt/tt-data/ssinghal/wt/pfdec_zc")


def test_all_patterns_equal_d():
    allb = np.arange(65536, dtype=np.uint32)
    mine = Z.bf16_to_e4m3_np(allb)
    assert zlib.crc32(mine.tobytes()) == TABLE_CRC32
    f = os.path.join(PFDEC, "models/demos/blackhole/deepseek_v41_flash/tt/two_node_zc_writer.py")
    if os.path.exists(f):
        src = open(f).read()
        i = src.index("def bf16_to_e4m3_np")
        ns = {"np": np}
        exec(src[i : src.index("\n# ---", i)], ns)
        assert np.array_equal(mine, ns["bf16_to_e4m3_np"](allb)), "P's copy differs from pfdec's D conversion"
    # the byte path used by the exporter (LUT over raw bf16 bytes) gives the same bytes
    raw = allb.astype(np.uint16).tobytes()
    assert np.array_equal(Z.bf16_to_fp8_bytes(raw), mine)


def test_saturation_not_nan():
    big = np.array([0x4400, 0xC400, 0x7F80, 0xFF80], dtype=np.uint16)  # 512, -512, +inf, -inf (bf16)
    out = Z.bf16_to_e4m3_np(big)
    assert out.tolist() == [0x7E, 0xFE, 0x7E, 0xFE], [hex(x) for x in out]


if __name__ == "__main__":
    test_all_patterns_equal_d()
    test_saturation_not_nan()
    print("fp8: P == D conversion on all 65,536 bf16 patterns; saturation checked")
