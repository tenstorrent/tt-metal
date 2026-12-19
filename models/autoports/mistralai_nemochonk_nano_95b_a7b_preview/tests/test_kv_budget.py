"""Host check of tt/kv_budget.py (no ttnn, no device): the served pool at the RC config and the startup reserve check.
python models/autoports/mistralai_nemochonk_nano_95b_a7b_preview/tests/test_kv_budget.py"""
import importlib.util
import os

spec = importlib.util.spec_from_file_location(
    "kv_budget", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tt", "kv_budget.py"))
kb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kb)

G = kb.GIB
BLOCK_BYTES = 32 * (512 * 2 + 128 * 2048 // 1024) * 8  # mqa.cache.bytes_per_block() with fp8idx: 327680
SNAP = 64 * 32 * (3 * 4224 * 2 + 6 * 128 * 64 * 4)  # 64 snapshots x 32 GDP layers per chip


def main():
    assert BLOCK_BYTES == 327680
    ok = True
    # RC config: 1M, 16 seqs, defaults (free after build 4.10 GiB, reserve 1.2 GiB) -> the floor 8208
    n, d = kb.pool_blocks(1048576, 128, 16, BLOCK_BYTES, SNAP)
    print(f"RES RC config: {n} blocks, fit {d['fit_blocks']}, floor {d['floor_blocks']}, clamped {d['clamped']}, "
          f"pool {d['pool_bytes'] / G:.3f} GiB, predicted free {d['predicted_free'] / G:.3f} GiB")
    ok &= n == 8208 and d["floor_blocks"] == 8208
    t = kb.tokens_for_plugin(n, 128, 16)
    ok &= -(-t // 128) + 16 == n  # the plugin's arithmetic (worker.get_num_available_blocks_tt)
    # more free DRAM -> more blocks above the floor; a larger reserve never goes below the floor
    n2, _ = kb.pool_blocks(1048576, 128, 16, BLOCK_BYTES, SNAP, free_after_build=int(5.0 * G))
    n3, _ = kb.pool_blocks(1048576, 128, 16, BLOCK_BYTES, SNAP, reserve=int(3 * G))
    n4, _ = kb.pool_blocks(131072, 128, 16, BLOCK_BYTES, SNAP)
    print(f"RES free 5.0 GiB: {n2}; reserve 3 GiB: {n3}; max_model_len 128K: {n4}")
    ok &= n2 > 8208 and n3 == 8208 and n4 == 8115  # 128K: floor 1040, the fit (8115) wins
    # env names
    os.environ["NEMOCHONK_DRAM_RESERVE_GIB"] = "0.5"
    ok &= kb.reserve_bytes() == int(0.5 * G)
    del os.environ["NEMOCHONK_DRAM_RESERVE_GIB"]
    # startup check
    print("RES " + kb.check_reserve(int(1.26 * G), 8208, BLOCK_BYTES))
    try:
        kb.check_reserve(int(0.9 * G), 8208, BLOCK_BYTES)
        ok = False
    except RuntimeError as e:
        print(f"RES below reserve raises: {str(e)[:120]}...")
    # check modes (NEMOCHONK_RESERVE_CHECK): not strict -> logs BELOW RESERVE instead of raising; served_mem 60abb7a
    # after the decode traces: 1.061 GiB free vs the 1.2 reserve
    ok &= kb.check_mode() == "early"
    m = kb.check_reserve(int(1.061 * G), 8208, BLOCK_BYTES, stage="decode build, snapshot pool and decode traces",
                         strict=False)
    print("RES " + m)
    ok &= "BELOW RESERVE" in m and "decode traces" in m
    ok &= "BELOW" not in kb.check_reserve(int(1.26 * G), 8208, BLOCK_BYTES, strict=False)
    os.environ["NEMOCHONK_RESERVE_CHECK"] = "late"
    ok &= kb.check_mode() == "late"
    os.environ["NEMOCHONK_RESERVE_CHECK"] = "bogus"
    try:
        kb.check_mode()
        ok = False
    except ValueError:
        pass
    del os.environ["NEMOCHONK_RESERVE_CHECK"]
    print(f"RES kv_budget {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
