"""KV pool sizing for the served path (no ttnn import: host-checkable; tests/test_kv_budget.py).

vLLM sizes the pool in the TT worker's init_device, BEFORE the model loads (plugin worker._init_kv_pool ->
get_max_tokens_all_users), so the free DRAM after weights + decode build is a measured constant here; the adapter
checks the real number once everything is allocated (check_reserve) and fails startup if the reserve does not fit.

  pool blocks = (FREE_AFTER_BUILD - snapshot pool - RESERVE) / bytes per block per chip,
                clamped to >= the max-context floor ceil(max_model_len / block) + max_num_seqs
  (the plugin adds max_num_seqs output-reservation blocks to what get_max_tokens_all_users returns; the floor is
  one request at max_model_len plus those).

RESERVE (NEMOCHONK_DRAM_RESERVE_GIB): DRAM per chip kept free for prefill activations (the shape-stable MQA path's
[R, Lb] temporaries and its K/V/indexer-key gather, ~3.3 KB per key) and warm-up leftovers. 1.2 GiB until
served_mem measures the worst peak (lead, 2026-12-19).
FREE_AFTER_BUILD (NEMOCHONK_DRAM_FREE_AFTER_BUILD_GIB): free DRAM per chip (min(free, largest block) x banks) after
weights + GDP state + both decode buckets with a ~300-block pool: 4.10 GiB measured (rc_decode3, test_decode_buckets,
5cf97df); the 300 blocks it held (~0.09 GiB) make it conservative."""
import math
import os

GIB = 2**30
RESERVE_GIB = 1.2
FREE_AFTER_BUILD_GIB = 4.10


def reserve_bytes() -> int:
    return int(float(os.environ.get("NEMOCHONK_DRAM_RESERVE_GIB", RESERVE_GIB)) * GIB)


def free_after_build_bytes() -> int:
    return int(float(os.environ.get("NEMOCHONK_DRAM_FREE_AFTER_BUILD_GIB", FREE_AFTER_BUILD_GIB)) * GIB)


def floor_blocks(max_model_len: int, block: int, max_num_seqs: int) -> int:
    return math.ceil(max_model_len / block) + max_num_seqs


def pool_blocks(max_model_len: int, block: int, max_num_seqs: int, block_bytes: int, snapshot_bytes: int,
                free_after_build: int | None = None, reserve: int | None = None) -> tuple[int, dict]:
    """-> (total pool blocks incl. the plugin's output reservation, details)."""
    free_after_build = free_after_build_bytes() if free_after_build is None else free_after_build
    reserve = reserve_bytes() if reserve is None else reserve
    fit = (free_after_build - snapshot_bytes - reserve) // block_bytes
    fl = floor_blocks(max_model_len, block, max_num_seqs)
    n = max(int(fit), fl)
    return n, {"fit_blocks": int(fit), "floor_blocks": fl, "clamped": fit < fl, "block_bytes": block_bytes,
               "snapshot_bytes": snapshot_bytes, "free_after_build": free_after_build, "reserve": reserve,
               "pool_bytes": n * block_bytes,
               "predicted_free": free_after_build - snapshot_bytes - n * block_bytes}


def tokens_for_plugin(n_blocks: int, block: int, max_num_seqs: int) -> int:
    """What get_max_tokens_all_users returns so the plugin's ceil(tokens / block) + max_num_seqs == n_blocks."""
    return (n_blocks - max_num_seqs) * block


def check_mode() -> str:
    """NEMOCHONK_RESERVE_CHECK: "early" (default) raises at allocate_kv_cache (KV pool + decode build + snapshot pool,
    BEFORE the decode traces) and only logs after the warm-up decode traces; "late" logs early and raises after the
    traces, i.e. against the free DRAM the server really runs with (served_mem 60abb7a: 2.880 GiB early, 1.061 after
    the traces' 1.492 GiB)."""
    m = os.environ.get("NEMOCHONK_RESERVE_CHECK", "early")
    if m not in ("early", "late"):
        raise ValueError(f"NEMOCHONK_RESERVE_CHECK={m!r}: early or late")
    return m


def check_reserve(free_bytes: int, n_blocks: int, block_bytes: int, reserve: int | None = None,
                  stage: str = "decode build and snapshot pool", strict: bool = True) -> str:
    """After the KV pool, decode build and snapshot pool (stage) [and the decode traces]: raise (strict) if less than
    the reserve is left free; else return the accounting line (marked BELOW RESERVE when not strict)."""
    reserve = reserve_bytes() if reserve is None else reserve
    msg = (f"DRAM free per chip after KV pool ({n_blocks} blocks x {block_bytes / 2**10:.0f} KB = "
           f"{n_blocks * block_bytes / GIB:.3f} GiB), {stage}: {free_bytes / GIB:.3f} GiB "
           f"(min(free, largest block) x banks); reserve for prefill activations {reserve / GIB:.3f} GiB")
    if free_bytes < reserve:
        if not strict:
            return msg + f" -- BELOW RESERVE (log only; NEMOCHONK_RESERVE_CHECK={check_mode()})"
        raise RuntimeError(
            "NemoChonk KV pool does not fit: " + msg + ". Lower --max-model-len (the pool floor is one request at "
            "max_model_len), NEMOCHONK_SNAPSHOTS (GDP prefix snapshots), or NEMOCHONK_DRAM_RESERVE_GIB (only with a "
            "measured prefill peak: serving/served_mem.sh); NEMOCHONK_DRAM_FREE_AFTER_BUILD_GIB if the build grew.")
    return msg
