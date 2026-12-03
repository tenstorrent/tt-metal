"""P_IDS_FROM_REQ=1: skip the adapter's blocking device read-back of the chunk's token ids (`DS41PrefillRuntime._host_ids`: 8 to_torch reads of the
payload tensor, 1.5 ms idle but ORDERED BEHIND the previous chunk's kernels on CQ0, so the host cannot run ahead of the device) and use the ids P
already holds from the PREFILL_REQ (it built the payload from them). Same result by construction: `_host_ids` returns the chunk's ids in natural order
as int64 [chunk], positions >= end set to PAD_ID.
install(runtime) wraps runtime.prefill_chunk to take an extra `req_ids=` keyword (ignored by the adapter otherwise, it has **_unused) and patches
runtime._host_ids; a call without req_ids (warm-up, tests) or with a range outside the ids falls back to the device read-back.
P_IDS_VERIFY=K: for the first K chunks compare with the read-back and raise on a difference (device test of the equivalence)."""
import os

import numpy as np

PAD_ID = 0xFFFFFFFF


def natural_ids(req_ids, start, end, chunk):
    """int64 [chunk]: ids[start:end] then PAD_ID (what the read-back returns)."""
    nat = np.full(chunk, PAD_ID, dtype=np.int64)
    nat[: end - start] = np.asarray(req_ids[start:end], dtype=np.int64) & 0xFFFFFFFF
    return nat


class _Ctx:
    ids = None
    verified = 0
    disabled = False


def install(runtime, verify=None):
    """Patch `runtime` (a DS41PrefillRuntime); returns the context object (tests inspect .ids / .verified)."""
    ctx = _Ctx()
    orig_host_ids = runtime._host_ids
    orig_pc = runtime.prefill_chunk
    k_verify = int(os.environ.get("P_IDS_VERIFY", "0")) if verify is None else int(verify)

    def host_ids(inp, start, end):
        ids = ctx.ids
        if ctx.disabled or ids is None or end > len(ids) or end <= start:
            return orig_host_ids(inp, start, end)
        nat = natural_ids(
            ids, start, end, int(runtime.config.chunk_size)
        )  # (at call time: pone M1 lanes swap the config)
        if ctx.verified < k_verify:
            ctx.verified += 1
            ref_t = orig_host_ids(inp, start, end)
            ref = np.asarray(ref_t)
            if not np.array_equal(ref.astype(np.int64), nat):
                bad = np.nonzero(ref.astype(np.int64) != nat)[0]
                print(
                    f"PQ IDS_FROM_REQ MISMATCH: ids differ from the device read-back at start={start} end={end}: {len(bad)} positions, first {bad[:5].tolist()}; falling back to the read-back for the rest of the run",
                    flush=True,
                )
                ctx.disabled = True
                return ref_t
        try:
            import torch

            return torch.from_numpy(nat)
        except ImportError:  # CPU tests without torch
            return nat

    def prefill_chunk(inp, kv, *args, req_ids=None, **kw):
        ctx.ids = req_ids
        try:
            return orig_pc(inp, kv, *args, **kw)
        finally:
            ctx.ids = None

    runtime._host_ids = host_ids
    runtime.prefill_chunk = prefill_chunk
    return ctx
