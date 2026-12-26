# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""A long prompt through the served device model (tt/backend.py) in calls of 2048 tokens, as tt/generator_vllm.py makes them: page table entries
of the call, DeviceBackend.prefill with want "none", the snapshots behind 16,384 and 32,768, then the last token with want "logits".

  python -u tests/test_p_calls.py runs [test_p_prompt's cases]     (tools/djob.sh)     runs: wait,queue,...

wait: the boards are idle before the next call, as before d6e94a00952. queue: the next call prepares its rows and is queued while the chunk
before still runs. Every run starts from the same garbage in the whole state. The logits and every word of the state behind it (latents,
pooled keys, open groups, all rings; both snapshots, put into the rings of slots 1 and 2) must be those of the first run."""
import os, sys, time, zlib
import numpy as np, ttnn
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
from models.autoports.tencent_hy4_1_flash.tests.test_p_prompt import one
from models.autoports.tencent_hy4_1_flash.tests.test_p_repeat import NAMES, State
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
from models.autoports.tencent_hy4_1_flash.tt.backend_api import PAD_ID

N, C, SNAPSHOT_EVERY = 32769, 2048, 16384


def main(runs, cases):
    os.environ["HY41_POOL_TOKENS"] = "65536"  # small: the whole state is read back
    os.environ.setdefault("HY41_BAIL", "300000000")
    ids, bad = np.r_[[PAD_ID, PAD_ID], np.asarray(Golden("long32k").tokens[:N])].astype(np.int32), []  # ids[i + 2]: position i
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 65536, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        st, ref = State(m, b.u.d), None
        print("RES loaded", flush=True)

        def prompt(wait):
            """-> seconds until the logits are here, ms from call to call, ms inside the calls, logits"""
            ends, inside, t0 = [], [], time.perf_counter()
            for at in range(0, N, C):
                end = min(at + C, N)
                b.write_pages(0, at // 256, np.arange(at // 256, -(-end // 256)) + 1)
                t1 = time.perf_counter()
                out = b.prefill(0, ids[at : end + 2], at, end, "none" if end < N else "logits", None)
                if end < N and (end % SNAPSHOT_EVERY == 0 or end == (N - 1) // 256 * 256):
                    b.snapshot_save(0, end, end // SNAPSHOT_EVERY - 1)
                if wait:
                    ttnn.synchronize_device(m)
                ends.append(time.perf_counter())
                inside.append((ends[-1] - t1) * 1e3)
            return ends[-1] - t0, np.diff([t0, *ends]) * 1e3, inside, np.asarray(out).copy()

        for i, how in enumerate(runs):
            b.write_pages(0, 0, np.zeros(plan.max_len // plan.kv_block, np.int64))
            st.junk(0)
            s, each, inside, logits = prompt(how == "wait")
            for e in (0, 1):
                b.snapshot_load(e, e + 1, 0)
            state = st.read()
            ref = ref or (logits, state)
            diff = [int((x != y).sum()) for x, y in zip(ref[1], state)]
            same = np.array_equal(ref[0], logits)
            if any(diff) or not same or not np.isfinite(logits).all():
                bad.append((i, how))
            sums = " ".join(f"{zlib.crc32(np.ascontiguousarray(x)):08x}" for x in state)
            print(f"RES SUMMARY run {i}, {how}: {N} tokens in {s:.3f} s; from call to call {[round(float(v), 1) for v in each]} ms; logits {zlib.crc32(logits.tobytes()):08x} {'equal' if same else 'DIFFERENT'}, "
                  f"state {sums}, words that differ {dict(zip(NAMES, diff))}", flush=True)  # fmt: skip
        for text, k, more in cases:
            bad += [(text, k, w) for w in one(m, b.u, b.pre, Golden(text), text, k, more, b.pre.sizes)]
        b.close()
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0].split(","), [(t, int(n), int(k)) for t, n, k in (c.split(":") for c in a[1].split(","))] if len(a) > 1 else [])
