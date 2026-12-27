# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Prefill's table for REPORT.md: seconds at each prompt length on the build as served, one user, idle boards.

  python -u tests/test_p_table.py [n:rounds,..]     (tools/djob.sh)     default 128:20,4096:5,32768:3,131072:2,1048576:1
  python tools/prefill_gap.py LOG                   host: the gap part by part, from a log that holds this test and two profiles (test_p_time chain)

Real text: the first n tokens of long1m. Every prompt goes through tt/backend.py as the server sends it: calls of 2,048 tokens, page writes, a snapshot
every 16,384 tokens and at the last block's edge; pool, slots, programs and trace room as served. "Prefill" is the time from the first call until the boards
have done the chunks of all tokens but the last; "first token" is with the last token's step through decode. Not in it: HTTP, vLLM, tokenizer.
A round before the first is not counted, except at a million tokens. Fails if a variable of ours is set, if a round's first token differs or is
none of the vocabulary, or if a token but the last went through decode."""
import os, sys, time

import numpy as np

C, EVERY, TEXT = 2048, 16384, "/home/ttuser/bringup-hy41-opus56/work/own/long1m.npz"


def main(cases):
    mine = [k for k in os.environ if k.startswith(("HY41_", "P_"))]
    assert not mine, f"the build as served has no variables: {mine}"
    import ttnn
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID

    ids, bad = np.r_[[PAD_ID, PAD_ID], np.load(TEXT)["body"]].astype(np.int32), []  # ids[i + 2]: position i
    t0 = time.time()
    with mesh("FABRIC_1D_RING", trace=50_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 20, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        print(f"RES loaded in {time.time() - t0:.0f} s; pool {plan.pool_tokens} tokens, {plan.slots} slots, chunk sizes {b.pre.sizes}", flush=True)
        blocks = np.random.default_rng(7).permutation(np.arange(1, plan.pool_tokens // plan.kv_block)).astype(np.int64)

        def prompt(n):
            """-> seconds until the chunks are done, until the first token is here, the token, when each call returned"""
            b.write_pages(0, 0, np.zeros(plan.max_len // plan.kv_block, np.int64))
            ttnn.synchronize_device(m)
            snap, ends, ops, t = 0, [], b.counts.get("prefill_tokens", 0), time.perf_counter()
            for at in range(0, n - 1, C):
                end = min(at + C, n - 1)
                b.write_pages(0, at // 256, blocks[at // 256 : end // 256 + 1])  # the last token's block, too
                b.prefill(0, ids[at : end + 2], at, end, "none", None)
                if end and (end % EVERY == 0 or end // 256 * 256 == (n - 1) // 256 * 256 > 0):
                    b.snapshot_save(0, end // 256 * 256, snap % plan.snapshots)
                    snap += 1
                ends.append(time.perf_counter() - t)
            ttnn.synchronize_device(m)
            chunks = time.perf_counter() - t
            token = b.prefill(0, ids[n - 1 : n + 2], n - 1, n, "token", GREEDY)
            first = time.perf_counter() - t
            if b.counts["prefill_tokens"] - ops != n - 1 or b.counts.get("prefill_tokens_by_decode"):
                bad.append((n, "tokens through decode"))
            return chunks, first, int(token), ends

        for n, rounds in cases:
            warm = n < 1 << 20
            got = [prompt(n) for _ in range(rounds + warm)]
            if len({g[2] for g in got}) != 1 or not 0 <= got[0][2] < plan.vocab:
                bad.append((n, "first token", [g[2] for g in got]))
            c, f = (np.array([g[i] for g in got[warm:]]) for i in (0, 1))
            print(f"RES TABLE {n} tokens: prefill {c.mean():.4f} s ({c.min():.4f} to {c.max():.4f}), first token {f.mean():.4f} s ({f.min():.4f} to {f.max():.4f}), {rounds} rounds; token {got[0][2]}", flush=True)
            e = np.array(got[-1][3])
            if len(e) >= 16:  # a call returns when the chunk of the call before it is done
                edges = [k for k in (0, 2, 4, 8, 16, 32, 64, 128, 256) if k < len(e) - 1] + [len(e) - 1]
                print("RES   ms a chunk, from token: " + ", ".join(f"{a * C}: {(e[z] - e[a]) / (z - a) * 1e3:.1f}" for a, z in zip(edges, edges[1:])), flush=True)
        b.close()
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    main([tuple(map(int, c.split(":"))) for c in (sys.argv[1] if len(sys.argv) > 1 else "128:20,4096:5,32768:3,131072:2,1048576:1").split(",")])
