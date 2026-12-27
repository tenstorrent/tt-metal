# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The verify pass and the one-user program on text that the model did not write, both against fp32: repository files in own_131k's prompt, 3456 positions
behind 28,672 and behind 126,976 tokens. There fp32 is often sure of a token that the devices do not see (REPORT.md), so that a difference between the
two programs shows. Both start from the same prefill and read the same tokens; the pass takes 4 and 5 rows in turns.

  python tests/test_spec_read.py DIR     (tools/djob.sh, HY41_SPEC=3)

To DIR/files_<P>.npz: pos; pass, one [6, n] as tests/spec_sure.py probs gives them. tests/spec_sure.py read=DIR judges; here only: all logits finite, no wait gave up."""
import os, sys, time

import numpy as np
import torch

FORKS, N, V = (28672, 126976), 3456, 120832


def main(to):
    import ttnn
    from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
    from models.autoports.tencent_hy4_1_flash.ref.hy_ref import SNAP, HyRef
    from models.autoports.tencent_hy4_1_flash.tests.spec_sure import probs
    from models.autoports.tencent_hy4_1_flash.tests.test_spec_long import passes
    from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
    from models.autoports.tencent_hy4_1_flash.tt.backend import DeviceBackend
    from models.autoports.tencent_hy4_1_flash.tt.backend_api import GREEDY, PAD_ID

    torch.set_num_threads(4)
    os.makedirs(to, exist_ok=True)
    g = Golden("own_131k")
    tok, w, h, bad = np.r_[[PAD_ID, PAD_ID], np.asarray(g.tokens)].astype(np.int32), HyRef().w("lm_head.weight").float(), g.final_hidden(), []
    assert not g.model_mask[FORKS[-1] + N], "all of it read, not written"
    os.environ.setdefault("HY41_SIXTEEN", "0")
    os.environ["HY41_POOL_TOKENS"] = str(1 << 18)
    with mesh("FABRIC_1D_RING", trace=300_000_000) as m:
        plan = DeviceBackend.plan(None, 4, 1 << 18, 16)
        b = DeviceBackend(m, SNAP, None, plan)
        b.allocate(plan.pool_tokens // plan.kv_block)
        b.warmup(False), b.warmup(True)
        t0, u, table, free, at = time.time(), b.u, np.arange(1, 1 + FORKS[-1] // 256), 1 + FORKS[-1] // 256, 0
        b.write_pages(0, 0, np.r_[table, 0])
        for P in FORKS:
            while at < P:
                e = min(P, at + 2048)
                b.prefill(0, tok[at : e + 2], at, e, "none", None)
                at = e
            b.snapshot_save(0, P, 1)
            own = np.arange(free, free + N // 256 + 1)
            free += len(own)
            b.write_pages(1, 0, np.r_[table[: P // 256], own, 0])
            print(f"RES {P} tokens read, {time.time() - t0:.0f} s", flush=True)
            x = np.full((2, N, V), np.nan, np.float32)
            b.snapshot_load(1, 1, P)
            passes(b.verify, [int(t) for t in tok[: P + N + 2]], P, P + N, 1, range(P, P + N), lambda p, z: x[0].__setitem__(p - P, z))
            k = b.verify.d.stuck(b.verify.d.read())  # each program's counters while its own image is loaded
            print(f"RES waits of the pass that gave up: {k[:4]}", flush=True)
            b.snapshot_load(1, 1, P)
            for i in range(N):
                u.force([int(t) for t in tok[P + i : P + i + 3]], P + i, 1, GREEDY)
                u.step()
                ttnn.synchronize_device(m)
                x[1, i] = u.d.read_logits().reshape(-1)[:V]
            bad += [bool(k), u.d.stuck_report()]
            print(f"RES {P}: {N} positions by both programs, {time.time() - t0:.0f} s", flush=True)
            ref = torch.nn.functional.linear(h[P : P + N].float(), w).numpy()
            a, o = (probs(ref, y) for y in x)
            bad.append(not np.isfinite(x).all())
            np.savez(f"{to}/files_{P}.npz", pos=np.arange(P, P + N), one=o, **{"pass": a})
            for who, y in (("pass", a), ("one-user program", o)):
                print(f"RES behind {P}, fp32 || {who}: KL {y[4].mean():.4f}, median {np.median(y[4]):.4f}, top-1 {100 * y[5].mean():.2f}; of {(y[0] > 0.9).sum()} sure tokens {((y[0] > 0.9) & (y[1] < 0.5)).sum()} below 0.5", flush=True)
        print(f"RES {'FAIL' if any(bad) else 'done'}; {time.time() - t0:.0f} s", flush=True)
        b.close()
    sys.exit(any(bad))


if __name__ == "__main__":
    main(sys.argv[1])
