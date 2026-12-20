"""Release speed table, decode: ms/step and DRAM utilization (tools/roofline.py) at B=1 and B=16 for each context,
generator as served (NemoGenerator at max_seq NEMO_MAX_SEQ, default 1048576; decode buckets 1,16; every default of
HEAD; traces captured; KV pool NEMO_KV_BLOCKS, default 8208 as served).
Per context L (NEMO_DS_CTX, default 4096,32768,1048576):
  B=1   row 0 prefilled to L (random ids, 8192-token chunks as served; capped at max_seq - 256 for the steps), then
        bucket 1's trace replayed NEMO_REPS (default 50) times (positions advance on device): ms/step.
  B=16  all 16 rows prefilled to L each, bucket 16 replayed: ms/step. Where 16 x L does not fit the KV pool, the
        largest per-row context that does (pool blocks // 16), with the reason printed.
The B=1 prefill at the largest context is timed (per chunk, synchronized, decode residents in L1 as served) and
printed with its FPU utilization: the 1M prefill number (tests/bench_prefill does 128 .. 32768 and the breakdown).
python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.decode_speed"""
import os
import subprocess
import sys
import time

import torch

os.environ.setdefault("NEMOCHONK_DECODE_BUCKETS", "1,16")

import ttnn  # noqa: E402

from ..tt.common import close_mesh, dram_free_bytes, heartbeat, open_mesh  # noqa: E402
from ..tt.generator import NemoGenerator  # noqa: E402

BS = 128
ROOF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "roofline.py")


def roof(*args):
    out = subprocess.run([sys.executable, ROOF, *map(str, args)], capture_output=True, text=True).stdout.strip()
    return out.split("\n")[-1].strip()


def main():
    max_seq = int(os.environ.get("NEMO_MAX_SEQ", "1048576"))
    nb = int(os.environ.get("NEMO_KV_BLOCKS", "8208"))
    ctxs = [int(x) for x in os.environ.get("NEMO_DS_CTX", "4096,32768,1048576").split(",")]
    N = int(os.environ.get("NEMO_REPS", "50"))
    B = 16
    gen = torch.Generator().manual_seed(0)
    mesh = open_mesh()
    try:
        with heartbeat("generator"):
            t = time.time()
            g = NemoGenerator(mesh, max_batch=B, max_seq_len=max_seq)
            g.allocate_caches(nb)
            g.prepare_traces()
        print(f"RES build: max_seq {max_seq}, buckets {g.buckets}, KV blocks {nb}, "
              f"{[(b, st.mqa_choice) for b, st in g.steps.items()]}, DRAM free/chip "
              f"{dram_free_bytes(mesh) / 2**30:.2f} GiB ({time.time() - t:.0f} s)", flush=True)
        table = torch.zeros(B, g.W, dtype=torch.int32)
        state = {"len": [0] * B, "tok": [0] * B}

        def layout(lens):
            """Each row its own block range sized for its context + the timed steps."""
            per = [-(-(n + N + 16) // BS) for n in lens]
            assert sum(per) <= nb, (per, nb)
            table.zero_()
            base = 0
            for r, p in enumerate(per):
                table[r, :p] = torch.arange(base, base + p, dtype=torch.int32)
                base += p

        def prefill(r, n, timed=False):
            ids = torch.randint(1000, 100000, (n,), generator=gen)
            ts = []
            h = None
            for s in range(0, n, 8192):
                e = min(n, s + 8192)
                t0 = time.time()
                h = g.model.prefill_row(ids[:e], s, r, table[r], want_hidden=e == n)
                if timed:
                    ttnn.synchronize_device(mesh)
                    ts.append(time.time() - t0)
            state["tok"][r] = int(g.model.logits_host(h).argmax())
            state["len"][r] = n
            g._eager_since_capture = True  # eager prefill after the capture: traces re-checked (as g.prefill)
            return ts

        def time_bucket(b):
            pos = torch.tensor([state["len"][r] if r < b else -1 for r in range(B)], dtype=torch.int32)
            g.refresh_inputs(torch.tensor(state["tok"], dtype=torch.int32), pos, table)
            assert g.bucket == b, (g.bucket, b)
            g.forward_decode()
            ttnn.synchronize_device(mesh)
            t0 = time.time()
            for _ in range(N):
                g.forward_decode()
            ttnn.synchronize_device(mesh)
            for r in range(b):  # positions advanced on device: N + 1 steps
                state["len"][r] += N + 1
            return (time.time() - t0) / N * 1000

        for L in ctxs:
            # B=1
            L1 = min(L, max_seq - 256)
            layout([L1] + [0] * (B - 1))
            with heartbeat(f"prefill B=1 {L1}"):
                t0 = time.time()
                ts = prefill(0, L1, timed=L == max(ctxs))
                dt = time.time() - t0
            if ts:
                tot = sum(ts)
                print(f"RES prefill L={L1} (as served, decode residents in L1, one pass): {tot:.1f} s "
                      f"({L1 / tot:.0f} tok/s); chunks min {min(ts):.3f} median {sorted(ts)[len(ts) // 2]:.3f} max "
                      f"{max(ts):.3f} s, first {[round(x, 3) for x in ts[:3]]} last {[round(x, 3) for x in ts[-3:]]} "
                      f"| {roof('prefill', '--len', L1, '--s', round(tot, 3))}", flush=True)
            ms = time_bucket(1)
            note = "" if L1 == L else f" (L capped at max_seq - 256 = {L1} for the timed steps)"
            print(f"RES decode B=1 ctx {L1}: {ms:.3f} ms/step ({1000 / ms:.1f} tok/s/user){note} | "
                  f"{roof('decode', '--batch', 1, '--ctx', L1, '--ms', round(ms, 3))} (prefill {dt:.0f} s)", flush=True)
            # B=16
            cap = (nb // B) * BS - (N + 16 + BS)
            L16 = min(L, cap)
            layout([L16] * B)
            with heartbeat(f"prefill B=16 {L16}"):
                t0 = time.time()
                for r in range(B):
                    prefill(r, L16)
                dt = time.time() - t0
            ms = time_bucket(B)
            note = "" if L16 == L else (f" (largest that fits: 16 x {L} tokens need {B * -(-L // BS)} KV blocks, the "
                                        f"served pool holds {nb}; {L16} per row)")
            print(f"RES decode B=16 ctx {L16}: {ms:.3f} ms/step ({1000 / ms:.1f} tok/s/user, {B * 1000 / ms:.0f} "
                  f"tok/s total){note} | {roof('decode', '--batch', B, '--ctx', L16, '--ms', round(ms, 3))} "
                  f"(prefill {dt:.0f} s)", flush=True)
        print("RES stats", {k: v for k, v in g.stats.items() if k.startswith(("decode", "trace"))}, flush=True)
        print("RESULT PASS", flush=True)
    finally:
        close_mesh(mesh)
    return 0


if __name__ == "__main__":
    sys.exit(main())
