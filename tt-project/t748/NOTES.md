# t748: 10Eros H3 phase 2 (o80): ring attention split and VAE decode, go/no-go per lever

Status: in progress (started 2026-11-21 00:31 PST). No code lands from this task (notes and
measurements only).

## Starting point (existing data, nothing new measured yet)

- Steady t2v clip at HiFi2 (#697 job 702): 11.19 s; steps 2.25 s; VAE 1.37 s wall (1.23 s device).
- LoFi ring matmuls (#707, now default on f4651b30096): step 2261 -> 1902 ms, clip 11.15 -> 9.69 s.
- Ring SDPA at HiFi2: 30.5 ms per call, 50 calls per step, 1.52 s per step (68%).
  LoFi saved 359 ms per step = 7.2 ms per call, so a LoFi call is about 23.3 ms
  (derived from step times, not measured per op), 1.165 s per step, 4.66 s per clip.
- Work per call per chip: 14 heads x 9216 local tokens x 73,728 ring tokens x 128 x 2
  (QK and PV) = 2.44 TMAC. About 80 TMAC/s at HiFi2 and 104 TMAC/s at LoFi.

## Open question

How the per-call time splits between matmul compute, softmax and K/V ring transfer wait.
The ops CSV has only spans per RISC, so it cannot answer this.

## Plan

1. Read the ring SDPA kernels to name the wait points (done below as it lands).
2. If needed, one or two blx06 broker jobs: the single-op ring SDPA harness at the 10Eros
   shape with LoFi, with device zones that separate wait from compute. Own worktree only.
3. Size VAE levers from job 702's profile.
4. Ranked lever list with go/no-go.
