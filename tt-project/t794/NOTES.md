# t794: Sol at 10 s, two runs of one seed differ

Times are PST (2026-11-27).

## State (01:45 PST)

- Fix and CPU test: commit a182fbb4a6a5 on `ttp/t794-sol-at-10-s-two-runs-of-one-seed-differ-` (base f5a3c0431f34).
  `SolPrepass._gather(..., barrier=True)` for the K gather: it waits on a ring barrier before any chip sends.
  Not yet proven on a device.
- Device run submitted to exabox: run `t794-cause-1127T093130`, node bh-glx-120-a07u08.
  Build job 240124 (CPU only, new tree `t794`), then the device job, up to 3 parts of 10 min (`--repeat 3`).
  Job count: 1 build job (no device) + at most 3 device jobs = at most 30 box-minutes. One job of the 4 is kept back.
- Nothing ran on blx04 for this task. blx04 is free again since 01:27 PST (order o126); it is the fallback, see below.

## Next step

1. `tt-project/exabox/submit.sh status t794-cause-1127T093130` (exit 0 once the run ended).
2. `tt-project/exabox/submit.sh fetch t794-cause-1127T093130`; results in
   `/home/smarton/fasth3/data/exabox/t794-cause-1127T093130/t794/`: `result-<job>.json`, `hashes-<job>.json`,
   `progress.json`, `href.json`; logs `h3-<job>.log` one level up.
3. Read it with the table below, fill the cells, write result.json.

## Suspected cause (from the static read)

The K gather of block L+1 had no barrier and takes a fresh output buffer. The allocator can place it where
block L's mask or pooled K/V were (freed right after the sparse op was queued). A chip that finished the sparse op
of block L early then writes its K slice into that buffer on a slower chip, whose sparse op of block L is still
reading it. The SP ring is only held together by the K/V gathers, so the lead is per block: at 243 frames the sparse
op takes about 17 ms on the slowest chip against about 9.5 ms for the rest of a block, at 158 frames about 9 ms, so
6 s clips repeat and 10 s clips do not.

Ruled out by reading: stale or unwritten rows in the pool outputs and the mask, stale moment tiles, top-k or
address-order ties (the route is a threshold compare), a host cache keyed without the length, cross-chip effects
inside the route. CPU (`cpu_repeat.py`, 243-frame shapes, two processes): the host side of the pre-pass repeats
bit for bit.

## The device plan (driver `test_t794_drive.py`, job script `h3-794.sh`)

Default plan, in order, one seed, 9 steps, 1344x768:
`sync,plain,fix,plain,fix,fix,synchash,hash,sync@158,fix@158,fix@158,plain@158,hash,dense,dense`

- `sync`: device sync before every pre-pass call, K gather without barrier: the base code with no chip ahead. The
  reference. Each job part starts with one if it has none.
- `plain`: base code (no barrier). `fix`: the tree's code. `synchash`/`hash`: crc32 per chip of q_bar, kc_local,
  vc_local, mask, pooled_k, pooled_v for forwards 1-3 (SP ring of TP rank 0), reference and compared run.
- `dense`: Sol off, twice (is dense repeatable at 243: not in any existing log).

How to read it:

| Result | Meaning |
|---|---|
| `sync` md5 equal across job parts | the reference repeats; the difference comes from chips running ahead |
| `sync` md5 differ | not (only) a cross-chip race: look at `hash` first difference; cause still open |
| `plain` differs from `sync` and from each other | the difference reproduces on this node |
| `plain` equals `sync` every time | it does not reproduce on exabox: run the same driver on blx04 (one job) |
| `fix` equals `sync` (3 of 3) at 243, and at 158 | fix holds: cells fix-243-md5 and fix-158-md5 |
| `fix` differs | try `kv` (barrier on K and V) in the job kept back: `--env T794_PLAN=sync,kv,kv,kv` |
| `hash` first difference: pool outputs on a few chips at call c, call c-1 equal | the sparse op of block c-1 read a buffer being overwritten on those chips (the suspected cause) |
| `hash` first difference: only pooled_k / pooled_v | the gather itself |
| `hash` first difference: only mask | the route |

`hashes-<job>.json` `addr` rows: [K gather out, V gather out, mask, pooled K, pooled V] buffer addresses per call:
the K gather output of call c+1 sitting at an address of call c's mask or pooled K/V is the reuse the cause needs.

Per-step cost of the fix: `denoise breakdown` lines of `plain` against `fix` in the same job part (same node).
Expected about 3 ms per step (50 K gathers, about 60 us each).

## Orders

- o123 / o126 (blx04 users first, then free again): no job of this task went to blx04; device work is on exabox.
- o124 point 2: one batched plan (one model load per job part, all arms and both lengths), weights already
  converted on the node by t778, no tau arms. Point 1 (the 1.4 s outside the steps) is not this task.

## 01:50 PST

- Branch head is now 9142aca30618 (docstring wording only, on top of a182fbb4a6a5, which is what the exabox tree
  runs). CPU test at the head: 1 passed; with base f5a3c0431f34's sol_prepass.py: 1 failed.
- `ttp checks` on 9142aca30618: rc 1 at harness/checks/ltx-unit-tests.sh, 7 failed / 175 passed / 2 skipped, all 7 in
  models/tt_dit/tests/unit/test_ltx_dit_trace_reload.py ('Pipe' object has no attribute 'ccl_manager'). Same on the
  base (runs 3004 and 3007 of other tasks); LTX tests, not touched (LTX work is stopped).
- Ponytail review (opus, fresh context): no block findings, 3 nits on the test, left as they are.
- The driver in the exabox run folder was replaced once before the device job started (address reads guarded);
  it equals the committed tt-project/t794/test_t794_drive.py (md5 5aff22ce831d2051fba20c55dbfb297f).
