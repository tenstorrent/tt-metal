# t926 design: balance planning per head on the head's own cores

Written 2026-11-27 about 21:10 PST, before any code. Numbers are ms a call at the 10 s shape (150 Q blocks, 14 heads,
110 SDPA cores a chip, Sol mask of step 5 layer 24), from task 891's marks and task 912's K/Q wait split.

## Today

One balance kernel a chip (a gather-worker core) reads all 110 cores' costs, exchanges chip loads, places swaps, then
runs `plan_unit_tables` for all 14 heads one after another (0.72 ms) and writes the 110 unit tables. SDPA cores wait
for their table: released at 1.12 ms mean (1.19-1.22 on 28 chips, 0.44 on the 4 chips that leave by the fixed-split
exit). The K stream of a core starts only after its table.

## Change

- A head's movable units live on the 8-9 cores whose fixed range starts in that head (a "group"; the group's first
  core is its planner). Units of the next head that sit on the group's last core stay pinned there, so groups do not
  touch each other and all 14 plan at the same time.
- The planner is the **writer kernel (BRISC) of the group's first core**: it only waits for its table today. The
  reader (the hot kernel, and the one task 905 edits) is not changed.
- The balance core keeps the cost read, the chip-load exchange, the swap placement and the partner page. In place of
  planning it pushes each group's cost words (import flag in bit 15) to the planner's `cb_balance` page (page grows
  from 64 words to 64 + bins x (max_q + 1) words, about 0.75 KB at 10 s) and raises a new semaphore there.
- The planner sorts, deals and improves with the same `deal`/`improve` code, writes its own table, NoC-writes the
  other cores' tables and raises their table semaphores.
- The fixed-split exit and the "planned is no better" fallback become per group, on the planner. The exit slack is the
  A/B knob (today 5; arms 3, 5, 10 and off).
- Tables differ from today's where a head's units could move to a core shared with the next head (the last core now
  pins the next head's units instead of sweeping twice). The op output must stay bit-identical (the tables only say
  which core computes a Q block); the same-output test checks that.

## Expected

- Planning: 0.72 ms serial on one core becomes about 0.05-0.06 ms a group in parallel, plus one NoC hop for the cost
  slice and one for the tables. Tables out at about 0.45-0.50 ms on every chip instead of 1.12-1.22 ms.
- What that buys is bounded by the K/V side: first remote K/V pieces land at 2.23-2.28 ms and ring iteration 1 starts
  at 2.98-3.00 ms today. Estimate **0.5-0.7 ms a call, 0.18-0.25 s a 10 s clip** (350 sparse calls). Against task
  912's split it goes at the 0.25 ms "first step of a ring iteration" part and the release time itself, not at the
  0.77 ms lock-step part.
- The 0.77 ms lock-step wait is what the exit threshold can move: on the 4 early-exit chips (17, 21, 25, 29) it is
  1.48 ms against 0.62-0.79 ms on planned chips, and those chips are the slowest by about 0.25 ms (10.13 against
  9.88-10.0 ms of release + math + K/Q wait + pop). Hypothesis: the fixed split keeps neighbouring Q rows on one core,
  their costs move together on each K/V piece, so a head's cores are uneven piece by piece. With planning this cheap,
  the exit saves under 0.06 ms and costs 0.86 ms of wait: expect **exit off** to win, up to about 0.25 ms a call
  (0.09 s a clip) if the slowest chip sets the call time. The threshold A/B measures it.
- Total expected: 0.2-0.35 s of the 13.15 s Sol clip. Target 3.7 s; gap today 8.39 s.

## Risks checked before the device runs

- Writer local memory (8 KB on Blackhole): the planner's arrays are about 1.2 KB at 150 Q blocks, 1.7 KB at 225. The
  factory refuses balancing when they do not fit the budget.
- `cb_balance` growth must not lower `resident_slots` (compare the factory's log line in both arms).
- Semaphores: one more on the SDPA grid (5 + gather's 4, limit 16).
