# t912 notes (K/Q wait split; profiling only, no_push)

Done (run 3318): the report is `ANSWER.md`. `kq.txt` of both profiled arms was rebuilt with `kq2.sh` (a
"chip's heaviest" column and the reader rows in the "times entered" table too). The rest of this file is the
work log of runs 3301 and 3318.

- Marks: worktree `tt-project/worktrees/t912`, branch `ttp/t912-continue-per-step-marks-for-the-k-q-wait`, head
  c076546c5a2 (on ab241af9c05). Slot 20 = whole K/Q wait (as before). Slots 50-55 = step class x wait: 50 the first
  step of the call's first ring iteration, 52 the first step of a later ring iteration, 54 every other step; +0 K
  wait, +1 Q wait. The scratch reserve is not a part: `reserve_back` runs on the PACK thread only
  (`tt_metal/hw/inc/api/dataflow/circular_buffer.h:31-37`), the marks on UNPACK, so slot 20 never held it.
- Pack: `tt-project/t912/mkpack912.sh` -> `/home/smarton/fasth3/data/t912/kern891.tgz` (t891's pack +
  `marks912.diff` on rtprofb, rtprofb2, mprofb).
- Job: Slurm 242395 on bh-glx-120-a06u08, queued and started 19:14 PST 11-27, 15 min limit, run
  `t912-kqsplit-1128T031348`; `exa891.sh` with `T891_CASES=sparse:sol:s5l24,sparse:rand0.4,kept:diag`, units
  rtprof mprof rt base. Status: `tt-project/exabox/submit.sh status t912-kqsplit-1128T031348` (0 ended, 1 running).
- Running detached since 19:18 PST 11-27 (run folder 3301, `wait912.rc`): `tt-project/t912/wait912.sh
  t912-kqsplit-1128T031348` reads the status once a minute and then runs `finish912.sh` (fetch, `balance.txt`,
  `table.txt`, `kq.txt` per profiled arm under `/home/smarton/fasth3/data/exabox/t912-kqsplit-1128T031348/out_*`).
  If that run folder is gone, rerun it the same way: `ttp detach --step none --idle-ok "waits on an exabox Slurm
  job" wait912 -- tt-project/t912/wait912.sh t912-kqsplit-1128T031348` (safe to rerun).
- Then: read `out_rtprofb/kq.txt`, `out_mprofb/kq.txt`, `out_*/table.txt` and the unprofiled rows it prints, and
  write `tt-project/t912/ANSWER.md` beside t873's and t891's tables (parts per step class and wait, producers and
  consumers; the cut for each part with seconds a clip or none; ab-check, gap and reconcile lines; the job record).
- Checks: `ttp checks --target origin/ltx-rt` passed 4 of 4 on c076546c5a2; `ttp slop` rc 0; the review's one
  block finding is fixed (its recheck: ship).
- Before the hand-off: `git worktree remove` of `/home/smarton/fasth3/data/t912/wt/t767` and `.../t764tip`.
- A first submit (detached job submit912) was stopped by me before it queued anything: the review found the
  reserve mark could only read zero. Nothing ran from it.

## For the run that writes ANSWER.md (facts settled in run 3301; do not re-derive)

- Wait: `tt-project/state/runs/3301/wait912.rc` (0 = fetched and reduced). Tables then:
  `/home/smarton/fasth3/data/exabox/t912-kqsplit-1128T031348/out_rtprofb/kq.txt` (ltx-rt) and `out_mprofb/kq.txt`
  (main), `out_*/table.txt` (buckets, with the unprofiled total), `exa891.log`, and `wait912.log` in run 3301 (the
  unprofiled rows of `out_rt`, `out_base`). An arm without rows: quote its `run.log` last 20 lines and first error
  line; a second job is outside the spec's one batch job.
- `kq.txt` per case: rows = whole K/Q wait (slot 20), the 6 parts (slots 50-55), sums, math, pop K/V, then the
  same core's reader (ring shard wait, unit-table wait, Q push, mask read + plan, K/V stream, the producer's DRAM
  fetch, credit wait and multicast, the consumer's wait for delivery, page reserve + grant); columns = all,
  producers (14 a chip), consumers, a chip's cores by math time (q1 lightest), and on Sol the chip classes.
- The call has 2 Q passes of 8 ring iterations (16 iteration marks; `table840.py` prints the reader's two passes).
  Class 50 is the first step of the call's first iteration only; the second pass's first iteration is among the 15
  later ones (class 52). The reader pushes Q once a pass, before the mask read and the plan
  (`sparse_ring_reader.cpp:590-624`), so a Q wait can show only on a pass's first step.
- The compute's `cb_kt_in` is the reader's K buffer (`cb_k_in`): the K wait is the wait for the reader's next K
  piece. A head group's producer core reads the piece from DRAM, waits until every receiver has credited it, then
  multicasts K and V (`sparse_ring_reader.cpp:860-985`); a consumer reserves the pages, credits, waits for the
  delivered count and pushes. Credit lookahead is one piece by design (the comment at :867 says why).
- The compute's wait for an iteration's plan record is slot 16 (before `T767_MARK(0)`,
  `sparse_ring_streaming.hpp:1160`), not the K/Q wait: ring shard arrival shows there first. In the K wait of an
  iteration's first step is only what is left from the plan to the first K piece.
- The spec's third wait (scratch reserve) is on the PACK thread; these UNPACK marks cannot see it, and slot 20
  never held it. Slot 20 minus slots 50-55 = the extra clock reads inside the wait: profiler cost.
- Stand beside (sol:s5l24, ms a call; ltx-rt / main): #891 job 242320: unprofiled 13.211 / 11.770 (kept:diag
  7.324 / 7.317), profiler cost 0.307 / 0.228, K/Q wait 1.039 / 0.972 entered 362.9 times; importers 1.157 /
  1.032, 20 others 0.856 / 0.804, 4 static-exit chips 1.717 / 1.695; math quarters 1.348 / 1.115 / 0.911 / 0.790
  (ltx-rt); producers 1.183, consumers 1.018; pop K/V 0.251 / 0.246; producer's reader: DRAM fetch 3.07, credit
  wait 1.96, multicast 1.33, reserve + grant 1.29 of a 8.00 ms stream; consumers wait 6.53 ms for delivery.
  #873 job 242186 (main): unprofiled 11.65, K/Q wait 0.97 (0.25 on rand0.4, 0.03 on diag), profiler cost 0.37.
  #840: unprofiled rand0.4 on main 14.374.
- #892's questions to answer in ms a call: how much is before a core's first step (what starting home rows before
  the unit table could reach), how much waits on ring shard arrival, how much is pacing inside an iteration; the
  cut for each part with seconds a 10 s clip (50 calls a sparse step, 350 calls a clip; #892 used 384), or none.
  A cut lands only if it saves 0.2 ms a call or more with identical output. A result that would end the row is a
  proposal with numbers to the user, never a close.
- Required lines: `ab-check:` with `tt-project/harness/bin/fasth3-reconcile bucket ...` (no A/B of the K/Q wait is
  on record: say so; compare slot 20 with #891's and #873's); profiler cost as a bucket; `gap:` 13.15 s against
  3.7 s, 9.45 s open, table `/home/smarton/fasth3/private/gap-table/index.html` (its row "No cut on record: K/Q
  wait (0.97 ms a call)", 0.39 s); reconcile 13.15 s = 0.1 + 1.4 + 7 x 1.414 + 1.35 + 0.35, residue 0.05 s.
- Record for the answer: exabox, Slurm 242395, bh-glx-120-a06u08, start 19:14 PST 11-27 (end from `exa891.log`
  or `submit.sh status`), purpose the K/Q wait split; nothing left running.
- Hand-off: `no_push: "marks and notes only"`; `tp-commit --check`; `git worktree remove
  /home/smarton/fasth3/data/t912/wt/t767` and `.../t764tip`; `ttp obligation progress o93 "<evidence>"`;
  `self_check` (marks only, so reproduce-first does not apply; stand-in test of the macros; slop rc 0; review: one
  block fixed, recheck ship; checks 4 of 4 on c076546c5a2); `context_gaps`: tp-commit cannot carry the
  Co-Authored-By line; three step classes where the spec named two; the scratch reserve is not measurable here.
