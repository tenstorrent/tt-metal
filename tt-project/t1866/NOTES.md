# FastH3 task 1866: add arriving results to the Flash hand-over file (update 2)

Files: /home/smarton/fasth3/private/flash-handover/FLASH-HANDOVER.md, byte-equal copy tt-project/t1858/FLASH-HANDOVER.md.
Notes only: no device job, no render, no code, no push. Earlier: tt-project/t1864/NOTES.md (update 1, 00:50 PST 12-14).

## Run 7282, 00:58-01:02 PST 12-14: nothing new, handed off waiting

Read at 00:58-01:01 PST:
- rows/ (= /home/smarton/fasth3/data/flash-authors-ref/rows/): no fl4early.made, no fl4-early-forwards.txt, no fl4-forwards.txt,
  no bf16-flicker/fl4-*.txt. watch.state: `text 6 1 fl 1 0 text4 4 1 fl4 0 0 text4bf16 4 2 queue 0`.
- cmp/ (= /home/smarton/fasth3/data/flash-drift/t1843/cmp/): no T-f2-dev-vs-afp32.txt, no T-f1-dev-b0feed-*.txt.
  The forward-2 table against the authors' bf16 is already in update 1 (file line 95).
- ltx-rt tip after a fetch at 00:59 PST: still bd5ff4ccf50e. Task 1846 queued, no branch, no NOTES.md.
- Task 1841, /home/smarton/fasth3/data/flash-voice-authors/watch/last.txt (stamp 00:45 PST): arm B (yyz2-d30u08) forward 1 at
  block 24 of 50 after 7,636 s (318 s a block: forward 1 ends about 03:03 PST, guess); arm A has started on yyz2-d26u08
  ("chunked attention ... 434 query rows a chunk (204 chunks)"), update 1 still says "not started". watch/rows.txt is empty.
- Task 1859's rows file (bisect-bf16-groups.md, 00:48 PST): same rows as update 1 has.

Not in the file yet (small, goes in with the first batch of update 2): arm A started on yyz2-d26u08 by 00:45 PST.

## Results addendum, 01:32 PST 12-14

- Found at the 01:24 PST wake: task 1792's rows/fl4-early-forwards.txt and fl4early.made (written 01:24 PST; compare rc 0). Task 1843's new tables were copied under cmp/T-hand2-f2-dev-vs-afp32.txt and rows/t1843-*.txt; task 1869 had already added them to item a as measured 01:35. No fl4 clip/flicker rows; no voice compare rows; ltx-rt tip still bd5ff4ccf50e at 01:25 PST; task 1846 queued.
- Added to the shared file and its byte-equal copy: item j's dense / sparse 2-3 / sparse 2-4 four-forward hedgehog PCC and final relative-error rows, seed 42, authors' dc67ea77 on yyz2-d35u02 and ours 46dfa072d6a5 on yyz2-c21u08; item b's arm A start at 00:43 PST on yyz2-d26u08 (212 s a block) and arm B's 312 s a block, with new estimates. Missing-list and Still-to-come entries updated; the task 1869 update is untouched.
- Heading: "Results addendum, FastH3 task 1866, 01:32 PST", rather than a second "Update 2" (task 1869 concurrently owns that heading). Main file and tt-project/t1858/FLASH-HANDOVER.md were byte-equal after the timestamp correction (cmp rc 0). diff --check clean.
- Outbound note for ltx-rt-mac, thread a63c65cbf6b9ebc4: tt-project/t1866/note2.txt (2,023 characters before the timestamp correction; about the same after). Guard refuses ttp note --to/--reply in this worker: not sent. Opus/coordinator must send it. No user notification, no device job, no code, no push.
- Still out when this run ends: task 1792 4-step clip and flicker rows (estimated 02:15-02:30 PST), 6-step rows (04:15-04:30); task 1843 HiFi4 halves and six-forward bf16 control (about 02:30); task 1841 arm B forward 1 and compare (about 03:00-03:30), arm A forward 1 about 03:45 and full run about 19:00-20:30; task 1846 on ltx-rt.

## Next step at the wake

1. See which files arrived: `ls -la rows/fl4* rows/bf16-flicker/fl4* cmp/T-f2-dev-vs-afp32.txt cmp/T-f1-dev-b0feed-*`,
   `cat /home/smarton/fasth3/data/flash-voice-authors/watch/last.txt`, `git fetch origin ltx-rt`.
2. Add them to the file as update 2: lines starting `**measured HH:MM**` / `**guess HH:MM**` / `**not found HH:MM**` with path,
   seed, commit and box; header line "Update 2, FastH3 task 1866, HH:MM PST 12-14" under the update 1 header (file lines 9-14);
   move the matching lines of "Still to come" (file lines 418-435) and of the first + last + voice missing list (397-415).
   Task 1792 rows: item j (file lines 360-363). Task 1843: pointers only, item a (file lines 91-97). Task 1841: item b
   (122-127). Task 1846: items g and h (38-41, 199, 234-236, 255).
3. `cp` the file over tt-project/t1858/FLASH-HANDOVER.md, `tt-project/harness/bin/tp-commit "tt-project: t1866 ..." <paths>`,
   then `ttp note --to ltx-rt-mac --reply a63c65cbf6b9ebc4` with the new rows (under 4,000 characters, the file's path named,
   ends [Authored by AI]).
4. Rows of later hours still out at the end of the run: hand off done with a `continue:` follow-up naming them
   (6-step first + last rows about 04:15-04:30 PST, arm A compare about 09:45 PST).
