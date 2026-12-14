# Task 1873: LightX2V + reference sheet, arm s7: scene B with a still camera (one job), VBench rows of scene A

luma lines are read on raw clips; the serving host corrects them for users

## The prompt, written down before the render (about 01:59 PST 2026-12-14, commit 76e3b56b27c3; the job was sent at 02:00:57 PST)

Scene B's start picture, last picture and sheet are task 1857's files, unchanged
(first.png 6b6e0e12..., last.png 78f0b210..., sheet.png 448ca5a8...; `/home/smarton/fasth3/data/t1857/in-B/`).
Task 1857's prompt (sha256 f4b8dfae186d...) with two sentences changed and nothing else:

- "A slow, steady camera pan from left to right along a quiet old-town street at midday."
  became "A still, locked-off camera looks along a quiet old-town street at midday."
- "... parked bicycles slide across the frame as the camera keeps panning at an even speed."
  became "... parked bicycles stay where they are in the frame; the camera does not move."

File: `tt-project/t1873/in-B/prompt.txt`, sha256 1ac08a60e9eafb91199d73c50d7d3f14969f5e5b2fb8c37f7a87ae9c5cc8e281, 923 bytes:

> For the target video, the cat shown in <Picture 1> is fully referenced. Reference sheet: Top Row (Character): one cat, shown in two large views and in six smaller poses. Middle Row: two close views of the cat's head, the red postbox and the parked bicycles of the scene, and one more view of the cat. Bottom Row (Setting): the old-town street with its stone facades. Generated video: A still, locked-off camera looks along a quiet old-town street at midday. Stone facades, painted shop signs with clear lettering, a red postbox, wrought-iron balconies and parked bicycles stay where they are in the frame; the camera does not move. The cat of the reference sheet walks slowly along the pavement past the red postbox and the bicycles, then slips into a doorway and is gone. A young woman in a yellow raincoat stands still by a doorway, reading a paper map. Nothing else moves. Soft street ambience and a distant church bell.

Known before the render: the start picture and the last picture of scene B show two stretches of the street (they differ
by a pan), so with first + last a still camera contradicts the pictures. The clip with a start picture only is the one
where the camera can truly stay still.

## Plan

- One broker job on yyz2-d30u08 (kit `templates/broker-box/send.sh`, budget 570 s, `-t 600`, preemptable): cell B-fl,
  arm tw then arm s7, seeds 42-44, the same start noise per seed for both arms. Scripts: `chain1873.sh`, `box1873.sh`,
  `drive1873.py`, `read1873.py` = task 1857's with the names changed.
- One addition to the driver (`_extra_start`): if 110 s or more are left after the s7 clips of B-fl are saved, the same
  process renders one clip of cell B-start (sheet + start picture only) on seed 42. It never changes the cell's state
  files and is never a reason to send the job again. Its noise is that of task 1857's B-start s7 seed 42 clip.
- Read by `tt-project/t1857/RULE-fl.txt` (unchanged), six frames per clip and the last second.
- Part 1 (VBench rows of cell A-fl): `fasth3-score-bean up` said no route at 01:50 PST (yyz2-d30u08: the parity clip
  has not passed; yyz2-c21u08: no answer). Tried again before the hand-off; never scored on blx04.

## State at 02:06 PST 2026-12-14 (run 7303)

- The one device job: broker job 102 on yyz2-d30u08, tag `bfla`, sent 02:00:57 PST by
  `ttp detach bfl1873 --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1873/chain1873.sh`.
  Log `tt-project/state/runs/7303/bfl1873.log`, rc file `tt-project/state/runs/7303/bfl1873.rc`
  (`ttp detach --check <rc file>`). It queued behind Quad's preemptable job 099. Kit state: `tt-project/t1873/broker/`.
- Files on the box: `/mnt/raid/smarton/fasth3-d30u08/t1873/` (ledger entry #10303 of yyz2-d30u08, expires in 7 days).
- The start-only clip (s7, seed 42) is rendered inside the s7 process after the cell's `done` file, only with 110 s
  left; rows in `out/B-start/s7/results.jsonl`, a "no room" or error line in `out/B-start/extra.jsonl`.
- Part 1: `fasth3-score-bean up` at 02:05 PST: rc 75, no usable route (yyz2-d30u08: the parity clip has not passed
  on the host; yyz2-c21u08: no answer). Nothing scored; never on blx04.
- Next: when the rc file exists, `ttp copy -- rsync -a --exclude frames.yuv
  yyz2-d30u08:/mnt/raid/smarton/fasth3-d30u08/t1873/out/ /home/smarton/fasth3/data/t1873/out/`, then
  `python tt-project/t1873/read1873.py /home/smarton/fasth3/data/t1873/out B-fl tw,s7` (and `B-start s7`), the look,
  the post step (equal encodes and pairs), the section in `/home/smarton/fasth3/private/fl2v-ref/CELLS-base.md`.
