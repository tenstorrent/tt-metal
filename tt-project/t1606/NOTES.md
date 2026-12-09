# t1606: plan, Flash perf from here (records, code and sources only; no device job)

State at 02:25 EST 12-09 (run 6070, after the 3rd compaction):

Done
- Read: GAP-after-landings.txt (task 1571), GAP-10s-first-last-vs-8s-1575.txt (task 1575), tasks 1574, 1573, 1561,
  1603, 1592, 1577, 1581, 1486, 1558, 1549, 1591, 1586, the coordinator's decisions of 12-08, the Flash pipeline, the
  low-res stage and the overlap table on origin/ltx-rt (deb2f7ef46dd), the lanes file, lane1573.sh, job1588.sh.
- Vendor pages re-read 02:08-02:20 EST (card, vendor repo with schedule.py and cli.py, NVIDIA SOL-H3 and its
  VALIDATION.md): steps 4 / 6 (default) / 8 only (hard-coded grids; other counts raise), dense attention, no low-res
  stage, no fast decoder, CFG 1.0.
- Update of 02:03 EST acked: follow-ups 16439 and 16440 get their own rows with go or not; not run here.

Result in short
- Parshwa's table: 5 s cells matched; 10 s first + last matched on the call; 15 s first + last matches once task 1561
  lands; 10 s text +0.7-0.9 s, 10 s first keyframe +0.8 s, 15 s text +1.74 s, 15 s first keyframe +3.59 s (before
  tonight's HiFi4 decoder default, which adds about 0.41 s at 10 s on text and first-keyframe jobs).
- 8.0 s: not reachable with the picture held on this box; dense floor 13.8-14.7 s, vendor-supported floor about 9.2 s e.
- Unowned rows, one follow-up each: A low-res first forward on Flash; B the card's 4-forward grid (16440, go);
  C 4 forwards + VSA 0.9 (16439, no go); D decode overlap 32 on Flash; E lazy rescale in a layout that fits L1
  (16366, paper first); F extra SDPA cores at the 15 s text and first-keyframe rungs (needs task 1561's key);
  G the question to sulphur on the off keys.

Next step
- Write /home/smarton/fasth3/private/flash-cuts/FLASH-CUTS-1606.txt (the table), the follow-up specs, the note to
  sulphur, result.json in the run folder; `tp-commit --check` before the hand-off.
