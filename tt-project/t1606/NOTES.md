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

## State at 02:14 EST 12-09 (after the 4th compaction)
- Times in the block above read 02:25 / 02:27 EST by mistake: the sweep ended at about 02:10 EST.
- Lanes at about 02:10 EST: yyz2-d30u08, yyz2-c21u08, yyz2-d26u08 all without READY (ssh said no for each).
  Specs therefore say: first READY lane of bin/fasth3-lanes.txt, f201 once task 1597 reports READY, blx04 last.
- Task 1561's switch (land head dda3df31bb44, not on ltx-rt): FLOOR_RUNG_SDPA_EXTRA_CORES = {14208: (256, 512, 2)},
  key MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES. Row F (other 15 s rungs: 13696 and 13952 rows a device) needs it.
- Fidelity keys on ltx-rt: MINIMAX_H3_SDPA_MM_FIDELITY, MINIMAX_H3_QKV_MM_FIDELITY, MINIMAX_H3_FF_UP_MM_FIDELITY.
- Low-res stage: MINIMAX_H3_LOWRES_STEPS (scale MINIMAX_H3_LOWRES_SCALE, default 1/2); table LOWRES_DEFAULTS keyed on
  (weights digest, latent frames, latent h, latent w, forwards). Overlap: H3_VAE_TILE_OVERLAP, table VAE_TILE_OVERLAP_32.
- Chat link format: commits as GitHub links, tasks as `task #N`, private files by path.
- Not written yet: the table (/home/smarton/fasth3/private/flash-cuts/FLASH-CUTS-1606.txt), the follow-up specs
  (rows A low-res first forward, B 4-forward grid = 16440 go, D overlap 32, E lazy rescale paper first, F extra SDPA
  cores at the other 15 s rungs; C = 16439 a no-go row), the note to sulphur (row G: off keys), result.json.
- Next step: write them in that order, then `tp-commit --check`.

## 02:20 EST: table written, specs and result.json left
- Done: the table /home/smarton/fasth3/private/flash-cuts/FLASH-CUTS-1606.txt (172 lines: where each shape stands, 13
  ranked rows, the gap left, reconcile, buckets beside A/Bs, left out, sources, boxes).
- Done: the question to sulphur on the eight off keys (row 1 of the table), note f16c88bfd549e1d1, 794 characters.
- Lane job facts for the specs: `<lane folder>/bin/job1588.sh flash <tag> <budget 150..570> <label> <plan> [tasks file]`
  under `ttp lock <lane>`; KEY=VALUE lines of the tasks file come after the job's defaults
  (MINIMAX_H3_LOWRES_STEPS=0, H3_SOL_ATTN=0), so they win; one pytest process a job; plan tokens
  `[w](h|l)?(ex4|mo|sc1)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42..45)`.
- Follow-ups to write into result.json: A (low-res first forward at 6 forwards), B (4-forward grid = 16440, dense and
  with 1 or 2 low-res forwards), D (overlap 32 and LoFi on QKV / FF as no-code key arms), E (lazy rescale, paper
  first = 16366), F (extra SDPA cores at 13696 and 13952 rows, depends on task 1561). Row C = 16439: no-go, no task.
- Next step: write $TTP_RUN_DIR/result.json (message, findings, the five specs), validate with `python3 -m json.tool`,
  `tp-commit --check`, a last `ttp note`.

## 02:26 EST 12-09: result.json design settled (6th compaction)
- Chat message: 10 rows (the file's 13 folded), then gap / reconcile / sources / model card / conclusion lines.
- Summary: the six labeled lines (sources, model card, gap, reconcile, conclusion, no_push).
- `depends_on` takes task ids: follow-up F = [1561]; the other four start at once (urgent goal).
- Lane job plan tokens are comma-separated (drive_flash1588.py); lanes file: tt-project/harness/bin/fasth3-lanes.txt.
- Task 1573 has arms 1c / 1d still to run; spec F's first-keyframe arm takes the rung on ltx-rt at its start.
- Next step: write result.json with a Python script in tt-project/t1606/ (mk_result.py), validate, `tp-commit --check`,
  last `ttp note`.

## 02:37 EST 12-09: update of 02:27 EST applied, result.json written (8th compaction: hand-off)
- Table /home/smarton/fasth3/private/flash-cuts/FLASH-CUTS-1606.txt: section 9 added (row 1 state and cost; which rows touch
  the camera slide and the darkening; 10 s text at 14.34 / 13.86 s with rung 73728 landed; row 14 K-wait relay; rung 75776 left out).
- The darkening is the model's own (task 1605's CPU row): no owner follow-up.
- mk_result.py patched: follow-up G (sulphur's answer on the eight off keys, then the cost by key), K-wait step in E, the two
  defects in every spec's verdict line. Six follow-ups: A, B, D, E, F (after task 1561), G.
- result.json written to run 6070 with mk_result.py and validated. Nothing left; this plan ran no device job.
