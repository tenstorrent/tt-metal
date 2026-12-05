# Task 1332: old Eros (h3-10eros, q7a) against TT Console's detail row

Times are PST (12-05). Run 4831.

## Read so far (no device job needed)

- NO2P (06:08): the two-pass keys do not run on old Eros's file. CPU host check on ltx-rt f08d45a1ebf1:
  `ValueError: MINIMAX_H3_REFINE_STEPS: no refine pass for a file with PDD heads or step endpoints`
  (pipeline_minimax_h3.py:3054). Log: /home/smarton/fasth3/private/blur-olderos/hostcheck.log.
  Cells fl-2p-4p3, fl-2p-3p1, fl-2p-card-sampler, web-2p-8p3 cannot run.
- Rule files (written before the reads they judge, chmod 444): /home/smarton/fasth3/private/blur-olderos/
  RULE-OLDEROS.txt (whole frame, 06:04; now the second view) and RULE-OLDEROS-FUR.txt (fur window, 06:31; the pass line).
- Fur window BOX=100,330,320,240, MARGIN=16, perframe.py sha256 21c036a2..., raw export, three-seed mean, frames 8/24/120:
  Console 2.39 / 2.45 / 2.31 (reproduced exactly); line 2.09 / 2.15 / 2.01.
  Task 1315's arms, raw: served 1.20/1.45/1.13; +1 forward from 0.279 1.47/1.67/1.09; from 0.444 1.44/1.59/1.08;
  from 0.631 1.34/1.49/1.08; card's 8 Euler 1.52/1.62/1.29; hifi matmuls 1.27/1.38/1.18; hifi + forward from 0.444
  1.74/1.79/1.22; hifi + 8 Euler 1.67/1.63/1.41. None reaches the line on the raw export.
  Rows: /home/smarton/fasth3/private/blur-olderos/fur/ (fur1332.sh).

## The new one-pass arms (coordinator update 06:35; written before the job)

Old Eros's file carries one head per interval of a 32-interval grid (PDD). The tree plans a run on integer nodes of that
grid only (comfy_h3.pdd_plan: the heads of the intervals a step crosses are summed with the step's sigma weights), so a
step can start only at a node. Video sigma of a node at shift 12 (audio follows its own shift; the job logs both):

| node | 0 | 8 | 12 | 16 | 24 | 28 | 30 | 31 | 32 |
|---|---|---|---|---|---|---|---|---|---|
| video sigma | 0.999 | 0.972 | 0.951 | 0.922 | 0.799 | 0.631 | 0.444 | 0.279 | 0 |

Sigma 0.35 and 0.2 are not nodes: the nearest are 0.444 (node 30) and 0.279 (node 31, the last node above 0).

| arm (token) | cell | label | nodes | video sigmas | forwards | noise draws |
|---|---|---|---|---|---|---|
| served (sv; task 1315's clips) | fl-served | q7a | 0 8 16 24 32 | 0.999 0.972 0.922 0.799 0 | 4 | 1 |
| g31 | fl-regrid-4 | q7a | 0 12 24 31 32 | 0.999 0.951 0.799 0.279 0 | 4 | 1 |
| g30 | fl-regrid-4 | q7a | 0 12 24 30 32 | 0.999 0.951 0.799 0.444 0 | 4 | 1 |
| p3031 | fl-two-low | q7a | served, then 30 31 32 | ... 0, re-noise to 0.444, 0.279, 0 | 4 + 2 | 2 |
| p31 under q7ah | fl-p279-hifi | q7ah | served, then 31 32 | ... 0, re-noise to 0.279, 0 | 4 + 1 | 2 |

- g31 is the coordinator's example grid exactly. g30 stands for "about 0.35": 0.444 is the only node between 0.279 and 0.631.
- p3031 stands for "0.444 then 0.2": the second forward starts at 0.279, the lowest node.
- q7ah = the pruned-file speed defaults off: MINIMAX_H3_QKV_MM_FIDELITY, _FF_UP_MM_FIDELITY, _SDPA_MM_FIDELITY = hifi2 and
  MINIMAX_H3_AGMM_MODE=accurate (load switches, so its own job).
- How the driver does it (drive_t1332.py, no tree change): a hook on `_build_schedulers` re-plans the 4 forwards on the
  arm's nodes with the tree's own `pdd_plan` and sets `_pdd_active`; the refine arms use task 1315's hooks on
  `_refine_schedulers` / `_denoise_refine` with a node list (one extra noise draw at the tree's refine seed).
- Clips: case ex4 first+last-frame, 10 s (243 frames) 1344x768, seeds 44, 42, 43. Start noise must equal task 1315's:
  s44 66c38c4a09d8, s42 86f4a49fd5b0, s43 bf2f6280ec4b (the records' `noise_sha256`).
- Data: /home/smarton/fasth3/data/t1332 (prep1332.sh: reflink copies of task 1315's tree, caches, pictures).

## Jobs

(filled in at the submit)

## Next step

(filled in at the hand-off)
