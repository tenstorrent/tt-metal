# Task 2019 notes (HyperFlow 8 with ErosMax's matmul and pin settings)

State 16:05 PST 12-16: rule written (tt-project/t2019/RULE.md). Kit copied from task 2010 into tt-project/t2019/
(drive2019.py, run2019-box.sh, stage2019-box.sh, fasth3_ab.py): NOT yet adapted, nothing staged or sent.

Next step: adapt drive2019.py (start picture + export from t1971/drive1971.py lines 495-560, scenes ex4 and home,
PROMPT_KEYFRAMES=1, arms by T2019_LABEL), run2019-box.sh (W=tree-4f60c90b109a, no H3_VAE_TILE_OVERLAP, arms A B C C2),
stage to /mnt/raid/smarton/fasth3-c21u08/t2019, device-lint, send J1 (A + B) then J2 (C + C2 + A timing) through
templates/broker-box/send.sh under ttp detach. Then readers (t1971 kit: flk, pic, sound, judge) -> ROWS notes -> verdict.

Inputs: ex4 picture /home/smarton/fasth3/data/t1444/frames/ex4-first.png, prompt cases.json key ex4.video_prompt in
/home/smarton/fasth3/data/t1586/cases.json; home picture and prompt /home/smarton/fasth3/data/t1912/in/{home.png,prompt.txt}.

## State 16:55 PST 12-16 (run 8159)

- J1 = broker job 334 on yyz2-c21u08: done, rc 0, 383 s, arms A and B, 6 clips each (ex4, home x seeds 42-44).
  Box folder `/mnt/raid/smarton/fasth3-c21u08/t2019/out/j1/{A,B}` (160 MB). Copy to blx04
  `/home/smarton/fasth3/data/t2019/out/j1/` runs detached as `t2019-pull1` (slow link, about 10 min);
  rc file `$TTP_RUN_DIR/t2019-pull1.rc`. After the copy: remove `out/j1` clips from the box (own folder only).
- J2 (tag j2) sent 16:52 PST: `A:ex4,home:42,43,44:3:noexport C:ex4,home:42,43,44 C2:ex4,home:42,43,44`,
  detached as `t2019-j2` (rc file `$TTP_RUN_DIR/t2019-j2.rc`). After it: rsync `out/j2` the same way.
- Reader kit (written by a subagent, tested on synthetic clips only): `tt-project/t2019/post2019.sh`.
  `post2019.sh --first B` = flicker and background only; `post2019.sh B` = whole chain; later `post2019.sh C C2`.
  Writes `/home/smarton/fasth3/data/t2019/read/{FIRST,TABLE}-<arm>.txt`, `rows-<arm>.json`; look material under
  `/home/smarton/fasth3/private/t2019-hyperflow-matmul/<arm>/`. VBench rows: `VBENCH="file ..." post2019.sh B`.
  Look and speech verdicts go in `read/look-<arm>.tsv` (`scene<TAB>seed<TAB>look|speech<TAB>pass|miss<TAB>note`).
- Next: seconds from rows.jsonl; `post2019.sh --first B` once pull1 is done; `ROWS` note; device-backend VBench
  through `fasth3-score --device --list`; verdict; then the code change for the arm that holds.
- Not yet done: `ttp machines change add blx04 ...` for `/home/smarton/fasth3/data/t2019`; delete
  `/home/smarton/fasth3/data/t2019/tmp-synth/`.

## State 17:02 PST 12-16 (run 8159)

- J2 = broker job 344 on yyz2-c21u08 (send tag `j2b`, runner label `j2`; the first send `t2019-j2` failed at staging, nothing ran).
  rc file of the send: `tt-project/state/runs/8159/t2019-j2b.rc`.
- J1's copy runs detached as `t2019-pull1b` (rc file `tt-project/state/runs/8159/t2019-pull1b.rc`); arm A's folder is here
  (`/home/smarton/fasth3/data/t2019/out/j1/A`, 6 clips + rows.jsonl), arm B's is on its way.
- The chain `tt-project/t2019/chain2019.sh` runs detached as `t2019-chain` (log and rc in the run folder): after J1's copy it
  reads arm B (`post2019.sh B`), scores A and B on the VBench device backend, waits for J2, sends it once more as `j2r` if it
  ran out of time, copies `out/j2`, reads C and C2, scores them, makes the tables again and removes the copied folders from
  the box. State: `/home/smarton/fasth3/data/t2019/chain/`. Wake check:
  `tt-project/harness/bin/ttp detach --check tt-project/state/runs/8159/t2019-chain.rc`.
- Next step for the wake: read `read/FIRST-B.txt`, `TABLE-<arm>.txt` (flicker and background first), view the sheets and 2x
  crops in `/home/smarton/fasth3/private/t2019-hyperflow-matmul/<arm>/`, write `read/look-<arm>.tsv`, run
  `post2019.sh <arm>` again for the verdict, post the rows; then the code change for the best arm that holds (B, else C2,
  else C), its test and its device proof. No push.

## Seconds so far (J1 = job 334; its QUIET row says clean: no, host load 6-11 during the clips)

- Arm A, clips n >= 3: 2.27-2.29 s a forward, denoising 18.35-18.44 s, clip 19.86-20.27 s (1350 MHz). Not a clean row:
  quote [task 2010](job 325, clean): A 2.195 s a forward, clip 19.02 s; B 1.716 s, clip 15.21 s; 3.81 s a clip.
- A clean seconds row of the landed default comes with the device proof on the head (default against the off key in one
  job, `BROKER_BOX_QUIET=1`).

## Plan of the code change (read 17:05 PST, nothing written yet)

- Today: `transformer_block_minimax_h3.py:107` `pruned = adaln_curve and pruned_speed_defaults` drives all three:
  `resolve_agmm_mode(..., pruned=pruned)` (balanced pins, `agmm_config.py:104`), `lofi_default` (FF up and to_qkv at
  LoFi, line 115) and `sdpa_matmul_fidelity=LoFi if pruned` (line 177). Env keys win over each.
  The pipeline passes `pruned_speed_defaults` in `_build_transformer` (`pipeline_minimax_h3.py:2243`, table
  `PRUNED_SPEED_DEFAULTS_OFF` in `policy.py:139`).
- HyperFlow is known before the transformer is built: `pipeline_minimax_h3_turbo.py:129` sets `self.hyperflow` (None for
  LightX2V) ahead of `super().__init__`. Flash is `MiniMaxH3FlashPipeline(MiniMaxH3Pipeline)`, a class of its own: a hook
  on the Turbo class leaves Flash, LightX2V (hyperflow None), full H3 and the pruned checkpoints as they are.
- Change: a small record of the passing arm in `policy.py` (balanced pins / FF up LoFi / SDPA LoFi, each a field; arm B
  keeps to_qkv at HiFi2), an off key `MINIMAX_H3_HYPERFLOW_MM_DEFAULTS=0`, a pipeline hook the Turbo class answers when
  `self.hyperflow` is set, passed through `MiniMaxH3Transformer3DModel` to the blocks beside `pruned_speed_defaults`.
  The env keys still win. Test in `models/tt_dit/tests/unit/test_minimax_h3_mm_fidelity.py` (and `..._agmm_pins.py`).
- The settings are fixed at model build, so the default cannot be limited to the judged cell (10 s, 1344x768, start
  picture): before the landing one more short job per arm for the other served cells (5 s text, 5 s first+last, portrait).
