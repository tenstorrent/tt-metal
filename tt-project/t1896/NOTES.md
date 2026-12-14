# t1896 notes (voice-row substitution control, Flash first + last + voice, hedgehog seed 42)

Design: ltx-rt-mac note 14e2619b8e43ece6 (reply route `ttp note --reply 14e2619b8e43ece6`). No verdict of ours.

## Done (run 7404, 12-14)
- 07:48 PST step 1: TIME note, plan note to ltx-rt-mac (note id d86231bc34c0447b, text in note-time.txt).
- 07:45 PST step 2: CPU prep, `prep1896.py` -> `/home/smarton/fasth3/data/t1896/prep/` (R.npy, R2.npy, Q.npy, D.npy,
  D32.npy, prep.json). `FIRST voice control:` note posted.
  - D-Q 0.001649 relative RMS (over rms(R)); before the bf16 cast the port rows equal Q bit for bit: statistics,
    order and config match, D-Q is the cast alone.
  - Q-R 0.02823 (groups 0.0213 / 0.0260 / 0.0319 / 0.0320, cos 0.999608): the encoder.
  - D-R 0.028277; R2-R bit-equal (two author preparations agree); bf16(R)-R 0.001656; left == right half.
  - sha256 prefixes: R ccea2c1ec8a914f8, Q (= D32) cf84d917edd11778, D af4b187b8f75760b, bf16(R) 029c3192d9b7abad.
- 07:47 PST step 3: RULE at `/home/smarton/fasth3/data/t1896/RULE` (read-only, sha256 prefix 14288945489adc8b).
  Never rewrite it.

## Rig facts read from tree 0ef5cfaa8ead (worktree t1886, read only)
- `_denoise` (pipeline_minimax_h3.py 5032-): each call uploads condition rows (`_tt_cond_video`, `_tt_cond_audio`,
  bf16) and runs `transformer.prepare_static_sources` (refiner + proj_in + audio_proj_in -> `_pending_prefix`
  segments (segment, first row)); the first `forward` writes them into `_source_table` in `prologue`. So a second
  `_denoise` call refreshes the cached projections. `keep_prompt=True` keeps the prompt tensor for repeat calls.
- After forward, 5504-5508: `ttnn.multiply_(video_velocity, coef)`, `ttnn.add_(self._tt_video.value, ...)`: the
  step write. Stop before it: read the velocities in a `transformer.forward` hook, then raise a private exception.
- Time levels: `_timestep_rows` hook; attention padding validity: `_tt_logical_n` (logical length) + `pad_to`.
- Source table rows: [text | cond video | cond audio | target audio | target video] in table order
  (`_static_prefix_rows` = prompt_cap + cond video cap + cond audio rows).

## Rig design (07:53 PST, nothing written or sent yet; 0 of 6 forwards used)
- `drive1896.py`: load `tt-project/t1842/drive1842.py` as module `d` the way `tt-project/t1870/drive1870.py` does
  (`T1870_BASE` pattern), `d.SEEDS = [42]`, `d.WARM = []` (no warm clip: forward budget). Env: `T1809_MODE=ref`,
  `T1809_CELL=voice`, `T1809_FORWARDS=6`, `MINIMAX_H3_AUDIO_T_SHARD=0`, `MINIMAX_H3_LOWRES_STEPS=0`,
  `H3_SOL_ATTN=0`, `MINIMAX_H3_DYNAMIC_LENGTH=0`; record them per job.
- Hook `MiniMaxH3FlashPipeline._denoise` (bind args with `inspect.signature`): on the request's call run the arms
  in order, each the original `_denoise` with `audio_rows` cloned and rows [:510] set (D unchanged, sham = D's own
  rows written again, R = R.npy, Z = zeros; R0 / Z0 also zero `video_rows[:2016]`); arms from env `T1896_ARMS`.
- Hook `MiniMaxH3Transformer3DModel.forward`: read kwargs back from the device (targets, assembly / adaln /
  timestep / out indices, rope cos / sin, timestep + endpoint tensors, logical_n, pad_to, traced), read
  `transformer._pending_prefix` segments (refined text, picture projection, voice projection) before the call,
  call the original, `ttnn.synchronize_device`, read both velocities, then raise a private exception (not a
  RuntimeError) so no scheduler write happens. After the last arm raise `d.Stop` (no decode).
- `_denoise` facts (tree 0ef5cfaa8ead): 5231 `prompt_device = ttnn.reshape(prompt_embeds, ...)` then 5282
  `if not (first_stage or keep_prompt): ttnn.deallocate(prompt_device)` -> pass `keep_prompt=True` in every arm.
  5185 `warm = (state.warm if rows_pins else state.warm_table) and cond_bound`; 5543-5545 set `state.warm` after
  a full loop only -> check that an arm stopped at forward 0 leaves `traced` False in all arms; record it.
- Still to read: `_denoise` 5180-5290 and 5530-5560 (finally block), `tt-project/t1870/arm1870.sh`, `snd1870.sh`,
  kit `send.sh` + `job.sh`, and seconds (`load_s`, `forward_s`) from a t1870 dump to choose one job or two.

## Next step (exact)
1. Write `drive1896.py` on `tt-project/t1842/drive1842.py` + hooks of `tt-project/t1870/drive1870.py`: no warm
   clips; hook `_denoise`, per arm (D, sham, R, Z) call the original with cloned host rows, `keep_prompt=True`,
   stop after forward 0. Dump per arm under the rig sink.
2. Arm + send scripts from kit `tt-project/harness/templates/broker-box/` (send.sh, job.sh); pattern
   `tt-project/t1870/arm1870.sh`. Rig folder `/mnt/raid/smarton/fasth3-d30u08/t1896` (ledger entry needed).
3. `device-lint.sh yyz2-d30u08 1896 <command>`, read `tt-device-mcp status` (tasks 1891 / 1893 go first), send one
   job `-t 600 --preemptable`. Then rows by RULE, conditional pair, note to ltx-rt-mac, ROWS note, result.json.
