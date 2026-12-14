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

## Next step (exact)
1. Write `drive1896.py` on `tt-project/t1842/drive1842.py` + hooks of `tt-project/t1870/drive1870.py`: no warm
   clips; hook `_denoise`, per arm (D, sham, R, Z) call the original with cloned host rows, `keep_prompt=True`,
   stop after forward 0. Dump per arm under the rig sink.
2. Arm + send scripts from kit `tt-project/harness/templates/broker-box/` (send.sh, job.sh); pattern
   `tt-project/t1870/arm1870.sh`. Rig folder `/mnt/raid/smarton/fasth3-d30u08/t1896` (ledger entry needed).
3. `device-lint.sh yyz2-d30u08 1896 <command>`, read `tt-device-mcp status` (tasks 1891 / 1893 go first), send one
   job `-t 600 --preemptable`. Then rows by RULE, conditional pair, note to ltx-rt-mac, ROWS note, result.json.
