# Task #1320 notes (ErosMax sign-text wobble and the chunk-join fix)

State at 06:40 PST 2026-12-05 (run 4835). Read this first; do not redo finished work.

## Done
- rule (RULE-WOBBLE.txt, dated additions; addition 10 = the start-picture job and the float join), saved-read,
  stream pair old join against new join, both exports, PSNR/PCC, VBench quick dimensions, stills, page.
- blx04 job 737 (05:40-06:01 PST, tree /home/smarton/fasth3/data/t1320/tree-1f60777b73a1, new join): the three
  start-picture arms (one pass 6 Euler, two passes 8+3 LCM, one pass 4 Euler) from task 1236's noise, each with
  its final latents and float chunk decodes. Device pair old (task 1236) against new (job 737): cmp-sp.txt CLEAN
  on all three arms. Device-pair rows (rows-sp*.txt of run 4815): dF 0.1-1.4% on every arm, export and scale:
  "does not change it".
- verdict1320.py (reads rows-sp.json and rows-sp-y.json; prints dF, host dF2, floor, A/E, the excess over
  LightX2V in parts on stored Y with residue, the rule's CAUSE terms) -> verdict-sp.txt, verdict-sp.json.
- page1320.py knows the job 737 clips (stem "sp": n6, hf6, n6.sharp, n4.sharp, n2p.raw) and the new tables.
- stills1320b.sh made stills/sheet-start-pair-lossless.png and sheet-start-pair-served.png (old, new, float join,
  frames 118..125). An AI looked: the three rows look the same; edges light up at 119, 120 (chunk start) and 124
  (latent-group start).

## State: finished (06:40 PST, run 4835). Nothing of this task runs; no device job is queued.
- after1320b ended rc 0 at 06:26 PST (after.done = 0); verdict-sp.txt / verdict-sp.json are final.
- ANSWER.txt rewritten at 06:35 PST with the start-picture rows on the fixed tree (blx04 job 737): the join fix
  does not change the sign-text wobble (device pair 0.1-1.4%, host pair 0.1-1.5%); a float join would gain under
  1%; the join frames carry 46% of the excess over LightX2V lossless and 28% on the exports, nearly all of it the
  VAE's own chunk-start jump; the every-4th-frame pulse (latent-frame starts) is the open part.
- Page built: /home/smarton/fasth3/private/erosmax-wobble-joins/index.html (page1320.py html).
- The float chunk decodes (*.fparts.f32, 11.4 G) are KEPT, not deleted: the queued CPU test of a longer chunk
  overlap can read them; ledger entry 7368 covers them until 2026-12-12.
- Update of 06:30 PST (order o496, user msg #3206, blur): changes no row here; the pulse split is handed off as a
  follow-up to start without an ask.

## If a later run opens this task
Nothing is left but the hand-off (result.json of the run) and the o497 receipt. Follow-up named there: split the
every-4th-frame pulse between the model's latents and the VAE's decode (CPU only, or 1 blx04 job of 600 s).

## The kept latents (user msg #3193)
/home/smarton/fasth3/data/t1320/out/v1t/v1t-ex4s-10-f6-eu-s44.rows.npy   latent_sha256 bf50a24dedae3d04
/home/smarton/fasth3/data/t1320/out/v1t/v1t-ex4s-10-f8-2p-s44.rows.npy   latent_sha256 7c84733e30954915
/home/smarton/fasth3/data/t1320/out/v1t/v1t-ex4s-10-f4-eu-s44.rows.npy   latent_sha256 66ae04960eef83b1
Each: shape (73584, 96) float32 = 1008 condition rows (the start picture) + 72 x 1008 video rows;
decode_args [72, 48, 84, 1008] (latent frames, height, width, condition rows). Decode as drive_t1320.py lines
458-472: rows[1008:] -> unpatchify_video_tokens(.., 72, 48, 84, latent_channels, patch_size) -> _denormalize ->
z [1, 24, 72, 48, 84] -> vae.decode(z) -> [1, 3, 243, 768, 1344]; chunks of 17 frames, overlap 5.
