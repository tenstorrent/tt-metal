# Task 1741 notes (ErosMax and Mystic levers: stream 4+2, two-pass flicker/luma arm, Mystic two passes)

State at 00:35 PST 12-13 (run 6844): cell `records` done. No device job sent, nothing staged, no box touched.
Coordinator update of 00:21 PST (message id 5154, order o705): no device job until
`/home/smarton/fasth3/data/console-lines/DONE` exists. Then read the two Console columns in the as-served table
(/home/smarton/fasth3/private/best-timings/TABLE.md) and run a pair only where the as-served row is worse than Console
on a line (if Console offers no first+last, the ErosMax stream pair runs anyway). Say which pairs are skipped and why.

## Cell `records` (step 1, from records only)

1. Euler against LCM on 8+3 (message id 2955, task 1280; /home/smarton/fasth3/private/stream-split/euler/web-8plus3/TABLE-8P3.txt
   lines 18-64, 115-144): neither sampler removed the head dip. Euler moved it to another seed. Verdict then: MISS for both
   models, no key went to serving. Head dip px LCM|Euler: ErosMax seed 44 13|0, seed 42 0|18, pan 23|14; Mystic 14|0, 0|16, 24|8.
   ErosMax luma mean |offset| 3.9|4.1 and 3.6|4.2 (Euler not better). Only key that differs: MINIMAX_H3_SAMPLER=lcm|euler.
   Task 1431 (/home/smarton/fasth3/private/head-dip/t1431/rows-ErosMax.txt lines 30-43): MINIMAX_H3_FIRST_LATENT_HOLD=1
   removes the dip (15|0|9 to 1|0|0 px) but repeats frames on a pan; off in today's tree.
2. ErosMax colours (message id 3815, task 1487; /home/smarton/fasth3/private/erosmax-colour/): MINIMAX_H3_CHROMA_RAMP_TRIM
   with MINIMAX_H3_CHROMA_PICTURE_REF removed the saturation rise (colour against the start picture 1.049-1.095 to
   0.988-0.994). Luma and flicker unchanged (sign 0.308|0.308, leaves 0.247|0.247). Both are on ltx-rt (15bb9b9ec960,
   e1004b93bcb6), on by default, `=0` turns them off; task 1712's as-served arm sends no chroma key, so it has them on.
3. Stream split (message id 2848, task 1249; /home/smarton/fasth3/private/stream-split/TABLE-SPLIT.txt "THE PICK'S SWITCH
   LINES"): 4 small + 2 full, LCM in both passes. Request keys: MINIMAX_H3_SAMPLER=lcm MINIMAX_H3_LOWRES_STEPS=4
   MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned MINIMAX_H3_REFINE_STEPS=2 (refine denoise default 0.3);
   load key MINIMAX_H3_LOWRES_UPSCALER=<upscaler file>. Then: 9.60 s against 9.93 s one pass 4; fur 0.83 against 0.71;
   luma f0/f8/f24/f120 -6.0 -5.2 -5.5 -7.3 against -8.0 -6.9 -7.9 -9.1; sign flicker 0.309 against 0.430; leaves 0.256
   against 0.323; the head still dips. It later missed at chain joins (task 1260) and on task 1316's rule (9.91 s).
4. Today's tip f262f850d736 (models/tt_dit/pipelines/minimax_h3/policy.py): sampler default Euler (SAMPLER_LCM_DEFAULT = {}),
   chroma ramp trim and picture ref on for the ErosMax 8+3 start-picture cells, REFINE_COLOR off there, FIRST_LATENT_HOLD off,
   REFINE_DENOISE valid above 0 up to 0.5.
5. The arm for pair (b) (ErosMax two-pass start picture, misses A flicker and B1 luma): no recorded arm closes either miss.
   Tried on record: REFINE_DENOISE=0.5 (sign 0.40 against 0.35, luma worse; task 1431), LOWRES_STEPS=12 (sign 0.358, luma
   same, +3 s; 1431), LOWRES_SCALE=1/2 (sign 1.24), bicubic upscale (luma |offset| 2.7 against 3.9 but sign 0.52 against
   0.36; task 1317), Euler (above). Task 1524 traced the frame-0 darkness to the VAE decoder, so no request key is
   likely to fix luma. The one arm with a recorded gain on the missing flicker line at no time cost and not yet read on
   this clip: as served + MINIMAX_H3_REFINE_DENOISE=0.2 (task 1360, /home/smarton/fasth3/private/erosmax-wobble-seeds/ANSWER.txt:
   one seed, first+last clip, sign flicker -4.7%, leaves -8.9%, same 14.91 s; luma not recorded). PICK for pair (b):
   that arm. Expect a smaller miss, not a pass (bar 0.15, as served 0.26).

## Step 2 plan (after the Console gate)

Tree: ltx-rt tip f262f850d736 (build key 7521c0d87053, the build on both lanes). The 7 commits since task 1712's tree
2714361fe8e8 touch only warm-up, residency and ref2va code in pipeline_minimax_h3.py and references.py, so task 1712's
as-served clips (records /home/smarton/fasth3/data/t1712/outA/<label>/results.jsonl) are the byte twins for the first clip.
Boxes: yyz2-d30u08 (lock yyz2-d30u08, /mnt/raid/smarton/fasth3-d30u08; has no v1t or v1tm025 weight leaf yet: the first
jobs build them, several sends of at most 570 s) or yyz2-d35u02 (lock yyz2-d35u02, gate tt-project/t1731/gate1731.sh,
/mnt/raid/smarton/fasth3-d35u02; has the v1t leaf, tree a03c58046a92). At 00:22 PST d30u08 was held by task 1725's chain
and d35u02 by task 1736; ssh from blx04 to the Beanfield hosts failed at 00:18 PST (coordinator).
Plans (tokens of tt-project/t1712/driveA1712.py, `-w` = untimed warm-up clip, arms as blocks, same noise as task 1712):
- pair a (label em-b...): ex4fl-10-f4-eu-s44-w, ex4fl-10-f4-eu-s{44,42,43}, then 4 small + 2 full: ex4fl-10-f4r2-2p-s44-w,
  ex4fl-10-f4r2-2p-s{44,42,43} (needs the grammar extended to r2 and fl with 2p).
- pair b (label em-a...): ex4s-10-f8r3-2p-s44-w, ex4s-10-f8r3-2p-s{44,42,43}, then the same with MINIMAX_H3_REFINE_DENOISE=0.2.
- pair c (label mys...): ex4s-10-f8-eu-s44-w, ex4s-10-f8-eu-s{44,42,43}, then ex4s-10-f8r3-2p-s44-w, ex4s-10-f8r3-2p-s{44,42,43}
  on v1tm025 (needs a name for Mystic 2p).
Templates: box job tt-project/t1738/job1738.sh (d30u08) and tt-project/t1735/job1735d.sh (d35u02, ErosMax), staging
tt-project/t1738/stage1738.sh, chain tt-project/t1738/chain1738.sh, load keys and driver tt-project/t1712/jobA1712.sh and
driveA1712.py. Measures: tt-project/t1712 (measureA1712.sh, lines1712.py, tmp/b3.py, pairs1712.sh (never under fasth3-cpu),
lineD1712.py, stillsA1712.py), bgstab tt-project/t990/bgstab.py, seconds tt-project/harness/bin/fasth3_ab.py table.
Outputs: data /home/smarton/fasth3/data/t1741, pairs /home/smarton/fasth3/private/eros-mystic-levers/.
Per job: ttp occupancy, ttp lock, body at most 570 s, box-hours row, one line to Quad at the first job on a box, ledger entry
for what is staged. One ROWS note per pair ("ROWS eros-mystic levers: ...").
