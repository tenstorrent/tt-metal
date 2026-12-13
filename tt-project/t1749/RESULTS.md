**Voice reference: overhead against plain first+last (fl2v), one table** ([task #1749](https://tt-project/FastH3/task/1749))

Short answer: on the tree serving runs today, a 10 s clip with a voice reference takes 1.6 s longer than its plain first+last twin, on both recipes, whether the voice is new or repeated. On ltx-rt [b81e9c0ca24f](https://github.com/tenstorrent/tt-metal/commit/b81e9c0ca24f) a repeated voice costs +0.3 to +0.4 s and a new voice +1.1 to +1.3 s (the first voice a worker hears: +2.0 s). With the warm-up at load a new voice costs +0.45 s (ErosMax) to +0.64 s (LightX2V) and a repeated one +0.26 to +0.42 s.

How it was measured: one chain of device jobs on yyz2-d30u08 (build a29b7b89691c), 10 s 1344x768 clips, serving's order (the first+last worker and the reference worker are two processes, each warmed before its timed clips), seeds 42 43 44, the same prompt and pictures on every seed. Seconds are the wall time of the whole generate call of a clip. Trees:
- served: [54bc1bd94258](https://github.com/tenstorrent/tt-metal/commit/54bc1bd94258). fleet at 54bc1bd9425 as read 01:50 PST 12-13; f201 moving to b81e9c0ca24f in that hour.
- ltx-rt: [b81e9c0ca24f](https://github.com/tenstorrent/tt-metal/commit/b81e9c0ca24f) (the sound encoder is kept between clips).
- warm-up at load (cut 4): head [51525eaa9edc](https://github.com/tenstorrent/tt-metal/commit/51525eaa9edc) of [task #1725](https://tt-project/FastH3/task/1725). It landed on ltx-rt at 02:02 PST as [2381a5e15bfb](https://github.com/tenstorrent/tt-metal/commit/2381a5e15bfb)..[662374041e5c](https://github.com/tenstorrent/tt-metal/commit/662374041e5c), with 37 lines in 3 files changed after the head I timed; the landed tip itself was not timed. Its row a is the ltx-rt tree's.

Rows: a = plain first+last, no reference (the fl2v he means); b = the reference route without sound; c = with sound, a new voice (a new recording of a new length on each seed); d = with sound, the same voice again. Cells: seeds 42 43 44 = mean.

LightX2V (4 forwards)

| row | served 54bc1bd94258 | ltx-rt b81e9c0ca24f | warm-up at load 51525eaa9edc |
|---|---|---|---|
| a plain first+last | 12.30 12.02 12.01 = 12.11 | 12.21 11.91 11.93 = 12.02 | (12.02) |
| b reference route, no sound | 12.50 12.50 12.47 = 12.49 | 12.21 12.30 12.30 = 12.27 | 12.34 12.27 12.29 = 12.30 |
| c sound, new voice | 13.71 13.74 13.73 = 13.73 | 14.25 13.19 13.16 = 13.53 | 12.69 12.63 12.64 = 12.65 |
| d sound, same voice again | 13.76 13.64 13.71 = 13.70 | 12.47 12.45 12.44 = 12.45 | 12.47 12.41 12.44 = 12.44 |
| b − a (the reference route itself) | +0.38 | +0.26 | +0.28 |
| c − a (overhead, new voice) | +1.62 | +1.52 (seed 42, the worker's first voice: +2.04; then +1.28, +1.23) | +0.64 |
| d − a (overhead, same voice) | +1.59 | +0.44 | +0.42 |

ErosMax v1t (6 forwards)

| row | served 54bc1bd94258 | ltx-rt b81e9c0ca24f | warm-up at load 51525eaa9edc |
|---|---|---|---|
| a plain first+last | 13.12 12.90 12.88 = 12.97 | 13.18 12.97 13.04 = 13.06 | (13.06) |
| b reference route, no sound | 13.32 13.26 13.29 = 13.29 | 13.06 13.10 13.12 = 13.10 | 13.08 13.04 13.03 = 13.05 |
| c sound, new voice | 14.56 14.56 14.55 = 14.56 | 15.19 14.09 14.10 = 14.46 | 13.51 13.53 13.50 = 13.51 |
| d sound, same voice again | 14.49 14.53 14.53 = 14.52 | 13.35 13.37 13.32 = 13.35 | 13.33 13.32 13.31 = 13.32 |
| b − a (the reference route itself) | +0.33 | +0.03 | −0.01 |
| c − a (overhead, new voice) | +1.59 | +1.39 (seed 42, the worker's first voice: +2.01; then +1.12, +1.06) | +0.45 |
| d − a (overhead, same voice) | +1.55 | +0.28 | +0.26 |

One thing to know when reading the minus-a rows: the first+last route keeps the text encoding of a repeated prompt (0.02 s against 0.38 s on seeds 43 and 44); the reference route encodes the text on every clip (0.32 to 0.38 s). So 0.33 s of each minus-a figure on seeds 43 and 44 (0.2 s of each mean) is text encode that a request with a new prompt pays on both routes. On seed 42, where both routes encode, the ltx-rt tree reads b − a +0.00 and d − a +0.26 (LightX2V), b − a −0.12 and d − a +0.17 (ErosMax).

Target written before the runs: "a warm clip with an audio reference within 0.5 s of its fl2v twin on the same box and seed; a first request with a new reference length within 1.0 s of warm."
- served 54bc1bd94258: misses. d − a is +1.59 s (LightX2V) and +1.55 s (ErosMax): it loads the sound encoder again (0.38 to 0.41 s) and encodes the reference (0.84 to 0.86 s) on every sound clip, and keeps nothing for a repeated voice, so d equals c.
- ltx-rt b81e9c0ca24f: the warm clip holds in the mean (+0.44 and +0.28 s; LightX2V seeds 43 and 44 read +0.54 and +0.51 s because their twin reused its text encoding). A new voice is 0.72 to 0.78 s over warm once the worker has heard one voice (holds); the worker's first voice is 1.78 s (LightX2V) and 1.84 s (ErosMax) over warm (misses: 101 first-use programs of the sound encoder and its 0.40 s load).
- warm-up at load: holds both. d − a +0.42 and +0.26 s; a new voice is 0.21 and 0.19 s over warm, the worker's first voice included.
- What is left of d − a (ltx-rt, LightX2V): the forwards +0.40 s (4 x 0.10 s: 79872 rows with a sound reference against 77824), text encode +0.21 s (this route encodes on every clip), picture encode −0.15 s (kept reference rows). ErosMax: forwards +0.36 s (6 x 0.06 s), text +0.19 s, picture encode −0.17 s, decode −0.05 s.

reconcile: per-step x steps + stages = whole clip, residue named. LightX2V, ltx-rt, row d: 4 x 2.651 = 10.60, + set-up 0.01 + text 0.35 + reference encode 0.01 + audio 0.06 + decode 1.39 = 12.42 against 12.45 measured; the residue of 0.03 to 0.04 s is the time between the timed sections. On the served tree's sound rows the residue is 0.43 to 0.44 s: the sound encoder's load (0.38 to 0.41 s, outside the timed encode section) plus the same 0.04 s.

Checks: frame 0 of all 72 timed clips sits on its start picture (mean grey difference at 32x18: 2.4 to 2.5 LightX2V first+last, 3.7 to 3.8 LightX2V reference route, 6.0 to 6.1 ErosMax, the same in every tree). No first-use program in any a, b or d row. Host load was 7 to 10 except on the served tree's ErosMax b, c, d rows (14 to 39 from another tenant's CPU work; their time per forward did not move). On the ltx-rt tree the LightX2V a row comes from a third run of that job (the first two ended before the first+last worker finished); b, c, d come from the first run, same box, tree and build.

Where each earlier figure came from:
- "+0.05 to +0.21 s" (same voice) and "+0.76 to +0.94 s" (new voice), the ROWS notes of [task #1735](https://tt-project/FastH3/task/1735): against the no-sound clip of the reference route in the same job (row b, not fl2v). LightX2V broker job 727 on blx04, ErosMax on yyz2-d35u02, both tree [a03c58046a92](https://github.com/tenstorrent/tt-metal/commit/a03c58046a92), sound encoder kept. Today's same reading: d − b +0.18 and +0.25 s, c − b +0.86 to +0.99 s.
- "+0.4 to +0.5 s" and "+1.0 to +1.2 s", the verdict of [task #1735](https://tt-project/FastH3/task/1735): the same clips against a first+last twin from a separate job (LightX2V job 727 against job 721 on blx04 under host load 23 to 51; ErosMax on yyz2-d35u02: twin 12.84 to 13.13 s, same voice 13.28 to 13.33 s, new voice 14.03 to 14.18 s). The twin repeated its prompt, so 0.33 s of each figure is the text encode named above. Today's same reading: d − a +0.44 and +0.28 s, c − a +1.25 and +1.09 s after the first voice.
- "+3.3 s", the verdict of [task #1735](https://tt-project/FastH3/task/1735): LightX2V broker job 712 on blx04, tree [a03c58046a92](https://github.com/tenstorrent/tt-metal/commit/a03c58046a92), keep switch set too late to act (encoder not kept), host load 23 to 37: a new voice at 15.18 to 15.56 s against the first+last twin of job 721 at 11.96 to 11.99 s. 2.0 to 2.3 s of it is the sound encoder's reload on that loaded host; the same reload takes 0.38 to 0.42 s on yyz2-d30u08.
- "0.35 to 0.56 s", the check of [task #1744](https://tt-project/FastH3/task/1744): yyz2-d30u08, tree [f262f850d736](https://github.com/tenstorrent/tt-metal/commit/f262f850d736), build a29b7b89691c, seed 42, the reference worker alone with the keep switch off against on (no first+last twin, no no-sound clip): 14.353 against 13.785 s on the worker's first sound clip (+0.57), 13.528 against 13.175 s on the second (+0.35). It is the cost of one encoder reload, not an overhead against fl2v.

**The ErosMax card's reference file**

Card: https://huggingface.co/TenStrip/10Eros-Max (the README has no headings; cites are its v1.0 paragraph and its file list at https://huggingface.co/TenStrip/10Eros-Max/tree/main).
- v1.0 paragraph: v1.0 is "mainly for multi-image reference or single image first-last frame inputs", "with an option to reference audio for vocal timbres". Settings: "Samples LCM/simple, 8-12 steps with 10% VSA sparsity or 13% SLA sparsity on all blocks with start at 0.2."; "Using an upscale pass like in the workflows is still optimal but single pass is better than the beta7 version."; "First pass MP resolution around 0.4-0.6 will produce better quality."; "No cache or spectrum if doing reference, they cause accuracy loss." It gives no CFG, sigmas or fps and does not say what "orthfix" means.
- No sentence of the card names a file for reference jobs with sound. The file list does, by name and commit message: `10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors`, 40.2 GB, "Add ErosMax v1 Ref2VA Orthfix BF16 checkpoint (#102)". Beside it: two int8 builds of it (20.2 and 22.9 GB), `8stepTurbo_v1.0_hybrid` (40.2 GB) and `raw_v1.0_ref2va` (40.2 GB).
- The file is checked: 40,222,934,056 bytes, sha256 de05ba910c5c360f0d5a0f51c6130dcde3c48ba76a64ccf04e2f61446a8b9c3b, equal to the published hash; it is on yyz2-d30u08 under /mnt/raid/smarton/fasth3-d30u08/models/card. Its header holds 532 tensors against 534 in v1t (the two more in v1t, adaln_basis and adaln_mean, our loader drops), with no shape or dtype differing: it loads with no code change. Its metadata names a merge of minimax_h3_ref2va_pruned_bf16 with 10Eros_Max_8stepTurbo_v1.0_hybrid at alpha 1.0, "B25-49 mlp.fc1/fc2 orthogonalized vs Sulphur-3". The metadata of v1t (what we serve) names the hybrid test3 file merged with the old beta7 Eros at alpha 0.43 and no ref2va base.

Card-file rows: one device job on yyz2-d30u08, tree [b81e9c0ca24f](https://github.com/tenstorrent/tt-metal/commit/b81e9c0ca24f), ErosMax as served (6 forwards), the man's picture, voice A (a man) as the sound reference, seeds 42 43 44, both files from the same noise. Scores by the judge script of [task #1735](https://tt-project/FastH3/task/1735) (speaker similarity to voice A, bar 0.68; WER against the prompt's line).

| seeds 42 43 44 | v1t (served) | card's reference file |
|---|---|---|
| speaker similarity to voice A | 0.685 0.535 0.620 | 0.808 0.816 0.759 |
| clips at the bar of 0.68 | 1 of 3 | 3 of 3 |
| WER against the line | 0.00 2.00 0.82 | 1.18 1.73 0.27 |
| seconds a clip (first = the worker's first voice) | 15.32 13.38 13.37 | 14.77 13.32 13.33 |
| sharpness of frame 0, ratio to the picture | 0.99 0.90 0.93 | 1.00 0.93 0.95 |
| sharpness of frames 1-24, mean (lowest) | 2.25 (0.99), 1.77 (0.87), 1.80 (0.97) | 2.18 (1.06), 2.02 (0.92), 2.15 (1.02) |
| luma against the picture at frames 0, 8, 24, 120, seed 42 | −6.0 −1.7 +4.8 +5.5 | −5.4 −2.5 +5.5 +5.6 |
| same, seed 43 | −6.0 −5.1 −0.7 +4.8 | −5.3 −4.7 −0.4 +4.3 |
| same, seed 44 | −5.9 −3.7 +1.6 +7.4 | −5.1 −2.3 +2.2 +5.7 |

Reading: with the card's reference file the male voice on the man's picture reaches the bar on 3 of 3 seeds (0.76 to 0.82, above LightX2V's 0.71 to 0.75) where v1t reaches it on 1 of 3 (0.54 to 0.69; the same scores as in the verdict of [task #1735](https://tt-project/FastH3/task/1735)), at the same seconds a clip and with the same opening frames. Both files say the whole line in all six clips; the WER above 0 is extra made-up speech before or after the line (v1t on seeds 43 and 44, the card file on all three, least on seed 44). Limits: 3 seeds, one voice, one picture, and no card-file clip without sound, so the judging rule of [task #1735](https://tt-project/FastH3/task/1735) gives no verdict word here: these are scores, not a new verdict.

**Does the line for users change?**
- Overhead: yes, to one line. "A voice reference adds 1.6 s to a 10 s clip against plain first+last on the tree served today (both recipes, new or repeated voice). On ltx-rt b81e9c0ca24f it adds 0.3 to 0.4 s for a repeated voice and 1.1 to 1.3 s for a new one (2.0 s for a worker's first); with the warm-up at load a new voice adds 0.5 to 0.6 s."
- Voice match: the verdict of [task #1735](https://tt-project/FastH3/task/1735) stands for what is served. The card's reference file would change the ErosMax male-on-man result (3 of 3 at the bar against 1 of 3), but it is not served: taking it means a second 40 GB transformer for ErosMax reference jobs, and it first needs a wider check (a woman's voice, a no-sound control, more seeds, the picture side of reference jobs). That is a follow-up of this task, not done here.
