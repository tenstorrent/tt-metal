# HyperFlow-Flash toward 8.0 s: the whole gap, ranked ([task 2046](http://127.0.0.1:18701/#task=2046), 2026-12-16 PST)

From records and code only. This task measured nothing: no device job, render, timing run or profile.
**Every seconds row below is a single-clip row** (one clip per arm in one device job). No Flash row timed as
10 requests at once divided by 10 exists on record (user's words, message 6996: 'whenever you measure speed, submit
10 requests at once for one model and divide the e2e time by 10.'). Rows marked *est* are estimates.
Code was read at ltx-rt [0f426385c2fe](https://github.com/tenstorrent/tt-metal/commit/0f426385c2fe2381ed95a535656dd03b070dac67).

## 1. Clip now, target, gap

| form (10 s, 1344x768, 6 dense forwards) | clip | box, job, task | gap to 8.0 s |
|---|---|---|---|
| voice + one picture reference (ref2va), seed 52 | 15.40 s, repeat 15.42 s | blx04, broker job 257, [task 2029](http://127.0.0.1:18701/#task=2029), tree c24324150f4f | **7.40 s** |
| same form, stage file | 15.423 s | blx04, job 236, [task 2011](http://127.0.0.1:18701/#task=2011) | 7.42 s |
| text | 13.95 s (median) | yyz2-d30u08, 12-14, [task 1868](http://127.0.0.1:18701/#task=1868) | 5.95 s |
| first + last | 14.70 s (median) | same | 6.70 s |
| voice | 15.90 s (median) | same | 7.90 s |

Correction to the spec: it placed jobs 257 and 262 on yyz2-c21u08. The records say blx04 (the route to yyz2-c21u08
was refused: tt-project/t2011/NOTES.md lines 79 and 181, tt-project/t2044/LEDGER.md line 72); job 262 is the key
validation on 46d172a0a88f, not a second timing of the dense clip. [task 2029](http://127.0.0.1:18701/#task=2029) calls its figures "development figures,
relative only". Its job script sets `LTX_TRACED=1` while its record says "untraced": not reconciled here.

## 2. Stage split, reconciled to the clip

Voice form, job 236 arm D seed 52 (/home/smarton/fasth3/private/flash-sparse-schedule/tables-s52.txt lines 11-17;
host load 28.89 / 35.21, chip clock 1350 MHz):

| stage | seconds | share |
|---|---|---|
| before denoise: text encoder 0.126, picture encode 0.003, unnamed set-up 0.125 | 0.255 | 1.7 % |
| forward 1 (carries about 0.11 s of set-up) | 2.370 | 15.4 % |
| forwards 2-6 (2.259, 2.264, 2.254, 2.259, 2.247; mean 2.2566) | 11.283 | 73.2 % |
| inside denoise after the last forward, unnamed | 0.027 | 0.2 % |
| audio decode | 0.057 | 0.4 % |
| video decode | 1.420 | 9.2 % |
| residue after decode | 0.011 | 0.1 % |
| **whole clip** | **15.423** | |

reconcile: 6 x 2.2566 = 13.540, plus 0.113 extra on forward 1, plus 0.027 unnamed = 13.680 denoise; 13.680 + 0.255
+ 0.057 + 1.420 + 0.011 = 15.423 s. Unnamed in all: 0.125 + 0.027 + 0.011 = 0.163 s.

Text form ([task 1675](http://127.0.0.1:18701/#task=1675), [task 1698](http://127.0.0.1:18701/#task=1698); yyz2-d30u08, f45ee407c95d, 12-09): forward 1 2.113 + 5 x 2.0435 = 12.331; text encode
0.201; audio 0.057; decode 1.390; the record sums these to 13.994 of a 14.059 s clip (residue 0.065; my re-add of
the rounded parts gives 13.979). First + last ([task 1713](http://127.0.0.1:18701/#task=1713), yyz2-c21u08, ba296b215de6, longer padded length): 6 x 2.41
+ set-up 0.10 + text encoder 0.42 + picture encode 0.16 + audio 0.06 + decode 1.28 = 16.48 of 16.54 s.

Inside one text forward (2.04 s): the dense ring attention op 1.399 s ([task 1683](http://127.0.0.1:18701/#task=1683), [task 1685](http://127.0.0.1:18701/#task=1685), [task 1698](http://127.0.0.1:18701/#task=1698)); the other
0.64 s is to_qkv, to_out, feed-forward, norms and the AdaLN and prologue work. Over a clip: attention 8.40 s, the
rest of the forwards about 3.9 s, decode 1.39 s, encode and audio 0.26 s.

ab-check (each bucket beside the earlier A/B of the same stage):
- attention op 1.399 s a forward (kernel marks) beside the sparse A/Bs: Sol on all six saved about 0.75 s a forward
  on text ([task 1736](http://127.0.0.1:18701/#task=1736)); arm N's sparse forwards ran 1.511-1.521 s against 2.2566 s dense, 0.74 s a forward ([task 2011](http://127.0.0.1:18701/#task=2011)).
  A sparse forward cuts about half the op: no contradiction.
- K/V wait 25 ms a forward (mark on the compute kernel's wait for K, [task 1685](http://127.0.0.1:18701/#task=1685)): no A/B on record, lever K1 was never
  built. The mark includes DRAM read time, so 25 ms is a ceiling.
- K-chunk set-up (M4): the A/B measured 6.5 ms a forward ([task 1690](http://127.0.0.1:18701/#task=1690)): one try.
- max pass: the exact cut X3 has a measured ceiling of 0.15-0.19 s a clip ([task 1685](http://127.0.0.1:18701/#task=1685), [task 1811](http://127.0.0.1:18701/#task=1811)); dropping the whole
  pass saved 0.49 s at 4 forwards ([task 1811](http://127.0.0.1:18701/#task=1811), [task 1840](http://127.0.0.1:18701/#task=1840)) but is "no picture, not a cut". Two different things.
- decode 1.39-1.42 s: frame skip 0.007 s measured, overlap 32 0.17 s (fails), Sol-H3-VAE 0.86 s slower ([task 1698](http://127.0.0.1:18701/#task=1698)).
- profiler overhead: the rows read do not give it as a bucket of its own. Named, not reconciled.

## 3. Every Flash speed cut on record

T text, FL first + last, V voice. Seconds are per 10 s clip at 6 forwards unless said. All single-clip.

| cut | seconds saved | measured? | quality verdict | status | task |
|---|---|---|---|---|---|
| block-table floor | FL 15.28 against 16.32; V 16.98 to 16.01 | yes | not byte-equal (another picture, PSNR 26.1-28.6 dB; landed on quality rows) | on ltx-rt a3d221d5324c, default on | [task 1713](http://127.0.0.1:18701/#task=1713), [task 1809](http://127.0.0.1:18701/#task=1809) |
| balanced pins | FL 0.48 (15.39 to 14.91); T 0.35 | yes | FL holds on 3 seeds; T missed | on ltx-rt a3bcb6465a02 for the one FL shape | [task 1633](http://127.0.0.1:18701/#task=1633) |
| reference set-up (8,192 condition rows) | about 0.10 | yes | byte-equal | on ltx-rt dc803793a692 | [task 1842](http://127.0.0.1:18701/#task=1842) |
| RoPE and index tables kept | 0.05-0.07 FL | yes | byte-equal | on ltx-rt 0030bbca542e | [task 1850](http://127.0.0.1:18701/#task=1850) |
| keyframe encode kept | 0.16 | yes | byte-equal | on ltx-rt 232250cdd29c | [task 1850](http://127.0.0.1:18701/#task=1850) |
| first forward at two-thirds (896x512) | T 1.18 / 1.12 at 6F; 1.14 / 1.22 at 4F | yes | T brightness within the range; FL ruled out by the owner's agent (seed 42's sign edges swim) | on ltx-rt 33060df8d39f, per-job key, off, 4-forward text only | [task 1675](http://127.0.0.1:18701/#task=1675), [task 1713](http://127.0.0.1:18701/#task=1713), [task 1815](http://127.0.0.1:18701/#task=1815), [task 1839](http://127.0.0.1:18701/#task=1839), [task 1847](http://127.0.0.1:18701/#task=1847) |
| 4-step grid (card: "4 for speed") | T 13.89 to 9.79; FL 14.80 to 10.51 | yes | text flicker 1.61 / 2.03 / 1.91x | on ltx-rt e0173af8d3b3 as a key; 6 stays the default | [task 1801](http://127.0.0.1:18701/#task=1801) |
| low-res-first arms l4 / l3 / l2 / m2 | FL 6.75 / 4.94 / 3.07 / 2.34 | yes | hold VBench, miss background and flicker | shelved | [task 1713](http://127.0.0.1:18701/#task=1713) |
| Sol sparse, all six (author's) | T 9.35-9.56 against 13.94-14.04; FL 10.80-11.21 against 14.63-15.06 | yes | misses on 3 of 3 seeds | rejected | [task 1736](http://127.0.0.1:18701/#task=1736) |
| Sol T2 / T3 | T2: 11.52 / 12.75 | yes | "Off for good on text" | keys on ltx-rt 46dfa072d6a5, off | [task 1762](http://127.0.0.1:18701/#task=1762), [task 1779](http://127.0.0.1:18701/#task=1779) |
| Sol arms A / B / C | T: A 10.96, B 8.31, C 7.12 | yes | A misses all six cases against the authors' fp32; B and C flicker more | rejected | [task 1882](http://127.0.0.1:18701/#task=1882), [task 1895](http://127.0.0.1:18701/#task=1895), [task 1912](http://127.0.0.1:18701/#task=1912) |
| sparse schedule N / NE / N-E4 | V 15.42 to 12.44 / 13.94; 15.40 to 12.73 | yes (blx04) | N-E4 misses static background on seed 52 (x1.132 against 1.10) | campaign ended; key 46d172a0a88f on ltx-rt, unset = dense | [task 2011](http://127.0.0.1:18701/#task=2011), [task 2029](http://127.0.0.1:18701/#task=2029) |
| factored ff1 + to_qkv | T 13.986 to 13.451; FL 0.45-0.69 | yes | every arm missed a picture line | shelved, 312cd588a078 not on ltx-rt | [task 1911](http://127.0.0.1:18701/#task=1911) |
| max-pass skip | T 0.49 at 4F | yes | "no picture, not a cut" | rejected | [task 1811](http://127.0.0.1:18701/#task=1811), [task 1840](http://127.0.0.1:18701/#task=1840) |
| even deal of Q chunks | 0.30-0.36 | yes | missed on seed 44 | proposal only | [task 1684](http://127.0.0.1:18701/#task=1684), [task 1683](http://127.0.0.1:18701/#task=1683) |
| LoFi: forward 6 / all six / to_qkv / ff1 | 0.18-0.22 / 2.07 / 0.19 / 0.23 | yes | forward 6 passes 3 of 3; the others missed | LoFi on Flash closed by order (message 5386) | [task 1698](http://127.0.0.1:18701/#task=1698), [task 1713](http://127.0.0.1:18701/#task=1713) |
| author's to_qkv grid | 0.08-0.16 | yes | not byte-equal, missed lines | 3f453d8cb087 not on ltx-rt; three other grids no gain | [task 1681](http://127.0.0.1:18701/#task=1681), [task 1675](http://127.0.0.1:18701/#task=1675), [task 1851](http://127.0.0.1:18701/#task=1851) |
| lazy rescale / constant shift | 0.12-0.16; one row slower by 0.027 on a 15 s clip | yes | shift "missed" | not on ltx-rt | [task 1619](http://127.0.0.1:18701/#task=1619), [task 1652](http://127.0.0.1:18701/#task=1652) |
| row-parallel to_out | 0.084-0.090 | yes | still-pulse miss | not taken | [task 1498](http://127.0.0.1:18701/#task=1498) |
| M4 per-K-chunk set-up hoist | 0.04 (6.5 ms a forward) | yes, one try | byte-equal | built 94594abf2615, not on ltx-rt, under the build line | [task 1690](http://127.0.0.1:18701/#task=1690) |
| tile-row split E1 | est 0.20-0.27; review: "Expected gain of this cut as designed: 0 s" | no | n/a | shelved 27624a4222b1 | [task 1846](http://127.0.0.1:18701/#task=1846) |
| route D / pack block 64 | slower by 0.96 | yes | n/a | rejected | [task 1673](http://127.0.0.1:18701/#task=1673), [task 1685](http://127.0.0.1:18701/#task=1685) |
| decode: frame skip / overlap 32 / Sol-H3-VAE | 0.007 / 0.17 / 0.86 slower | yes | overlap fails | shelved | [task 1698](http://127.0.0.1:18701/#task=1698) |
| ring capture, drift diagnostic | no speed row | n/a | n/a | diagnostics | [task 1921](http://127.0.0.1:18701/#task=1921), [task 1874](http://127.0.0.1:18701/#task=1874) |

## 4. Levers not tried on Flash as served, ranked by seconds

| # | lever | seconds a clip | basis | changes the picture? | risk |
|---|---|---|---|---|---|
| 1 | small first forward: forward 1 at 736x416 (46x26 latent), forwards 2-6 full, learned upscaler | 1.23 measured single-clip, not clean (15.39 to 14.15 s; was *est* 1.0-1.4, ceiling 2.370) | [task 2049](http://127.0.0.1:18701/#task=2049), pair job 302 on blx04, 21:30-21:35 PST 12-16, seeds 52/42/43/44 | yes | **closed: miss, nothing landed.** As built (learned upscaler) the arm's clips are broken renders on every seed (job 302: background ratio 4.195 / 1.574 / 1.784 / 3.216 against 1.10). Diagnostic job 310 on blx04 (22:27-22:31 PST 12-16) names the cause: the learned upscaler's output goes out of range on a one-forward estimate (up to 190 against an input of about 10). With a bicubic hand-off the arm renders clean and is about 1.6 s under dense single-clip (15.30 to 13.69-13.70 s, not clean), but its background ratio is 0.721 on seed 42 and **1.257 on seed 44** against 1.10, so no re-pair was sent (its seed 44 clips would be byte-equal). Rows in `tt-project/t2049/RESULT.md` and `/home/smarton/fasth3/private/flash-small-first/` |
| 2 | sparse on forward 4 only | *est* about 0.78 | one sparse forward saves 0.74 ([task 2011](http://127.0.0.1:18701/#task=2011)) | yes | the sparse campaign is ended; not to be reopened here |
| 3 | clean rows as queries dropped | *est* up to 0.7 FL | [task 1698](http://127.0.0.1:18701/#task=1698) sizing | yes | unknown |
| 4 | factored to_out / ff2, all 102 layers | *est* about 0.7 at 4F | paper estimate ([task 1911](http://127.0.0.1:18701/#task=1911)) | yes | its sibling missed every picture line |
| 5 | reference pins for the voice form | 0.48 measured single-clip (15.99 to 15.51 s; was *est* 0.42-0.44) | [task 2052](http://127.0.0.1:18701/#task=2052), job 305 on blx04, 21:41-21:48 PST 12-16, seeds 42/43/44/52 | yes: the pins are not exact (pair PSNR 25.5-30.1 dB) | **closed, nothing landed**: background ratio 1.027 / 1.073 / 1.123 / 0.990 against 1.10, a miss on seed 44 (detail at frame 24 at 79 % of served); message id 7038: 'A background miss does not ship'; message id 7046: 'no seed-44 re-render for the pins'; rows in `/home/smarton/fasth3/private/flash-pins-voice/TABLE.md` |
| 6 | chip power 160 to 190 W | *est* 0.3-0.6 | [task 1832](http://127.0.0.1:18701/#task=1832) | no | not ours; refused once (message 3771) |
| 7 | LoFi on forward 5, or 5 and 6 | *est* up to 0.3 | forward 6 measured 0.18-0.22 | yes | closed by order (message 5386) |
| 8 | K chunk 1,024, bf8 K/V | *est* up to 0.2 | [task 1683](http://127.0.0.1:18701/#task=1683); [task 2041](http://127.0.0.1:18701/#task=2041) sized bf8 at about 0.05 for ErosMax, not Flash | yes | ltx-rt-mac dropped bf8 for Flash (note 780c68b11037966f) |
| 9 | X3 max-pass fixed cost | 0.15-0.19 measured ceiling | [task 1685](http://127.0.0.1:18701/#task=1685), [task 1811](http://127.0.0.1:18701/#task=1811) | no | kernel work |
| 10 | K1 early K/V gather | 0-0.15 (measured ceiling 25 ms a forward) | [task 1685](http://127.0.0.1:18701/#task=1685); section 5 | no | kernel work, liveness unproven |
| 11 | prompt encode beside picture encode | *est* up to 0.16 FL | [task 1698](http://127.0.0.1:18701/#task=1698) | no | low |
| 12 | decode fold; fused norm; attention state in L1; mask and text rows kept | *est* 0.03-0.10; 0.05-0.07; up to 0.09; 0.005-0.04 | [task 1698](http://127.0.0.1:18701/#task=1698), [task 1637](http://127.0.0.1:18701/#task=1637) | no | low |
| 13 | M4 (built, not landed) | 0.04 measured | [task 1690](http://127.0.0.1:18701/#task=1690) | no | none |

Never run and with no device path: the card's INT8 weights (W8A8 + low-rank). Fewer than 4 forwards: not on record.

Correction ([task 2050](http://127.0.0.1:18701/#task=2050), 21:00 PST 12-16, [sizing](../t2050/EXACT-CUTS.md)): row 5 is not
byte-equal (task 1809 job 5: pair PSNR 25.5-30.1 dB with the pins on the voice form); row 9's exact part is
0.02-0.03 s (0.15-0.19 s is the phase's ceiling); row 11 is at most 0.05 s, new inputs only. Exact levers together:
about 0.15-0.4 s, not 0.5-1.0 s; the lines below are 0.3-0.6 s too kind.

gap: 15.40 s against 8.0 s = 7.40 s. Every byte-equal lever together (rows 5, 9-13): about 0.5-1.0 s. With the
small first forward on top (*est* 1.0-1.4 s): about 13.0-13.9 s on the voice form. **Gap left: 7.0-7.25 s**, on exact cuts alone (sized by [task 2050](http://127.0.0.1:18701/#task=2050)). The 5.6-6.25 s that counted the small first forward is withdrawn: [task 2049](http://127.0.0.1:18701/#task=2049), pair job 302 on blx04, 21:30-21:35 PST 12-16, seeds 52/42/43/44: background ratio 4.195 / 1.574 / 1.784 / 3.216 against 1.10, the arm's clips are broken renders on every seed, 1.23 s saved single-clip (15.39 to 14.15 s, not clean); a miss by its written line, nothing landed: the arm as built has a fault (diagnostic job 310 on blx04, 22:27-22:31 PST 12-16: the learned upscaler's output goes out of range on a one-forward estimate). With a bicubic hand-off the arm renders clean and is about 1.6 s under dense single-clip (15.30 to 13.69-13.70 s, not clean), but seed 44's background ratio is 1.257 against 1.10 (seed 42: 0.721): the lever is closed and not counted (rows in `tt-project/t2049/RESULT.md`). The pins of row 5 are closed too (0.48 s measured, background miss on seed 44).

## 5. The floor, and whether any route reaches 8.0 s

- As served (6 dense forwards, BF16 weights): the attention op alone is 1.399 x 6 = 8.40 s, "more than the whole
  8.0 s target" ([task 1698](http://127.0.0.1:18701/#task=1698): "8.0 s is not reachable at 6 dense forwards"). No byte-equal cut inside the op is worth
  more than about 0.3 s; the op stays at 7.6-8.2 s ([task 1683](http://127.0.0.1:18701/#task=1683)). All exact cuts leave text at 13.3-13.9 s.
- **No route reaches 8.0 s on the recipe as served.**
- Another recipe, 4 forwards (on the card): text 9.79 s, first + last 10.27 s, voice 11.19 s ([task 1868](http://127.0.0.1:18701/#task=1868)); exact cuts
  only then end at 9.3-9.5 s text and 10.2-10.5 s first + last. With the two-thirds first forward (text only) about
  8.6 s. Its text flicker read 1.61-2.03x the 6-forward clip ([task 1801](http://127.0.0.1:18701/#task=1801)); that is why 6 is served.
- Another recipe, 4 forwards + two-thirds first forward + max-pass skip: 7.9-8.05 s text, but the skip gives "no
  picture" ([task 1840](http://127.0.0.1:18701/#task=1840)).
- Another recipe, sparse attention: arm B 8.31 s and arm C 7.12 s on text flicker more; arm A misses against the
  authors' fp32 ([task 1882](http://127.0.0.1:18701/#task=1882), [task 1895](http://127.0.0.1:18701/#task=1895), [task 1912](http://127.0.0.1:18701/#task=1912)); N-E4 misses the static background ([task 2029](http://127.0.0.1:18701/#task=2029)).

Model card against what we run (https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash; saved copy
data/t1446/card/README.md lines 36, 37, 39, 124, 167, 172, 309, 313): steps 4 / 6 / 8 ("4 for speed, 6 balanced, 8
for quality"), we serve 6 (4 is a key: the flicker rows above are the reason); 1344x768, shift 12 video and 3
audio, Euler, no guidance, dense attention: the same; weights: the card ships INT8 (W8A8 + low-rank) or GGUF, we
run BF16 multiplied out (no INT8 device path: a difference with a reason, not an arm). The card describes no
low-res pass: the small first forward is our own lever, not the authors'.

## 6. Lever K1 (early K/V gather), from source at 0f426385c2fe

One row: 0-0.15 s a clip, exact, never built ([task 1690](http://127.0.0.1:18701/#task=1690) stopped after M4 under its 50 ms build line).
- The gather already runs in the same program as the attention, on its own cores, and starts with the op
  (ring_joint_sdpa_program_factory.cpp 3917-3961). Ring step 0 reads local K/V with no wait; later steps wait once
  per whole shard (K then V) before the first K chunk (ring_joint_reader.cpp 938; fused_op_receiver.hpp 57-62).
  Arrived shards compute while later ones travel, so most of the wait is already hidden; 25 ms a forward is what is
  left, and that mark includes DRAM read time.
- `partial_readiness_enabled` needs one input and no split forwarding (ring_attention_all_gather_writer.cpp
  98-101; its program factory 881-882); the ring joint factory passes `false` (line 3960). H3's 8-chip ring uses two
  inputs with split forwarding, where a comment records an earlier deadlock (1846-1855).
- Cheapest byte-equal form: a midpoint marker with K and V interleaved per half, about 150-300 lines in 7 files.
  Liveness is not proven for two inputs with split forwarding. No saved attention capture or byte-equal test
  exists at the tip to check it against (`test_h3_ring_sdpa_bench` uses random inputs and wall-clock medians).

## 7. Small first forward on Flash, from source at 0f426385c2fe (no Flash measurement exists: all estimates)

- The gate: `MiniMaxH3FlashPipeline._lowres_stage` (pipeline_minimax_h3_flash.py 496-498) returns the parent's
  stage only when `_all_dense` (4 forwards) and `_text_job` (no picture, last picture or reference) hold, with the
  comment "with first + last pictures the smaller first forward made sign edges swim". A 6-forward job or any job
  with pictures or references gets no small stage. ltx-rt-mac's claim is right.
- The hand-off is defined for Flash's grid. `_build_schedulers` and `_step_endpoints` (569-584) use the Flash grids
  and the Flash endpoint rule; the parent's `_denoise_lowres` (pipeline_minimax_h3.py 4884-4991) steps the small
  stage to its clean estimate, upscales, and re-noises at `scheduler.sigmas[steps]`. After forward 1 of the
  6-forward grid that sigma is 0.825217 (the 4-forward grid: 0.681872). The landed two-thirds key already runs
  this path on 4-forward text. The audio rows keep their own schedule.
- The low-res layouts exist in the parent and Flash inherits them: first + last pictures (rows at the small size,
  `_lowres_keyframe_rows` 4845-4857; the frame-job path at 3041 needs `MINIMAX_H3_LOWRES_STEPS` in the request),
  and ref2va with a voice plus pictures anchored at a frame (3265-3272, 3395-3413: its own `lowres_job`). A free
  picture or a video reference has no low-res form: `_first_pass` (4859-4877) returns "its reference rows have no
  low-res form" and the job runs one pass with a log line. No Flash test or job has run these paths.
- The size 736x416 cannot be asked at the tip: `MINIMAX_H3_LOWRES_SCALE` is one fraction for both axes. The per-axis
  key `MINIMAX_H3_LOWRES_SIZE` is only on [task 2040](http://127.0.0.1:18701/#task=2040)'s branch (section 8).
- Smallest opt-in change: the gate in the Flash pipeline file (about 10-15 lines: admit 6 forwards and picture or
  reference jobs only when the request names the stage), [task 2040](http://127.0.0.1:18701/#task=2040)'s size commit (52 lines in two files, not
  Flash-specific), and about 40-60 lines of CPU tests (gate on and off, the stage tuple at 736x416 on the 4x8 mesh,
  forward 1 landing clean and the re-noise at 0.825217, the refusal for a free picture). No kernel change. A
  worker must load the upscaler file (`MINIMAX_H3_LOWRES_UPSCALER`) and warm the small shape.
- Size of the saving (*estimates*): saving = 2.370 - (small forward + hand-off + set-up).
  Measured relative: the two-thirds first forward (56x32 latent, 0.44 of the area) saves 1.12-1.22 s on text, so it
  costs 0.9-1.0 s in all. ErosMax web default ([task 2039](http://127.0.0.1:18701/#task=2039)): 0.657 s a small forward at 896x512, hand-off 0.322 s,
  set-ups 0.185 s. What transfers: the learned upscaler's cost (same latent space, full size and mesh) and one extra
  stage set-up. What does not: the forward time (another checkpoint and row count; Flash's voice form carries
  voice and text rows that do not shrink, and its full forward is 2.26 s against about 1.93 s).
  46x26 is 0.30 of the full area: small forward *est* 0.55-0.85 s, hand-off *est* 0.32 s, set-up *est* 0.10-0.20 s.
  **Saving *est* 1.0-1.4 s a clip (ceiling 2.370 s)**: the voice clip at about 14.0-14.4 s.

## 8. [task 2040](http://127.0.0.1:18701/#task=2040)'s size switch as coded (read-only, 20:30 PST 12-16)

Branch `ttp/t2040-erosmax-web-default-the-card-s-0-3-mp-fi`, code 8147c9bed5a3, tests d6bd9cd803a3 (head), on ltx-rt
0f426385c2fe. Key `MINIMAX_H3_LOWRES_SIZE=<width>x<height>` in px, read per request, only with
`MINIMAX_H3_LOWRES_STEPS` (without it the key is ignored with a log line); it replaces the scale. Rounding: none.
Each axis is px divided by the VAE's spatial ratio as an exact fraction; the stage is refused ("not a smaller one
on the patch grid") unless both axes are smaller than the clip's and whole multiples of the patch size (720x416 and
744x416 are refused; 736x416 gives 26x46). Mesh rule: with the learned upscaler `chip_shapes(frames, low, full,
mesh)` must pass, else its reason is returned (test case: a 42-row target does not split over 4 mesh rows). A
refusal means one pass with a log line. A malformed value raises. Not written at 20:30 PST: result rows, a verdict,
10-at-once seconds (its broker jobs 381 and 383 on yyz2-c21u08 ended RC 0, unread).

## 9. Contradictions on record (named, not settled here)

- two-thirds first forward: 1.18, 1.12, 1.14, 1.22 s (four tasks, two step counts).
- tile-row split: sized 0.20-0.27 s, reviewed at 0 s.
- to_qkv grid: 0.16, 0.13, 0.08 s.
- first + last at 6 forwards: 16.54 s ([task 1713](http://127.0.0.1:18701/#task=1713)) against 14.63-15.06 s later (padded length 79,872 against 77,824).
- 4 forwards text: 10.62 s ([task 1675](http://127.0.0.1:18701/#task=1675)) against 9.79 s ([task 1801](http://127.0.0.1:18701/#task=1801)).
- [task 1850](http://127.0.0.1:18701/#task=1850)'s title says 0.09-0.13 s; its measured rows say 0.05-0.07 s.
- two arXiv ids for Sol in our records (2609.35110 in [task 1997](http://127.0.0.1:18701/#task=1997); 2611.32562v1 in [task 2011](http://127.0.0.1:18701/#task=2011), ltx-rt-mac's claim, unchecked).

## 10. Sources

Card: https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash. Authors' code:
https://github.com/Video-Rebirth/hyperflow-h3-flash at dc67ea77de77 (pipeline.py 50, 165-175; transformer.py
360-367). Sol engine: https://github.com/NVlabs/Sana/tree/sol-engine/models/minimax_h3/HyperFlow-Flash at
b4f23614124d. The author's port: tenstorrent/tt-metal pull request
[69404](https://github.com/tenstorrent/tt-metal/pull/69404), tip 94a1a1172c4b. No paper of Flash is in our records
beyond the card. Our records: the task links above, /home/smarton/fasth3/private/flash-cuts/ATTN-CUTS-1683.txt,
/home/smarton/fasth3/private/best-timings/FLASH-LEFT.md, /home/smarton/fasth3/private/flash-sparse-schedule/.
