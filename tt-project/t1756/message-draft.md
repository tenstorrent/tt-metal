<!-- run 6949, 05:21 PST: 18 of 18 pairs made (PAIRS END made=18 bad=0, 05:19 PST); stills viewed of woman-vb-s43 (4 s, 9.5 s)
     and man-va-s44 (3 s, 8 s): labels right, both halves clean, 1280x366, 20.35 s with sound. In man-va-s44 the card's
     file moves the camera closer to the man than v1t does from the same noise (part of the fixed-frame sharpness and
     background difference is framing). Still open: the «VB» marks and the recommendation branch. -->
<!-- draft of result.json `message` (run 6940, 04:42 PST). Open: the VBench rows («VB» marks), the pairs check, the
     recommendation branch. Fill from /home/smarton/fasth3/data/voice-cardfile/table-all.md and verdict.json. -->
**ErosMax voice matching: the card's reference file against the served v1t file ([task #1756](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1756)). All rows are in.**

**Short answer.** The card's file takes the reference voice when the voice fits the person in the picture (man with the male voice, woman with the female voice): 5 of 6 clips reach the same-person bar of 0.68, against 1 of 6 with v1t. With a voice of the other gender neither file takes it. It costs no time (+0.04 s a clip). I did **not** hand the file to sulphur: the rule written before the first clip asks every line to hold on all four combinations, and two miss (the voice line on the two cross-gender combinations, the picture line on the man's picture). My recommendation is at the end.

**Rows** (reference jobs with sound as served: 6 forwards, one pass, 10 s, 1344x768, seeds 42 / 43 / 44, the same start noise for both files, tree [3dba04a274bc](https://github.com/tenstorrent/tt-metal/commit/3dba04a274bc), box yyz2-d30u08, two device jobs):

| combination | v1t, similarity to the reference voice | card's file | line said (11 words) | voice line |
|---|---|---|---|---|
| man, male voice | 0.685 / 0.535 / 0.620, 1 of 3 at 0.68 | 0.808 / 0.816 / 0.759, 3 of 3 | 11 / 11 / 11 both | holds |
| woman, female voice | 0.517 / 0.502 / 0.451, 0 of 3 | 0.680 / 0.698 / 0.654, 2 of 3 | 11 / 11 / 11 both | holds |
| man, female voice | -0.06 / 0.03 / 0.04 | 0.04 / 0.02 / 0.01 | 11 / 11 / 11 both | misses, neither file |
| woman, male voice | 0.05 / 0.00 / 0.06 | 0.08 / 0.11 / 0.12 | 11 / 11 / 11 both | misses, neither file |

- **No sound reference** (picture and seconds only): similarity to either voice near zero with both files, as it should be.
- **Seconds a clip**: woman's job card 13.31 s, v1t 13.27 s, +0.04 s (line 0.2 s). Man's job card 13.34 s, v1t 13.70 s, but v1t ran there while the host load was 112, so the woman's job is the clean read. Card's file with the same voice again: 13.34 s, 0.28 s over the plain first+last twin of 13.06 s (line 0.5 s). Sum check, card with a voice: 6 x 1.946 s + set-up 0.02 + prompt 0.34 + picture 0.07 + sound 0.06 + decode 1.20 = 13.36 s of 13.40 s, 0.04 s unnamed.
- **Sound's own quality**: no fault that only the card's file has (clipped share 0, noise floor lower). Its clips are 1 to 5 dB quieter, and after the line it says more made-up words (man, male voice: 20 / 30 / 14 words said against 11 / 33 / 20 with v1t).
- **Picture, woman (still camera)**: no measured miss. Still flicker lower than v1t on all 9 clips (0.21-0.25 against 0.25-0.32), sharpness within 2.2%, luma within 1.3 grey levels, background as stable (ratio 0.96 / 1.07 / 0.99, line 1.10). VBench imaging quality «VB woman iq card / v1t», motion smoothness «VB woman ms card / v1t»: «holds / misses».
- **Picture, man (moving camera)**: 22 measured misses of the card's file: sharpness at single frames 10 to 18% under v1t (8 cases), frame 120 darker by 2.4 to 5.1 grey levels (5 of 9 clips), flicker over v1t's on seed 43 (no sound: 2.10 against 1.52), background ratio 1.185 with the male voice (line 1.10; seed 44 alone 1.47). First and last frame match on all 18 clips. On the seed-44 stills I see no seam, band, colour shift, ghost, held frame or flash in either file; the two files move differently from the same noise, so part of the fixed-frame difference is pose. VBench imaging quality «VB man iq card / v1t», motion smoothness «VB man ms card / v1t»: «holds / misses».

**Hand-over**: none sent, by the rule. **Recommendation**: «branch A, VBench holds on both pictures: I would give sulphur the file for ErosMax reference jobs with sound anyway, for these reasons ... / branch B, VBench misses on the man's picture: not yet; first a second moving-camera picture ...».

**Pairs to play** (v1t left, card's file right, 1280 px, each plays twice: first v1t's sound, then the card file's): `/home/smarton/fasth3/private/voice-ref/cardfile/pairs/`, 18 files `<picture>-<arm>-s<seed>.mp4`; `README.md` beside them has the per-seed table. Start with `man-va-s44.mp4` (the worst background row) and `woman-vb-s43.mp4`.

**Load cost, should you place it** (40.2 GB file): disk 40.2 GB for the file plus 41.5 GB for its weight cache; host memory as a v1t worker (5.9 GB peak plus 33 GiB huge pages); a fresh process loads it in 14.6 s with the cache in memory and warms in 26 s. In sulphur's code no key picks a weight file per job kind for ErosMax today: both ErosMax twins map to v1t, so the place is the reference twin's entry (`h3-10eros-max-r2v` in `EROS_V1_FILES`), and a move between text and reference jobs then becomes a weight swap or a respawn instead of today's task swap. A swap inside a live worker was not run.

**Not run here**: the card's own settings ("8-12 steps", "an upscale pass ... is still optimal"; we run 6 forwards, one pass, as served). The card ([TenStrip/10Eros-Max](https://huggingface.co/TenStrip/10Eros-Max)) names no file for reference jobs with sound in its text, only in a commit message, and states no reference length, transcript or voice tag.
