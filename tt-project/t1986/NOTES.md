# Task 1986: ErosMax fast on the device from the authors' start noise (Momo, seed 42), sound kept

State at 10:23 PST 12-16 (run 7992):
- Kit committed (38469a508723): drive1986.py, run1986.sh, chain1986.sh, blx04-submit.sh (template copy), env1986.yaml, unset.inc.
  Staged on blx04 at /home/smarton/fasth3/data/t1986/{job,in,out,cwd,tmp} (ledger #11112).
- Box: blx04 (yyz2-c21u08's ErosMax file was removed by task 1940; no staging there again).
- Chain launched 10:18 PST: `ttp detach t1986-chain` (rc file state/runs/7992/t1986-chain.rc). The submit is refused while
  another owner's job waits in blx04's queue (users first); the chain retries every 30 s by itself. Log:
  /home/smarton/fasth3/data/t1986/chain.log, steps in chain-steps.log, done marker chain.done.
- Job output: /home/smarton/fasth3/data/t1986/out/v1t/ (audio-p31-s42.npy raw vocoder output, clip-p31-s42.mp4,
  done-p31-s42.json with draws, stages and noise_same_as_t1940).
- Pre-read lines sent as a note before the read (never rewritten): 'same' within 1.5 dB whole and both bands of the authors'
  rows on record (-17.0 whole, -14.9 at 1-2 kHz, -13.8 at 2-4 kHz); 'departs' over 3 dB above in any; between: say so and
  name the next read (audio latents per step against the authors'), not started.
- Finding before the read: as served (tree c43101b15110, _denoise_refine) the sound is the first (small) pass's; the authors'
  workflow refines the sound in pass 2 (authors' p1 against p2 audio latent PCC 0.9034). The authors' rows on record are
  after pass 2. The same-stage side is the authors' pass-1 latent: decoded with dec1986.sh to
  yyz2-c31u02:/mnt/raid/smarton/fasth3-t1735/t1986/authors-p1-dec/erosmax-fast-authors-p1-momo-s42-denorm.npy
  (peak 0.9414, rms 0.1075).
- Same noise: the first draw's audio noise sha16 must be 0373310fab9b8f55 (task 1940's device noise, which converted is
  bit-equal to the authors' p1-noise-audio.npy, max abs diff 0.0).

Rows before the device read (10:24 PST, authors' code on CPU, read name authors-erosmax-p1, data/t1981/reads/authors-erosmax-p1):
- authors after pass 2 (on record): -15.33 LUFS, peak -0.09, side/mid -16.95 whole, -14.92 at 1-2 kHz, -13.78 at 2-4 kHz, 10 of 10 words (0.92)
- authors after pass 1 (new):      -16.41 LUFS, peak -0.52, clipped 0, >=0.9: 7, flat 0.0017, side/mid -11.54 whole, -10.71 at 1-2 kHz,
  -7.55 at 2-4 kHz, lr_corr 0.870, 10 of 10 words (0.83). So the authors' own pass 2 cuts the disagreement by 5.4 / 4.2 / 6.2 dB.
- blx04 queue at 10:24 PST: task 1971's job 122 runs, sulphur's job 123 waits; my submit is refused until no other owner's job waits.
- After the job: `bash tt-project/t1986/read1986.sh` does step 2 and 3 below in one go.

- 10:25:23 PST: blx04 broker job 124 submitted (behind sulphur's job 123, which was running). When the chain ends it writes
  chain-steps.log and chain.done. Then `bash tt-project/t1986/post1986.sh` (latents beside the authors' with cmp1986.py, the read,
  the pair copy; output in /home/smarton/fasth3/data/t1986/post.log). cmp1986.py was checked on task 1940's device record: it gives
  the PCC 0.9687 on record for the device's audio rows after the small pass against the authors' pass-1 latent.

Next steps, in order:
1. When chain.done exists: read out/v1t/done-p31-s42.json (noise_same_as_t1940, stages), the job's seconds from run-*.log.
2. Read: bash tt-project/t1981/stage-read1981.sh authors-erosmax-same 32000 \
   --pair erosmax-fast-authors-vs-device-momo-s42=erosmax-fast-authors-momo-s42,erosmax-fast-device-momo-s42 \
   --pair erosmax-fast-authors-p1-vs-device-momo-s42=erosmax-fast-authors-p1-momo-s42,erosmax-fast-device-momo-s42 \
   erosmax-fast-authors-momo-s42=remote:/mnt/raid/smarton/fasth3-t1735/t1981/authors-erosmax-dec/erosmax-fast-authors-momo-s42-denorm.npy \
   erosmax-fast-authors-p1-momo-s42=remote:/mnt/raid/smarton/fasth3-t1735/t1986/authors-p1-dec/erosmax-fast-authors-p1-momo-s42-denorm.npy \
   erosmax-fast-device-momo-s42=/home/smarton/fasth3/data/t1986/out/v1t/audio-p31-s42.npy
   then python3 tt-project/t1981/tab1981.py /home/smarton/fasth3/data/t1981/reads/authors-erosmax-same/read.jsonl
   Count the 10 words of the Momo line by hand ("Stop it, you're gonna make me... no, I'm already blushing!").
3. Pair and each side alone to /home/smarton/fasth3/private/audio-same-noise/ (a = authors, b = device, one loudness).
4. bin/fasth3-box-hours add blx04 1986 <s> <what>; note 'ROWS audio authors against device, ErosMax fast, same noise';
   ttp obligation progress / receipt o1043 --milestone erosmax-same-noise-read; tp-commit --check; result.json with message.
