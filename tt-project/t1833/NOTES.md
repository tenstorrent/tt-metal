# t1833: split recipe with a voice: the 0.10 s between forwards a clip pays when its references change

Continues task 1824 (rows: /home/smarton/fasth3/data/split-voice-newrefs/README.md, out1824/nr1).

## Verdict rule (written 21:26 PST 12-13, before the job)

Confirmed when the mean time between forwards of the changed-reference kinds is 0.06 s or more above the
steady kind AND above the steady kind's spread (largest minus smallest of the steady rows). Otherwise: not
confirmed. The rule is applied per kind (kept voice swapped, kept pictures swapped, new pictures) and to all
changed-reference rows together; the verdict line names both. Time between forwards =
denoise span - forwards - upscale, as task 1824 measured it; set-up before the first forward of each stage
(small pass, full pass) is given apart from the rest.

## Job (one, at most 600 s, body 570 s) on yyz2-d30u08 through its broker

Route: tt-buddy's broker answers on the box since 21:20 PST (update of 21:17 PST: no direct job, no queueing on
the lock). `tt-device-mcp run-bg -t 600 --preemptable`, TT_METAL_HOME in the job env.
Tree tree-9d749251aa44, build-a29b7b89691c, ErosMax card ref2va file, 10 s 1344x768, keys
MINIMAX_H3_SAMPLER=lcm MINIMAX_H3_LOWRES_STEPS=2 MINIMAX_H3_LOWRES_SCALE=2/3 MINIMAX_H3_LOWRES_UPSCALE=learned
MINIMAX_H3_REFINE_STEPS=2.

Plan (job.procs): card process, 16 clips after the warm_split_voice warm-up (no compile in a measured clip:
each row carries its compile count), then the plain twin (8 tokens, first a warm-up).
Kinds by position in the card process: 1 all new (not a row of a kind); 2, 4, 6, 15, 16 steady; 3 new voice;
5, 9, 12 new pictures (voice as before); 7, 10, 13 kept voice swapped (pictures as before); 8, 11, 14 kept
pictures swapped (voice as before). Plain twin: steady and new pictures alternate (3 new-picture rows).
Known confound: the prompt comes with the picture set, so each picture change also changes the prompt.

## Code read (pipeline_minimax_h3.py at 9d749251aa44; copy: split-voice-newrefs/code/)

Candidate cause, to be checked by the job's counters: `_denoise` rebuilds the per-rung device state (RoPE
tables + metadata 5126-5130, row / assembly index tables 5185-5209) when `shape_key` (5113-5124: layout digest,
rung, condition spec, caps, targets) differs from the single shape the rung holds (`_BucketState.holds`, 565).
The layout digest moves with the prompt's token count and the voice's row count, not with picture content.
`_index_shape_key` (5217) is one key for the whole pipeline, so it misses at each stage of every clip.
Condition rows (5135-5151) and target rows (5231-5242) are uploaded every clip in each stage (no check).
Nothing is traced or compiled again because of references.

## State

- 21:26 PST: notes written; kit (drive1833.py, job1833.sh, stage1833.sh, send1833.sh, read1833.py, job.procs)
  being made from task 1824's. Nothing staged or sent yet.
