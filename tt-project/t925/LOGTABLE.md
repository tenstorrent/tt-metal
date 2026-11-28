# t925 first table: the 10 s 1344x768 10Eros-Max clip by stage, from existing logs (no device job)

Sources: blx04 job 927 (#857, `/home/smarton/fasth3/data/t857/out_land2/`, 8 forwards, ltx-rt 006e48b30d3, host load
81-85) and #875's 4-forward cell (`/home/smarton/fasth3/data/t875/table-eros243f4.txt`, ltx-rt 98bac7b10f3, host load
48-61, 420-429 GB free). Seconds per clip; steady clips only (an arm's first clip left out).

## Parts outside the steps and the video decode

| part | 8 forwards (job 927) | 4 forwards (#875) | what it is |
|---|---|---|---|
| text encode | 0.21-0.25 (0.229) | 0.20 | Qwen encoder on device, every request, 273 tokens padded to 512; no reuse |
| set-up before step 1 (preamble) | 0.085-0.097 | 0.10 (0.06-0.12) | bucket and routing, prompt projection pass, latent row padding and uploads |
| first step beyond a steady step | 0.00 | 0.00 | pipeline's own log: first step 1.7 s = steady 1720-1725 ms |
| host gap between steps | inside the step (not split) | inside the step | scheduler update, sigma upload, one sync: needs the timing job |
| end of denoise to decode start | 0.013 | 0.01-0.02 | latent readback to host, unpatchify |
| audio decode | 0.056-0.058 | 0.06 | on device, before the video decode, not overlapped |
| other (schedulers, noise draw, return) | 0.031-0.036 | 0.04-0.05 | host |
| gap between requests | 0.002-0.03 | - | not in the clip time |
| **total** | **0.42-0.45** | **0.42-0.45** | same at 8 and 4 forwards |
| low-res first steps: switch to full size | - | +0.21-0.22 | a second preamble (measured #875: set-up 0.32 against 0.10) |

The driver's first "step" (section start to first step event) is 1.810-1.822 s against 1.721-1.729 s steady: the
0.085-0.097 s difference is the preamble, not a slower forward. After a switch of settings the first forward is
0.2-0.3 s longer (2 programs compiled); on a cold process the preamble is 1.3 s and the first step 4.1 s.

## Reconcile

- 8 forwards, default s2: 15.519 = text 0.229 + (preamble 0.085 + 8 x 1.725 = 13.887) + denoise other 0.013 +
  audio 0.056 + video decode 1.302 + other 0.031. Residue 0.001.
- 4 forwards dense (#875): 9.48 = text 0.20 + set-up 0.10 + forwards 7.56 + denoise other 0.02 + audio 0.06 +
  decode (device 0.77 + joining 0.23 + other 0.50) + other 0.04. Residue 0.00.

## Job 927's unexplained 2.5-3.5 s (matmul switches off: 19.05 and 20.07 s against 15.95 and 15.52 s)

| clip | whole | text | denoise | audio | video decode | of it joining (`blend`) | other | load, free GB |
|---|---|---|---|---|---|---|---|---|
| default s1 | 15.945 | 0.248 | 13.921 | 0.058 | 1.681 | - | 0.037 | 81, 14.4 |
| default s2 | 15.519 | 0.229 | 13.901 | 0.056 | 1.302 | - | 0.031 | 84, 22.5 |
| off s1 | 19.052 | 0.206 | 14.969 | 0.056 | 3.787 | 2.28 | 0.034 | 82, 7.0 |
| off s2 | 20.067 | 0.215 | 14.920 | 0.056 | 4.840 | 3.44 | 0.036 | - |
| mid s1 | 23.041 | 0.212 | 14.588 | 0.056 | 8.150 | 6.87 | 0.035 | - |

The denoise differs by 1.02-1.07 s (the matmul gain, as #857 reported). All of the rest, 2.1-3.5 s, is the video
decode, and inside it the host joining of the decoded chunks (2.28 and 3.44 s against about 0.02 s steady), with
host memory down to 6-16 GB free and load above 80. It is the known clip-join cost under host load (#851, #897,
#898; fix 1cdb067a3e4 is not on ltx-rt), not a new part: text, audio and other are the same in every arm.

## What this says about the missing 0.7-1.0 s

The parts outside the steps and the video decode total 0.42-0.45 s (0.63-0.67 s with the low-res switch), so they
cannot hold all of it. Cuts in sight: text embedding reuse for a repeated prompt (0.20-0.23 s), audio decode
beside the video decode (0.056 s), set-up beside the text encode (up to 0.09 s), the low-res switch (0.21 s, to be
sized). The timing job splits what the logs do not: host and device share of the text encode, the preamble's
parts, the per-step host gap, end of denoise to first decoded frame.
