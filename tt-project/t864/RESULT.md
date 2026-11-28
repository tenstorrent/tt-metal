#864, joining of decoded clips in the H3 VAE decode: all four checks pass (CPU tests, host bench, 6 s and 10 s on the device), frames identical. The fix is commit 1cdb067a3e4 on branch ttp/t864-h3-vae-decode-join-the-decoded-chunks-th, on the ltx-rt tip 98bac7b10f3. It is not on ltx-rt yet: the independent review lands it after one e2e on that head. The 10 s device check (blx04 job 894) ended 16:35 PST 11-27.

What changed: seams are cross-faded frame by frame through two scratch frames kept per joining thread, the joining threads live as long as the process, and the output buffer for the request's clip length is mapped when the request starts. On by default, no new switch (no test showed a case that needs one). H3_VAE_ASSEMBLE_BESIDE_DECODE works as before. LTX code is untouched. The 'VAE decode profile' log line now also carries page faults and system time.

Per request, joining time (10Eros-Max t2va, 1344x768, 4 forwards):

| | 6 s clip | 10 s clip |
|---|---|---|
| before, a worker's first request (old code, #851) | about 1.2 s (median) | 4.02 s in job 894 (the old joining's first decode in the process: 251,104 page faults, 6.9 s system time) |
| before, later requests (old code, #851) | 0.07-2.58 s, median 0.50 s | 0.09 s when it did not stall, 0.8-2.4 s when it did |
| after, a worker's first request | 0.022 s | 0.024 s |
| after, later requests | 0.011-0.013 s | 0.012-0.013 s |

Decode on the device, parts apart (6 s: job 888, 15:54-15:56 PST, box load 45-48; 10 s: job 894, box load 75-88; the process's first two decodes are the two whole requests, one more decode dropped before the pairs):

| | device part | joining | decode total |
|---|---|---|---|
| 6 s, after, first request | 1.37 s (compiles) | 0.022 s | 3.20 s (compiles, first readback 1.46 s) |
| 6 s, after, later request | 0.46 s | 0.012 s | 0.79 s |
| 6 s, same latents, old joining (5) | 0.43-0.46 s | 0.024-0.026 s | 0.80-0.81 s |
| 6 s, same latents, new joining (5) | 0.42-0.44 s | 0.011-0.013 s | 0.79-0.80 s |
| 10 s, after, first request | 4.37 s (compiles) | 0.024 s | 7.78 s (compiles, first readback 2.86 s) |
| 10 s, after, later request | 0.81 s | 0.013 s | 1.27 s |
| 10 s, old joining, its first decode (dropped) | 0.73 s | 4.02 s | 5.30 s |
| 10 s, same latents, old joining (5) | 0.71-0.77 s | 0.025-0.043 s | 1.27-1.29 s |
| 10 s, same latents, new joining (5) | 0.69-0.71 s | 0.012-0.013 s | 1.26-1.28 s |

Page faults per decode, whole process (median of 5): 6 s 20,826 old, 8,326 new; 10 s 29,659 old, 8,048 new. System time per decode: 6 s 0.36 to 0.24 s; 10 s 0.52 to 0.38 s.

Joining alone on the host (no device, blx04 under load 33-38, 12 joins per case, served path):

| clip | before: first two | before: later, median (min-max) | after: first two | after: later, median (min-max) |
|---|---|---|---|---|
| 6 s | 4.72, 2.96 s | 3.04 s (0.35-6.18) | 0.105, 0.078 s | 0.089 s (0.079-0.145) |
| 10 s | 5.76, 0.36 s | 3.98 s (0.40-7.88) | 0.172, 0.137 s | 0.149 s (0.131-0.206) |

Page faults per join there: 111,000-121,000 before, 0 after (about 1,900 on a process's first join). System time per join: 1.5-3.5 s before, 0.00 s after.

Identical frames: on the device all 22 decodes (11 per clip length: 6 with the old joining, 5 with the new) compare equal array to array and have the sha256 of the whole clip's frames (6 s 45780c18..., 10 s c84c1d26...). On the host every bench call, before and after, gives the same sha256. The unit test checks 6, 9 and 14 chunks with a short last chunk against the old whole-seam blend, exactly, for uint8 and a non-uint8 type.

What the device jobs show and what they do not: once warm, the old joining mostly did not stall in the back-to-back loops (0.025-0.043 s), so the steady gain there is only about 0.013 s a decode. The gain is the stalls that are gone: the old joining's 4.02 s first decode at 10 s in job 894, #851's whole-request numbers, and the host bench under load. I ran no whole requests with the old joining (no new arms, as ordered).

Reconcile, 10 s (job 894, second clip, new joining): whole clip 9.420 s = text encoder 0.369 + 0.040 between stages + denoise 7.666 + audio 0.057 + VAE 1.288, residue 0.001 s. Denoise 7.666 = set-up before the first forward 0.132 + 4 steps x 1.875 (7.500) + 0.034 after the last step. VAE 1.288 = device 0.813 + readback 0.091 + readback wait 0.238 + joining 0.013 + host prep, upload and tiling 0.111 + 0.007 unnamed in the profile + 0.015 outside it.

Reconcile, 6 s (job 888, second clip, new joining): whole clip 5.426 s = text encoder 0.229 + 0.022 between stages + denoise 4.322 + audio 0.046 + VAE 0.797 + 0.009 after it. Denoise 4.322 = set-up 0.120 + 4 steps x 1.045 + 0.023 after the last step. VAE 0.797 = device 0.463 + readback 0.053 + readback wait 0.219 + joining 0.012 + host prep, upload and tiling 0.040 + 0.010 unnamed.

Gap: this 10 s clip (4 forwards, dense) took 9.42 s whole in job 894 against the 3.7 s target, 5.7 s away; the decode is 1.29 s of that and joining 0.013 s. This change removes stalls (about 0.5 s per served request on average in #851's served data), not steady time. The other open cuts and their seconds are in the gap table of task #879.

Left open, as a follow-up: the readback wait (0.18-0.28 s per decode at 6 s, 0.26-0.42 s at 10 s, old and new alike) does not allocate on the Python side, its output buffer is already reused; the process still takes 3,000-15,000 page faults per decode, and a process's first decode pays 1.5-2.9 s in that wait (225,000-280,000 page faults).

Two device jobs instead of one: with warm-up off the audio decoder refuses a second clip length in one process, so each length ran as its own job (888 for 6 s, 894 for 10 s).

Tests run by exact id (CPU, 71 passed): models/tt_dit/tests/models/minimax_h3/test_temporal_stream_minimax_h3.py::test_assembled_frames_are_the_whole_seam_blend (6 cases), test_vae_decode_stream_minimax_h3.py::test_reserve_decode_output_maps_the_size_the_decode_assembles (2 cases), test_vae_profile_minimax_h3.py::test_log_carries_page_faults_and_system_time, and the existing H3 VAE host tests of those three files and their neighbours. The project's checks pass on 1cdb067a3e4 (4 checks).
