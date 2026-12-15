import io, sys
F = "/home/smarton/fasth3/private/t1917/ROWS.md"
s = io.open(F, encoding="utf-8").read()
L = s.split("\n")
def find(prefix, start=0):
    for i in range(start, len(L)):
        if L[i].startswith(prefix):
            return i
    sys.exit("not found: " + prefix)
# 1 state note of this run, before "## lxr-fl"
i = find("## lxr-fl")
note = """State note of 04:40 PST 12-15 (run 7650): the route answered for all four boxes from about 04:20 PST. New since
04:05 PST: R3 is whole in the latent (forward 4 and the final latent, three ways); the fl107 half-precision bar has
forward 2; the ErosMax stream row has its half-precision bar, its device-against-half cell and the feed check
(job r5d, broker job 500: the fed rows read back bit-equal). Open, with times: fl107 half-precision bar forward 3
about 06:36 PST and forward 4 with the final latent about 11:11 PST; fl243 (the fp32 forward-1 file about
06:02 PST, then device job r6a, row about 06:20 PST if the route holds); R3's pixel row and the sheet's third
column (R3's decode ended 04:05 PST with 243 frames; the sheet job t1917-sheet3 runs since 04:32 PST).
""".split("\n")
L[i:i] = note
# 2 R3 table row 4 + final latent
i = find("| 4 | the run was at block 14 of 50")
L[i:i+1] = [
 "| 4 | 0.8767 / 0.497 (0.9999 0.9235 0.7718 0.9614 0.9993) | 0.8782 / 0.493 (0.9999 0.9249 0.7805 0.9556 0.9990) | 0.9308 / 0.371 (0.9999 0.9576 0.8775 0.9725 0.9996) |",
 "| final video latent | 0.7517 / 0.704 (0.9999 0.8466 0.5283 0.9253 0.9989) | 0.7538 / 0.699 (0.9998 0.8491 0.5458 0.9128 0.9984) | 0.8634 / 0.521 (0.9998 0.9170 0.7524 0.9470 0.9994) |",
]
i = find("Files: fw-r3-forward2.txt, fw-r3-forward3.txt.")
L[i:i+1] = [
 "Forward 4: sound model output half precision 0.9311 / 0.372, device 0.8931 / 0.462, device against half precision",
 "0.9002 / 0.446; inputs of forward 4: video half precision 0.9868 / 0.163, device 0.9869 / 0.162; sound half",
 "precision 0.9706 / 0.242, device 0.9171 / 0.408.",
 "R3's run ended on yyz2-c21u08 at 04:05 PST 12-15 (243 frames decoded). Its pixel row (raw decode against the fp32",
 "run) is written by the sheet job to pix-r3-half.txt and note-pix-r3.txt.",
 "Files: fw-r3-forward2.txt, fw-r3-forward3.txt, fw-r3-forward4.txt.",
]
# 3 sheet section
i = find("column once R3 has decoded its clip")
L[i] = "column (R3 decoded its 243 frames by 04:05 PST 12-15; the sheet job t1917-sheet3 copies them and rebuilds the sheet since 04:32 PST 12-15). Built by `tt-project/t1917/sheet1917.sh`."
# 4 fl107 forward 2
i = find("| 2 | 0.9933 / 0.116 (0.9999 0.9978 0.9931 0.9909 0.9996); input 1.0000 / 0.008 | about 10:50 PST")
L[i] = "| 2 | 0.9933 / 0.116 (0.9999 0.9978 0.9931 0.9909 0.9996); input 1.0000 / 0.008 | 0.9964 / 0.085 (1.0000 0.9996 0.9956 0.9956 0.9999); input 1.0000 / 0.005 | 0.9922 / 0.124 |"
i = find("| 3 | 0.9921 / 0.125")
L[i] = "| 3 | 0.9921 / 0.125 (0.9999 0.9975 0.9913 0.9901 0.9995); input 0.9998 / 0.022 | about 06:36 PST 12-15 (block 26 of 50 at 04:24 PST) | |"
i = find("| 4 | 0.9897 / 0.143")
L[i] = "| 4 | 0.9897 / 0.143 (0.9998 0.9960 0.9884 0.9876 0.9992); input 0.9977 / 0.067 | about 11:11 PST 12-15, with the final latent | |"
i = find("Sound: forward 1 device 0.9958 / 0.092, half precision 0.9983 / 0.059; forward 2 device 0.9926 / 0.122;")
L[i] = "Sound: forward 1 device 0.9958 / 0.092, half precision 0.9983 / 0.059; forward 2 device 0.9926 / 0.122, half precision 0.9873 / 0.159, device against half precision 0.9837 / 0.181; forward 3 device"
# 5 fl243
i = find("fp32 forward 1 on yyz2-d35u02 after the ErosMax runs")
L[i] = "fp32 forward 1 on yyz2-d35u02 after the ErosMax runs: block 22 of 50 at 04:26 PST 12-15, file about 06:02 PST; then device job r6a"
# 6 erosmax
i = find("| authors' half precision against fp32 | after the bfloat16 file")
L[i:i+1] = [
 "| authors' half precision against fp32, video | 0.9989 / 0.046 (1.0000 0.9994 0.9986 0.9990 0.9999) |",
 "| authors' half precision against fp32, sound | 0.9999 / 0.011 |",
 "| device against the authors' half precision, video | 0.9942 / 0.107 (0.9995 0.9968 0.9924 0.9951 0.9991) |",
 "| device against the authors' half precision, sound | 0.9993 / 0.039 |",
]
i = find('The file\'s "input" row (video -0.0001 / 1.414')
j = find("Files: r5b-forward1.txt, r5b-rows.txt, r5a-rows.txt.", i)
L[i:j+1] = """The file's "input" row (video -0.0001 / 1.414, sound -0.0004 / 1.413) is not the fed tensor: it sets the device's
own start noise, recorded before the feed, beside the fp32 run's input, and this CPU run has its own noise.
Feed check (job r5d, broker job 500, 04:23 PST 12-15, r5b again with a readback): the rows the device held after
the feed, read back, are bit-equal to the authors' fp32 input as bfloat16: video 32,256 rows, PCC 1.0, rel RMS 0.0,
sha256 d8dcba9fca1b3f5e on both sides; sound 810 rows, PCC 1.0, rel RMS 0.0, sha256 ea75c88f05b409b8 on both
sides. The same job reads the device's own noise against the CPU's at -0.000085 and its forward-1 video output at
0.993759 (r5b: 0.9938). The feed took. (A hosts note of 04:24 PST said job r5d carried no feed check: wrong, the
sender had read a cut copy of the rows file; the pass row is in r5d-threeway.txt.)
Files: r5b-forward1.txt, r5b-rows.txt, r5a-rows.txt, r5d-threeway.txt, note-r5d.txt, note-r5-half.txt.""".split("\n")
i = find("CPU runs on yyz2-d35u02 since 23:31 PST 12-14")
L[i] = "CPU runs on yyz2-d35u02 since 23:31 PST 12-14: fp32 forward 1 read 00:33 PST 12-15, the bfloat16 one read by 04:20 PST."
# 7 reading
i = find("## First-pass reading")
R = """## First-pass reading (state of 04:40 PST 12-15; no verdict, the diagnosis is ltx-rt-mac's)

The order names three readings: (a) one forward is off, (b) the error builds, (c) the job is as far in the authors'
own half precision. What the rows fit:

- lxr-fl video: reading (c), at all four forwards and at the final latent. The authors' own half-precision run is
  as far from their fp32 run as the device is (forwards 1-4: 0.8530, 0.8699, 0.8760, 0.8767 against the device's
  0.8478, 0.8703, 0.8775, 0.8782; final latent 0.7517 against 0.7538), in the same latent frames (the middle span
  lowest in both: 0.53 and 0.55 at the final latent, first and last latent frame 0.998 or more in both). The device
  and the half-precision run are not much nearer to each other (0.9167, 0.9205, 0.9286, 0.9308; final 0.8634) than
  each is to fp32: three runs of one job that each end somewhere else, not two that agree against a third.
  What this does not show: that the device computes what bfloat16 on the CPU computes. A device fault smaller than
  what half precision already does to this job would not be seen in these rows.
- lxr-fl, reading (b) "the error builds": the video rows do not fit it. Free-running, the device reads 0.8478,
  0.8703, 0.8775, 0.8782: the distance is there after forward 1 and does not grow per forward. The latent does
  move further with each step (final 0.7538), in the half-precision run by the same amount (0.7517).
- lxr-fl, reading (a) "one forward is off": with the CPU's input fed in, forwards 2-4 read 0.9973, 0.9993, 0.9997
  and only forward 1 reads 0.8478. Forward 1 has the same input in both runs (the same noise), and the authors'
  half-precision run is as far at that forward (0.8530). A free forward 2 starts 0.9998 from the CPU's input and
  reads 0.8703: the job multiplies a small input difference about 23 times at that step.
- lxr-fl sound: not covered by reading (c). The device is further from fp32 than the half-precision bar at every
  forward: 0.9725 against 0.9923, 0.8812 against 0.9611, 0.8515 against 0.9316, 0.8931 against 0.9311; its sound
  input of forward 4 reads 0.9171 against the bar's 0.9706.
- lxr-fl in pixels: the device clip and the fp32 clip agree at the first and last picture (42.5 and 43.0 dB) and
  differ most in the middle (14.2 dB at frames 60 and 120); both are sharp and whole, the motion differs. The same
  row for the half-precision run comes with the sheet job (pix-r3-half.txt).
- Prompt embeddings: the device's differ from the fp32 run's on some rows (135 of 2288 under 0.9), and so do the
  authors' own in bfloat16 (104 of 2288). Feeding the CPU's embeddings to the device moves forward 1 of lxr-fl from
  0.8478 to 0.8484 (R2 table): the embeddings do not set that distance.
- fl107 (no reference), video: near fp32, and no later forward is off: fed the CPU's input, forwards 2-4 read
  0.9995, 0.9997, 0.9997 (rel RMS 0.031, 0.023, 0.024). Free-running the rows go 0.9954, 0.9933, 0.9921, 0.9897
  (rel RMS 0.096 to 0.143; final latent 0.9852 / 0.172): a slow build, most of it in the last two steps and in the
  middle and late latent frames. Here reading (c) covers only part of the distance: the device is further from
  fp32 than the half-precision bar at both forwards that have a bar (rel RMS 0.096 against 0.058 at forward 1,
  0.116 against 0.085 at forward 2: 1.7 and 1.4 times), and about as far from the half-precision run (0.108, 0.124)
  as from fp32. The bar for forwards 3-4 and the final latent comes with the twin (about 06:36 and 11:11 PST
  12-15), so how much of the build is the job's own in half precision is open.
- fl107 sound: free-running it drops at forwards 3 and 4 (0.9958, 0.9926, 0.9589, 0.9533; final sound latent
  0.9326 / 0.364); fed the CPU's input it does not (0.9958, 0.9916, 0.9958, 0.9984). At forward 2 the device's
  sound is nearer to fp32 than the half-precision bar (0.9926 against 0.9873). Sound is the part that builds when
  free-running, in both jobs.
- erosmax-stream, forward 1 of the small pass, fed the fp32 input (feed proven bit-equal by job r5d): the device
  reads 0.9938 / 0.112 (video) and 0.9992 / 0.040 (sound), the half-precision bar 0.9989 / 0.046 and
  0.9999 / 0.011, the device against the half-precision run 0.9942 / 0.107. Near fp32, like fl107 at forward 1,
  but the device is 2.4 times as far as the bar in the video and 3.6 times in the sound: reading (c) does not
  cover that part. One forward only; forwards 2-4 of this recipe have no CPU row.
- fl243: no row yet (the fp32 forward-1 file about 06:02 PST 12-15, then device job r6a).
- Across the three jobs at forward 1 (same or fed input), rel RMS of the device | of the half-precision bar:
  lxr-fl 0.553 | 0.545; fl107 0.096 | 0.058; erosmax-stream 0.112 | 0.046. The job with reference pictures is the
  one that is far, in the authors' half precision as on the device. The two jobs without reference pictures are
  near, and there the device has a distance of its own of about 0.1 rel RMS that the half-precision run of the
  authors' code does not have. In lxr-fl a distance of that size would sit under the 0.55.""".split("\n")
L[i:] = R
io.open(F + ".tmp", "w", encoding="utf-8").write("\n".join(L) + "\n")
