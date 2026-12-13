# Task 1776: device jobs for "the audio decoder keeps the trace of each clip length"
- `drive1776.py`: the pytest driver (runs on both trees). One model load, the plan's clips in order; each clip record has pid, process start, `lengths_before`, the hashes (frame 0, all frames, sound, noise), the vocoder's traces, device DRAM/trace memory, RSS, load1.
- `job1776.sh`: runs the driver on the box under `env -i`, budget 150..570 s. Exit 0 done, 7 send again, 6 failed, 75 busy, 76 soak, 4 chips, 3 a file is missing.
- `send1776.sh stage <box> <commit> [voice]` / `send <box> <commit> <tag> <budget> <label> <plan>`: occupancy, `ttp lock --timeout 600`, stage `tree-<commit>` (hard-link copy of the box's 3dba04a274bc tree + the commit's files), warm-cover, the job detached, results copied back.
- `chain1776.sh <model> [main|voice]`: the jobs of one model in order; 7 or 75 = wait 60 s and send again (at most 20 sends), any other failure stops the chain. A third word `plans` prints the plans without a device.
- `read1776.py <out dir>...`: per-clip rows, then L1 (decode seconds on a length change), L2 (memory), L3 (hashes between arms and repeats), L4 (steady). Example: `python3 tt-project/t1776/read1776.py /home/smarton/fasth3/data/audio-traces/out/lx-*-served`.

Commands (before = tree 4faae95565f6, after = tree fbda14f1b271):

    bash tt-project/t1776/chain1776.sh lightx2v          # yyz2-c21u08: lx-before-a, lx-after-a, lx-after-b
    bash tt-project/t1776/chain1776.sh erosmax           # yyz2-d30u08: em-before-a, em-after-a
    bash tt-project/t1776/chain1776.sh erosmax voice     # yyz2-d30u08: em-before-v, em-after-v
    BOX=yyz2-d30u08 bash tt-project/t1776/chain1776.sh lightx2v voice   # lx-before-v, lx-after-v (without BOX: yyz2-c21u08; the job ends 3 if the voice weights are not there)

Results: `/home/smarton/fasth3/data/audio-traces/out/<label>/` (results.jsonl, setup.jsonl, clips; no .yuv); logs `.../audio-traces/jobs/<tag>.log`; `chain.log` and `chain.state` (finished labels) in `.../audio-traces/`. Voice clips are a plan of their own: the pipeline's task (ref2va) is fixed when it is built, so one process cannot make both kinds.
