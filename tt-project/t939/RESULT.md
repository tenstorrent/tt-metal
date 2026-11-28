# #939 (continues #903): H3 VAE yuv readback, old against new on blx04

Written 2026-11-28 about 01:35 PST by run 3387. 10Eros-Max as served (t2va, yuv420, 1344x768, warmup off),
4 forwards, one model load per process, blx04's broker, preemptable jobs of at most 600 s.

## The change

`MiniMaxH3Vae` gives its yuv readback a dict of host tensors (`vae._host_planes`), so each canvas of a decode
reads into the host memory the canvas before it used, instead of new memory that is zeroed and page-faulted
first. On by default; `vae._host_planes = None` is the old path. LTX callers pass nothing and are unchanged.

Code head b87c0f5f5f0 on origin/ltx-rt 3a8e260ebf2: f11afab3e39 (the reuse), 4bca746ff82 (a kept-tensor read
gives its result once), b87c0f5f5f0 (the tensors are dropped at each decode's end).

## Verdict

- Clip time saved: **0.00 s**. Steady decode at 10 s: 1.267 s old, 1.268 s new (first head, job 024);
  1.270 s old, 1.270 s new (fixed head, job 029). At 6 s: 0.795 s both (job 021).
- Frames: identical to the old path's in every decode (sha256 of the yuv frames), both heads, both lengths.
- Page faults a decode at 10 s, fixed head (tensors kept within a decode): 1,654-29,635 old (median 7,071),
  0-9,727 new (median 1,378); kernel time a decode 0.414 s old, 0.203 s new (medians). First head (kept from clip
  to clip): 7,109-13,616 old (median 11,356), 0-134 new (median 0); kernel time 0.427 s old, 0.163 s new. At 6 s
  (first head): 5,516-15,067 old, 0-5 new.
- Host tail of the readback (the VAE's profile sync on, so the chips' time is counted apart): 0.010 s old,
  0.009 s new at 10 s; 0.008-0.009 s old, 0.011-0.015 s new at 6 s. Under the 0.06 s bound on both paths: there
  is no host time left to cut here.
- First decode after start (one sample each): no gain that stands out of the spread between jobs. 10 s: 2.72 s
  old (53,265 faults), 2.66 s new (40,230) in job 024; 4.35 s old (102,630), 4.44 s new (94,745) in job 029
  (host load 44-70). 6 s: 3.46 s old (74,137), 2.76 s new (55,276) in job 021. #864 job 894's 7.78 s first decode
  at 10 s did not come back on either path, so it was not a readback cost.
- Against #864's numbers (jobs 888, 894): its "readback wait" of 0.23-0.28 s (6 s) and 0.335-0.418 s (10 s) is
  the host waiting on the last reads' events while the chips still compute. Here that wait (`readback_join`)
  is 0.342-0.412 s old and 0.318-0.417 s new at 10 s; with sync on, `device` grows from 0.69-0.75 s to 1.18 s
  and the wait falls to 0.009-0.010 s.

## The abort at the mesh close (first head) and the fix

On f11afab3e39 the tensors were kept from clip to clip. Both jobs' new-first processes then aborted when the
mesh device closed (rc 134), while the jobs themselves ended 0 because the driver's output files were complete:

    out/len10/run.log:498  TT_FATAL: cq_id 0 is out of range (assert.hpp:104)
    out/len10/run.log:500  TT_FATAL @ tt_metal/distributed/mesh_device.cpp:1002: id < mesh_command_queues_.size()
    out/len10/run.log:659  [t903] first=new rc=134 ok=1 lines=6 job_s=94

The aborted process's last 20 log lines (out/len10/run.log 640-659; `Fatal Python error: Aborted` is line 602,
the lines between are the Python stack of the pytest session's teardown):

    Thread 0x00007abbe17ee640 (most recent call first):
      File "/home/smarton/.local/share/uv/python/cpython-3.10.19-linux-x86_64-gnu/lib/python3.10/threading.py", line 324 in wait
      File "/home/smarton/.local/share/uv/python/cpython-3.10.19-linux-x86_64-gnu/lib/python3.10/threading.py", line 607 in wait
      File "/home/smarton/fasth3/tt-metal/python_env/lib/python3.10/site-packages/tqdm/_monitor.py", line 60 in run
      File "/home/smarton/.local/share/uv/python/cpython-3.10.19-linux-x86_64-gnu/lib/python3.10/threading.py", line 1016 in _bootstrap_inner
      File "/home/smarton/.local/share/uv/python/cpython-3.10.19-linux-x86_64-gnu/lib/python3.10/threading.py", line 973 in _bootstrap
    
    Current thread 0x00007ac726529740 (most recent call first):
      File "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t764/ttnn/ttnn/distributed/distributed.py", line 694 in close_mesh_device
      File "/home/smarton/fasth3/data/t903/tree/conftest.py", line 676 in mesh_device
      File "/home/smarton/fasth3/tt-metal/python_env/lib/python3.10/site-packages/_pytest/fixtures.py", line 924 in _teardown_yield_fixture
      File "/home/smarton/fasth3/tt-metal/python_env/lib/python3.10/site-packages/_pytest/fixtures.py", line 1042 in finish
      File "/home/smarton/fasth3/tt-metal/python_env/lib/python3.10/site-packages/_pytest/runner.py", line 555 in teardown_exact
      File "/home/smarton/fasth3/tt-metal/python_env/lib/python3.10/site-packages/_pytest/runner.py", line 194 in pytest_runtest_teardown
      File "/home/smarton/fasth3/tt-metal/python_env/lib/python3.10/site-packages/pluggy/_execution.py", line 147 in _multicall
      File "/home/smarton/fasth3/tt-metal/python_env/lib/python3.10/site-packages/pluggy/_manager.py", line 183 in _hookexec
      File "/home/smarton/fasth3/tt-metal/python_env/lib/python3.10/site-packages/pluggy/_caller.py", line 197 in __call__
      File "/home/smarton/fasth3/tt-metal/python_env/lib/python3.10/site-packages/_pytest/runner.py", line 245 in <lambda>
      File "/home/smarton/fasth3/tt-metal/python_env/lib/python3.10/site-packages/_pytest/runner.py", line 353 in from_call
      File "/home/smarton/fasth3/tt-metal/python_env/lib/python3.10/site-packages/_pytest/runner.py", line 244 in call_and_report

Cause: a host tensor of a non-blocking read that is still alive at the close has a pin (`PinnedMemoryImpl`)
that still holds the read's barrier event. `MeshDeviceImpl::close_impl` clears `mesh_command_queues_`
(mesh_device.cpp:1212) before `PinnedMemoryCache::release_for_device` (line 1272), whose `erase_entry` runs
`~PinnedMemoryImpl` -> `drain_barrier_events` -> `EventSynchronize` on a queue that is gone.

Fix in b87c0f5f5f0: `MiniMaxH3Vae.decode` clears the dict in its `finally`, so no kept tensor outlives a decode.
Re-check on blx04 job 029 (10 s): `out/fix10/run.log:525  [t903] first=new rc=0 ok=1 lines=6 job_s=99`, the
old-first process also rc 0, no TT_FATAL line, 25 decodes with identical frames, none differing.

Not fixed here (tt_metal, any caller): a host tensor of a non-blocking read that outlives the mesh close still
aborts the process. A root fix would release the pins before the command queues are cleared, or skip the
barrier events of a closed device. It needs a rebuild and a deploy, and no serving path keeps such a tensor
after b87c0f5f5f0, so no task is asked for it now (user msg #1371: only landings in serving count).

A device check of this change must read the process's exit code at the mesh close: output files alone miss
the abort.

## Reading the re-check

    bash tt-project/t939/check939b.sh 10 6     # verdict a length, then the table (exit 0 pass, 1 not yet, 2 failed)
    python3 -I tt-project/t939/tab939.py len6 len10 fix10 fix6

`len6`, `len10`: first head (jobs 021, 024). `fix10`, `fix6`: fixed head (chain939b).

## Tables

Verdict of the reader at 01:30 PST:

    fix10 PASS: [t903] first=new rc=0 ok=1;[t903] first=old rc=0 ok=1; TT_FATAL lines=0, decodes with identical frames=25, differing=0, error records=0

```
=== len6 s: 31 lines; jobs ['1795856014']
clip sha {'75c6f73db893fc18f84f32ca4e9c19bff2d55d7940d72354df2c26ff359795a3'} all same: True errors: []
load1 51.9-65.3 (med 63.7, n=31) mem_avail 476-480 (med 477, n=31)
clip_first proc=new wall=26.95 vae=2.7913 total=2.7587 dev=1.486 rb=0.3891 join=0.7676 blend=0.0242 faults=55276.0 sys=4.0294 kept_mb=82.7 read_start=0.0418/9 proc_minflt=55140 proc_sys=4.029
    threads_in_read_start {'native:python': [20285, 0, 1.55, 0.24, 111], 'native:?': [1540, 0, 0.0, 0.11, 4], 'MainThread': [1, 0, 0.02, 0.06, 1], 'native:RtProfilerConsu': [0, 0, 0.06, 0.0, 1], 'native:RealtimeProfile': [0, 0, 0.04, 0.01, 1]}
    steps [10.1226, 11.0545, 11.9847, 12.9158] sections {'encoder': 2.5672, 'denoising': 12.9485, 'audio': 8.6111, 'vae': 2.7913}
clip       proc=new wall=4.9627 vae=0.8239 total=0.8154 dev=0.4234 rb=0.0225 join=0.1932 blend=0.0114 faults=452.0 sys=0.459 kept_mb=82.7 read_start=None/None proc_minflt=None proc_sys=None
    steps [1.0452, 1.9808, 2.9171, 3.8547] sections {'encoder': 0.1875, 'denoising': 3.8758, 'audio': 0.0447, 'vae': 0.8239}
clip_first proc=old wall=24.7436 vae=3.5034 total=3.4573 dev=1.349 rb=0.4117 join=1.5856 blend=0.0241 faults=74137.0 sys=6.1188 kept_mb=0.0 read_start=0.0542/9 proc_minflt=74597 proc_sys=6.12
    threads_in_read_start {'native:python': [39478, 0, 1.65, 0.65, 99], 'h3-clip-stream': [468, 0, 0.0, 0.01, 1], 'native:?': [19, 0, 0.0, 0.16, 7], 'MainThread': [0, 0, 0.05, 0.05, 1], 'native:RtProfilerConsu': [0, 0, 0.07, 0.01, 1]}
    steps [5.2002, 6.1276, 7.0582, 7.9885] sections {'encoder': 3.0086, 'denoising': 8.0244, 'audio': 10.1737, 'vae': 3.5034}
clip       proc=old wall=4.9493 vae=0.8122 total=0.8027 dev=0.4338 rb=0.0521 join=0.2405 blend=0.0174 faults=21478.0 sys=0.7946 kept_mb=0.0 read_start=None/None proc_minflt=None proc_sys=None
    steps [1.0407, 1.9787, 2.9131, 3.8482] sections {'encoder': 0.1948, 'denoising': 3.8693, 'audio': 0.0491, 'vae': 0.8122}
time  old: wall 0.793-0.797 (med 0.795, n=5) | device 0.409-0.453 (med 0.426, n=5) | readback 0.040-0.065 (med 0.051, n=5) | join 0.190-0.287 (med 0.263, n=5) | blend 0.012-0.013 (med 0.012, n=5) | faults 5516-15067 (med 10642, n=5) | sys 0.249-0.324 (med 0.290, n=5)
time  new: wall 0.793-0.829 (med 0.796, n=7) | device 0.407-0.459 (med 0.426, n=7) | readback 0.022-0.025 (med 0.024, n=7) | join 0.183-0.284 (med 0.272, n=7) | blend 0.012-0.036 (med 0.012, n=7) | faults 0-5 (med 0, n=7) | sys 0.077-0.138 (med 0.092, n=7)
trace old: wall 0.830 | device 0.412 | readback 0.199 | join 0.108 | blend 0.011 | faults 3032 | sys 0.371 | read_start_s 0.021 calls 9 proc_minflt 3032
    last threads_in_read_start {'native:python': [3032, 0, 1.84, 0.15, 66], 'MainThread': [0, 0, 0.03, 0.02, 1], 'native:RtProfilerConsu': [0, 0, 0.07, 0.0, 1], 'native:RealtimeProfile': [0, 0, 0.06, 0.02, 1]}
trace new: wall 0.819 | device 0.394 | readback 0.199 | join 0.157 | blend 0.012 | faults 0 | sys 0.203 | read_start_s 0.014 calls 9 proc_minflt 0
    last threads_in_read_start {'MainThread': [0, 0, 0.05, 0.02, 1], 'native:python': [0, 0, 2.08, 0.0, 51], 'native:RtProfilerConsu': [0, 0, 0.08, 0.01, 1], 'native:RealtimeProfile': [0, 0, 0.04, 0.02, 1]}
sync  old: wall 0.859 | device 0.726 | readback 0.038 | join 0.009 | blend 0.034 | faults 883 | sys 0.358
sync  new: wall 0.838 | device 0.737 | readback 0.028 | join 0.015 | blend 0.025 | faults 0 | sys 0.134
dropped firsts: [('new', 'time', 0.7909, 0.0), ('old', 'time', 0.7941, 12979.0), ('new', 'time', 0.7943, 843.0), ('old', 'time', 0.7914, 8434.0), ('new', 'time', 0.7943, 0.0), ('old', 'trace', 0.8118, 4906.0), ('new', 'trace', 0.8145, 0.0), ('old', 'sync', 0.8534, 994.0), ('new', 'sync', 0.8433, 0.0)]
=== len10 s: 31 lines; jobs ['1795856729']
clip sha {'c6b32f6b1716ff77dd8c92d527d0824256fd16c66bcaa4b975de6213b29fbaf1'} all same: True errors: []
load1 44.1-48.9 (med 45.7, n=31) mem_avail 463-482 (med 478, n=31)
clip_first proc=new wall=24.6924 vae=2.701 total=2.6646 dev=1.5626 rb=0.4782 join=0.4863 blend=0.0116 faults=40230.0 sys=3.8375 kept_mb=82.7 read_start=0.0387/14 proc_minflt=40232 proc_sys=3.839
    threads {'native:python': [24619, 0, 22.46, 1.57, 143], 'h3-clip-stream': [1357, 0, 0.21, 0.08, 1], 'MainThread': [115, 0, 1.38, 0.24, 1], 'h3_yuv_finish': [15, 0, 0.45, 0.0, 1], 'native:Tracy Symbol Wo': [0, 0, 0.01, 0.0, 1]}
    threads_in_read_start {'native:python': [20383, 0, 2.39, 0.28, 117], 'native:?': [501, 0, 0.0, 0.11, 6], 'MainThread': [8, 0, 0.08, 0.09, 1], 'native:RtProfilerConsu': [0, 0, 0.11, 0.0, 1], 'native:RealtimeProfile': [0, 0, 0.06, 0.02, 1]}
    steps [4.546, 6.3205, 8.0981, 9.8733] sections {'encoder': 3.4057, 'denoising': 9.908, 'audio': 8.6195, 'vae': 2.701}
clip       proc=new wall=8.8385 vae=1.2825 total=1.2681 dev=0.6968 rb=0.0466 join=0.3052 blend=0.011 faults=386.0 sys=0.213 kept_mb=82.7 read_start=None/None proc_minflt=None proc_sys=None
    steps [1.8848, 3.6631, 5.4426, 7.2229] sections {'encoder': 0.2163, 'denoising': 7.2491, 'audio': 0.0555, 'vae': 1.2825}
clip_first proc=old wall=24.0872 vae=2.7536 total=2.7169 dev=1.9843 rb=0.5042 join=0.0864 blend=0.0112 faults=53265.0 sys=2.2526 kept_mb=0.0 read_start=0.0521/14 proc_minflt=53265 proc_sys=2.253
    threads {'native:python': [43835, 0, 27.93, 1.85, 144], 'h3-clip-stream': [1353, 0, 0.2, 0.0, 1], 'MainThread': [18, 0, 1.45, 0.21, 1], 'h3_yuv_finish': [15, 0, 0.68, 0.0, 1], 'native:RtProfilerConsu': [0, 0, 1.05, 0.01, 1]}
    threads_in_read_start {'native:python': [38797, 0, 3.24, 0.51, 98], 'MainThread': [1, 0, 0.06, 0.08, 1], 'native:RtProfilerConsu': [0, 0, 0.15, 0.01, 1], 'native:RealtimeProfile': [0, 0, 0.07, 0.02, 1], 'h3_yuv_finish': [0, 0, 0.01, 0.0, 1]}
    steps [4.498, 6.2697, 8.0344, 9.8034] sections {'encoder': 2.5716, 'denoising': 9.8378, 'audio': 8.8743, 'vae': 2.7536}
clip       proc=old wall=8.7754 vae=1.2836 total=1.2689 dev=0.811 rb=0.0772 join=0.2473 blend=0.0115 faults=21334.0 sys=0.5551 kept_mb=0.0 read_start=None/None proc_minflt=None proc_sys=None
    steps [1.8746, 3.6387, 5.4116, 7.183] sections {'encoder': 0.1925, 'denoising': 7.1978, 'audio': 0.0558, 'vae': 1.2836}
time  old: wall 1.265-1.269 (med 1.267, n=5) | device 0.689-0.727 (med 0.694, n=5) | readback 0.056-0.079 (med 0.067, n=5) | join 0.342-0.412 (med 0.358, n=5) | blend 0.011-0.012 (med 0.011, n=5) | faults 7109-13616 (med 11356, n=5) | sys 0.377-0.435 (med 0.427, n=5)
time  new: wall 1.267-1.274 (med 1.268, n=7) | device 0.706-0.746 (med 0.717, n=7) | readback 0.036-0.044 (med 0.042, n=7) | join 0.318-0.417 (med 0.383, n=7) | blend 0.011-0.012 (med 0.012, n=7) | faults 0-134 (med 0, n=7) | sys 0.158-0.188 (med 0.163, n=7)
trace old: wall 1.282 | device 0.666 | readback 0.325 | join 0.165 | blend 0.012 | faults 2648 | sys 0.562 | read_start_s 0.033 calls 14 proc_minflt 2648
    last threads {'native:python': [2648, 0, 32.16, 0.37, 106], 'MainThread': [0, 0, 0.87, 0.18, 1], 'native:Tracy Symbol Wo': [0, 0, 0.0, 0.01, 1], 'native:RtProfilerConsu': [0, 0, 1.08, 0.01, 1]}
    last threads_in_read_start {'native:python': [2648, 0, 3.92, 0.31, 80], 'MainThread': [0, 0, 0.06, 0.07, 1], 'native:RtProfilerConsu': [0, 0, 0.12, 0.0, 1], 'native:RealtimeProfile': [0, 0, 0.06, 0.01, 1]}
trace new: wall 1.284 | device 0.673 | readback 0.351 | join 0.149 | blend 0.011 | faults 0 | sys 0.354 | read_start_s 0.029 calls 14 proc_minflt 0
    last threads {'MainThread': [0, 0, 0.88, 0.19, 1], 'native:Tracy Profiler': [0, 0, 0.0, 0.01, 1], 'native:python': [0, 0, 30.72, 0.05, 74], 'native:RtProfilerConsu': [0, 0, 1.0, 0.01, 1]}
    last threads_in_read_start {'MainThread': [0, 0, 0.03, 0.1, 1], 'native:python': [0, 0, 4.06, 0.01, 52], 'native:RtProfilerConsu': [0, 0, 0.13, 0.0, 1], 'native:RealtimeProfile': [0, 0, 0.1, 0.0, 1]}
sync  old: wall 1.363 | device 1.186 | readback 0.062 | join 0.010 | blend 0.041 | faults 3638 | sys 0.607
sync  new: wall 1.313 | device 1.176 | readback 0.041 | join 0.009 | blend 0.025 | faults 0 | sys 0.214
dropped firsts: [('new', 'time', 1.2767, 0.0), ('old', 'time', 1.2704, 17774.0), ('new', 'time', 1.2692, 1819.0), ('old', 'time', 1.2657, 16007.0), ('new', 'time', 1.2633, 0.0), ('old', 'trace', 1.2816, 1378.0), ('new', 'trace', 1.2844, 0.0), ('old', 'sync', 1.3522, 1711.0), ('new', 'sync', 1.3005, 0.0)]
=== fix10 s: 31 lines; jobs ['1795857969']
clip sha {'c6b32f6b1716ff77dd8c92d527d0824256fd16c66bcaa4b975de6213b29fbaf1'} all same: True errors: []
load1 44.3-70.5 (med 66.4, n=31) mem_avail 470-478 (med 474, n=31)
clip_first proc=new wall=26.253 vae=4.4856 total=4.4414 dev=1.7329 rb=0.4986 join=2.0632 blend=0.0304 faults=94745.0 sys=6.7514 kept_mb=0.0 read_start=0.0406/14 proc_minflt=94745 proc_sys=6.755
    threads {'native:python': [24495, 0, 14.25, 1.86, 141], 'h3-clip-stream': [1356, 0, 0.25, 0.05, 1], 'MainThread': [25, 0, 1.43, 0.22, 1], 'h3_yuv_finish': [15, 0, 0.12, 0.01, 1], 'native:RealtimeProfile': [1, 0, 0.73, 0.22, 1]}
    threads_in_read_start {'native:python': [20254, 0, 1.85, 0.25, 108], 'native:?': [14, 0, 0.0, 0.2, 10], 'MainThread': [1, 0, 0.07, 0.11, 1], 'native:RealtimeProfile': [1, 0, 0.06, 0.01, 1], 'native:RtProfilerConsu': [0, 0, 0.1, 0.0, 1]}
    steps [5.1873, 6.955, 8.7218, 10.4906] sections {'encoder': 2.6646, 'denoising': 10.524, 'audio': 8.5219, 'vae': 4.4856}
clip       proc=new wall=8.789 vae=1.289 total=1.2708 dev=0.7329 rb=0.0585 join=0.3194 blend=0.0122 faults=9668.0 sys=1.4125 kept_mb=0.0 read_start=None/None proc_minflt=None proc_sys=None
    steps [1.878, 3.6484, 5.422, 7.1924] sections {'encoder': 0.1912, 'denoising': 7.2179, 'audio': 0.056, 'vae': 1.289}
clip_first proc=old wall=30.9273 vae=4.4162 total=4.3518 dev=2.2779 rb=0.5878 join=1.3227 blend=0.026 faults=102630.0 sys=7.1182 kept_mb=0.0 read_start=0.0775/14 proc_minflt=102506 proc_sys=7.12
    threads {'native:python': [53787, 124, 19.23, 2.65, 144], 'h3-clip-stream': [1358, 0, 0.22, 0.08, 1], 'MainThread': [24, 0, 1.47, 0.23, 1], 'h3_yuv_finish': [13, 0, 0.18, 0.0, 1], 'native:RealtimeProfile': [2, 0, 0.78, 0.19, 1]}
    threads_in_read_start {'native:python': [49728, 0, 3.62, 0.64, 105], 'native:?': [2457, 0, 0.0, 0.28, 12], 'h3-clip-stream': [468, 0, 0.0, 0.01, 1], 'MainThread': [0, 0, 0.06, 0.1, 1], 'native:RtProfilerConsu': [0, 0, 0.14, 0.0, 1]}
    steps [6.3707, 8.1405, 9.9109, 11.6822] sections {'encoder': 3.9081, 'denoising': 11.7143, 'audio': 10.8378, 'vae': 4.4162}
clip       proc=old wall=8.7898 vae=1.2994 total=1.2736 dev=0.7145 rb=0.0813 join=0.2683 blend=0.0126 faults=28630.0 sys=1.7213 kept_mb=0.0 read_start=None/None proc_minflt=None proc_sys=None
    steps [1.8737, 3.6408, 5.4123, 7.1835] sections {'encoder': 0.1882, 'denoising': 7.2038, 'audio': 0.0566, 'vae': 1.2994}
time  old: wall 1.266-1.279 (med 1.270, n=5) | device 0.688-0.726 (med 0.707, n=5) | readback 0.054-0.082 (med 0.073, n=5) | join 0.317-0.416 (med 0.333, n=5) | blend 0.011-0.021 (med 0.012, n=5) | faults 1654-29635 (med 7071, n=5) | sys 0.357-0.642 (med 0.414, n=5)
time  new: wall 1.267-1.277 (med 1.270, n=7) | device 0.674-0.719 (med 0.697, n=7) | readback 0.049-0.059 (med 0.052, n=7) | join 0.351-0.470 (med 0.392, n=7) | blend 0.011-0.019 (med 0.012, n=7) | faults 0-9727 (med 1378, n=7) | sys 0.154-1.519 (med 0.203, n=7)
trace old: wall 1.284 | device 0.677 | readback 0.340 | join 0.131 | blend 0.011 | faults 606 | sys 0.575 | read_start_s 0.045 calls 14 proc_minflt 606
    last threads {'native:python': [606, 0, 30.5, 0.23, 104], 'MainThread': [0, 0, 0.87, 0.18, 1], 'native:Tracy DXT1': [0, 0, 0.0, 0.01, 1], 'native:RtProfilerConsu': [0, 0, 1.06, 0.01, 1]}
    last threads_in_read_start {'native:python': [606, 0, 3.86, 0.21, 82], 'MainThread': [0, 0, 0.06, 0.08, 1], 'native:RtProfilerConsu': [0, 0, 0.17, 0.0, 1], 'native:RealtimeProfile': [0, 0, 0.1, 0.04, 1]}
trace new: wall 1.292 | device 0.729 | readback 0.349 | join 0.110 | blend 0.012 | faults 0 | sys 0.428 | read_start_s 0.032 calls 14 proc_minflt 0
    last threads {'MainThread': [0, 0, 0.94, 0.19, 1], 'native:python': [0, 0, 24.95, 0.05, 85], 'native:RtProfilerConsu': [0, 0, 1.07, 0.01, 1], 'native:RealtimeProfile': [0, 0, 0.58, 0.18, 1]}
    last threads_in_read_start {'MainThread': [0, 0, 0.09, 0.08, 1], 'native:python': [0, 0, 3.87, 0.04, 62], 'native:RtProfilerConsu': [0, 0, 0.13, 0.01, 1], 'native:RealtimeProfile': [0, 0, 0.12, 0.01, 1]}
sync  old: wall 1.359 | device 1.187 | readback 0.058 | join 0.010 | blend 0.034 | faults 220 | sys 0.670
sync  new: wall 1.355 | device 1.178 | readback 0.051 | join 0.010 | blend 0.036 | faults 0 | sys 0.303
dropped firsts: [('new', 'time', 1.2692, 13121.0), ('old', 'time', 1.2631, 64533.0), ('new', 'time', 1.2709, 3584.0), ('old', 'time', 1.2704, 6071.0), ('new', 'time', 1.2733, 1268.0), ('old', 'trace', 1.2811, 275.0), ('new', 'trace', 1.2856, 497.0), ('old', 'sync', 1.3398, 2.0), ('new', 'sync', 1.3355, 111.0)]
```
