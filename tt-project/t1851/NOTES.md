# t1851 Flash block-size trials (measure only, no push)

Started 22:16 PST 2026-12-13 (run 7225).

## Done
- Read 1844's kit (tt-project/t1844: run1844.sh, patch1844.py, rows1844.py) and 1833's broker pattern (commit 2332a72cf86b).
- Tip of ltx-rt: 721c4cfd08d2. Table (agmm_config.py): (5376,5376,12) -> (4,6,16) to_qkv; (7168,1344,12) -> (6,8,8) to_out.
  Text clip 73728 rows = 9216 a device, per-core M 24 tiles; both ops take the no-pin path of agmm_kwargs (default_block_size).
- L1 fit (program factory CBs: in0 2*M*K, in1 2*K*N, out M*N, intermediate M*N fp32, bias N, ternary_a M*N, ternary_c N;
  bf16 2 KiB, fp32 4 KiB a tile). Blackhole tensix: L1 1536 KiB, MEM_MAP_END 39 KiB, kernel config 69 KiB -> 1428 KiB for CBs.
  - to_qkv (4,6,16) served 896 KiB; (6,6,16) 1136 KiB fits; (4,6,20) 1096 KiB fits.
  - to_out (6,8,8) served 864 KiB; (8,8,8) 1056 KiB fits; (12,8,8) 1440 KiB > 1428 KiB: does NOT fit (if intermediate is fp32;
    check to_out's compute kernel config before calling it unrunnable).

## Plan
- Arms switch inside one driver process: plan tokens xs/xq6/xq4/xo8 set env T1851_AGMM ("k:n:rows=M,K,N"), read at call time by
  the staged tree's patched agmm_kwargs (no-pin path only); each clip record carries arm + block sizes seen.
- Noise fix: draw() holds references; _save_noise runs after call_s (end mark); sha256 compared with t1844/results.jsonl.
- Box folder: /mnt/raid/smarton/fasth3-c21u08/t1851 (tree-721c4cfd08d2 by hard links from t1801/tree-79d8c58b378a, build a29b7b89691c).
- One broker job, run-bg -t 600 --preemptable, exit mapping 7|75 -> 0, rc file.

## Next step
Write patch1851.py, agmm trial patch, job/run/send scripts; commit; ledger entry; stage; lint; send.
