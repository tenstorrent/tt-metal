# Task 1842 notes (Flash reference overhead, next exact pieces)

## State at 21:22 PST 12-13 (run 7193)
- Step 0 done: sulphur note 1d3e5b4cb75abce1 (tip 721c4cfd08d2 = fd342a5f7f68 + a3d221d5324c + a tidy; serve line stays).
- Box: yyz2-d30u08 first (coordinator 21:10 PST). tt-buddy installs its broker there (about 30 min from 21:20 PST):
  NO direct job, nothing queued on the lock; once `ssh yyz2-d30u08 command -v tt-device-mcp` answers, submit through it
  (`tt-device-mcp run-bg ... -t 600 --preemptable`, form: tt-project/t1831/send1831.sh). send1842.sh exits 9 when a broker
  answers: its broker path is still to write.
- Staged on the box: /mnt/raid/smarton/fasth3-d30u08/tree-721c4cfd08d2 (sha256 checked; ledger entry 10200, undo removes
  the tree and /mnt/raid/smarton/fasth3-d30u08/t1842). Local copy: /home/smarton/fasth3/data/flash-ref-overhead/stage.
- Kit: tt-project/t1842/{drive1842.py,job1842.sh,send1842.sh} (tp-commit 5c0831aebeca). Build on the box:
  build-a29b7b89691c (same build 1809's check used; the tip's key 7521c0d87053 differs by a profiler-only kernel line).
- No device job has run yet. Job t1842-j1 (arms c cs a on tree-721c4cfd08d2 = the tip check) was withdrawn from the lock queue.

## Next steps
1. Tip check: `send1842.sh send t1842-j1 tree-721c4cfd08d2 c cs a` (through the broker when it answers); the 9 clip hashes
   must equal /home/smarton/fasth3/data/flash-ref-overhead/out/tree-4065f4f71152/{c,cs,a}/results.jsonl (rows "sha");
   seconds beside 16.01 / 16.28 / 14.64 s. Then the serve line (backup, ancestor check), notes.
2. Piece (a) rows: jobs `c4 c4o a4`, `cs4 cs4o as4`, `cp cpf ap` (short prompt, voice pads to 77824; cpf = floor line at 77824).
3. Piece (b): set-up rows (pipeline_minimax_h3.py:527, 5090-5118; transformer_minimax_h3.py:53, 512, 528-537).
4. Piece (c): code read of a sheet forward against a voice forward.
5. Fold follow-up 20784 into the next commit on the Flash file pair (test tidy + one comment line or a narrowing of reads_floor).
