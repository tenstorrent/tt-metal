# t1995 notes (12-16)
- Driver/job kit: /home/smarton/fasth3/data/t1995/job (drive1995.py, run1995.sh, job-s1-1.spec, submit-s1-1.sh). Collects ok (check mode).
- Split job s1-1 (es10 + fl10 decode-only, blocks u,p,u): not yet submitted; blx04 held by a live stream at 11:36 PST.
- Next: run submit-s1-1.sh when `ttp occupancy blx04 --step test` passes; read /home/smarton/fasth3/data/t1995/out/s1-1/rows.jsonl; post ROWS decode split; then cut host part.
- 12:03 PST premise (step 1): tree already has assemble_beside_decode (clip assembly beside decode), kept host planes for the YUV readback, device stitch, keyframe reuse (232250cdd29c). Tried and too small (task 1812): skip thrown frames 0.007 s, clamp fold 0.000 s. So the host part left is read from the split job, not assumed.
- Chain c1 (pid 1004173, ids in /home/smarton/fasth3/data/t1995/chain.log) retries the broker submit every ~40 s; blx04 refused it as of 11:58 PST (other FastH3 jobs and one other owner's job wait). Done marker: /home/smarton/fasth3/data/t1995/c1.done (exit code inside). Next: when it exists, read out/s1*/rows.jsonl, post ROWS decode split, then cut.
