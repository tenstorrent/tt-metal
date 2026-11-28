#897, fix of review #888's finding on #864 (H3 VAE decode joining): one chunk-count rule.

Code: branch ttp/t897-h3-vae-decode-join-the-decoded-chunks-th, head d61da8794a202bd0a60b4ef9c094c0498d4a591c (one commit on
#864's 1cdb067a3e4a, +6/-4 in models/tt_dit/models/vae/minimax_h3/vae_minimax_h3.py). `MiniMaxH3VaeConfig.num_decode_chunks`
gives the chunk count for a latent frame count; `_decode` and `reserve_decode_output` both call it. Not pushed: re-review #898 lands it.

Device check on that head: one 6 s job on blx04 through the broker, as job 888 but on a snapshot of the new head.
- prep897.sh: the snapshot (/home/smarton/fasth3/data/t897/tree), CPU only, run once.
- run897.sh: the broker job (t864's driver test_t864_drive.py with T864_SECONDS=6). Output /home/smarton/fasth3/data/t897/out
  (results.jsonl, run.log, len6.ok).
- spec-e2e.txt: the job spec (timeout 168 s = job 888's 112 s + 50%).
- chain897.sh: submits it with chain_job through t864/blx04-submit.sh; writes decode.verdict here.
Read the result: `cat decode.verdict; python3 ../t864/sum864.py /home/smarton/fasth3/data/t897/out/results.jsonl 6`.
