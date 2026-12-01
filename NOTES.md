# task #1104 notes (learned latent upscaler on the device)

State 10:06 PST 12-01 (run 3996):
- Prep done on the host (tt-project/t1104/prep1104.py, log state/runs/3996/prep1104.log): the file's net checked (262
  tensors, 12+12 blocks, 2 convs over frames, GroupNorm(32, C) eps 1e-5); torch re-write (rewrite1104.py) matches the node
  to 1e-5; one un-chunked 72-frame pass equals #1094's chunked host output (PCC 1.0, max abs 5.7e-6 hedgehog, 1.1e-5
  alley). Derived files: /home/smarton/fasth3/data/t1104/ref (upscaler.safetensors = checked copy the port loads,
  spike refs x/rb/tc _lo/_hi.npy, spike-weights.safetensors, up-unchunked-<case>.safetensors, crop-26x46/30x40).
- Module prototype committed: models/tt_dit/models/vae/minimax_h3/latent_upscaler_minimax_h3.py (ZeroPadConv, Block,
  Temporal). Layout: [1, 72, H, W, 640] row-major, frames over mesh axis 1 (9 a chip), rows over mesh axis 0.
- Spike job: chain `chain1104-spike` (tt-project/t1104/chain1104.sh ad0eadcc6592 spike), detached from run 3996.
  Results: /home/smarton/fasth3/data/t1104/spike/results.jsonl (one JSON row a probe), run.log beside it;
  chain state tt-project/t1104/chain1104-spike.{state,results,done,log}.
  Probes: rb_hi_bf16 (block at 48x84), its two-pass-variance form, rb_lo_bf16 (32x56), tc_hi/tc_lo (conv over frames),
  conv blocking sweep, rb_hi_fp32, crops 28x46 / 32x40 / 48x64 (time only), tc_hi_fp32.
- Next step when the chain's .done exists: read results.jsonl; expected time a clip =
  12 x (RB_lo + RB_hi) + 6 x (TC_lo + TC_hi) + ends (about 2 RB_hi) for 32x56->48x84, with the crop rows for
  26x46->48x84 and 30x40->48x64; `ttp notify` it with PST times against the room (about 1.1 s at 1344x768, about
  0.5 s at 1024x768); stop condition: over 5 s a clip and no route under it -> hand off as a proposal, no full port.
- Then: rebase onto origin/ltx-rt (3c029caa2783, #1102's one-request two-pass), plug in as kind `learned` of
  MINIMAX_H3_LOWRES_UPSCALE (plug-in point lowres_handoff_rows in pipeline_minimax_h3.py), host tests, job 2 (parity,
  time, 2 clips through one request), RULE.txt first in /home/smarton/fasth3/private/fine-noise/two-pass-upscaler/.
- Device jobs used: 1 of 3 (spike) once it starts. Never a 1200 s job.
