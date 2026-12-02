"""t1161: r3's text-state.pt with other prompt embeddings, for one CPU forward 1 of the authors' code (fwd1161.py).

auth-bf16  the authors' embeddings rounded to bfloat16: what the device job's auth arm uploads.
own        the device's own encode of the same prompt: the first copy in the job's .emb.pt, its first 270 rows.
auth       the authors' embeddings unchanged (arms that change something else).

usage: mkstate1161.py <auth-bf16|own|auth> <r3 text-state.pt> <out text-state.pt> [<device .emb.pt>]
"""
import sys

import torch

arm, ref_state, out = sys.argv[1:4]
state = torch.load(ref_state, weights_only=False)  # written by task 1124's own run: a PipelineState's two dicts
theirs = state["values"]["prompt_embeds"]
n, width = theirs.shape[-2:]
if arm == "auth":
    new = theirs.clone()
elif arm == "auth-bf16":
    new = theirs.to(torch.bfloat16).float()
elif arm == "own":
    dump = torch.load(sys.argv[4], weights_only=True)
    assert int(dump["tags"].numel()) == n, (dump["tags"].shape, n)
    new = dump["own"]["unique"][0].float().reshape(-1, width)[:n].reshape(theirs.shape).clone()
else:
    raise SystemExit(f"mkstate1161: arm {arm!r}")
assert new.shape == theirs.shape and new.dtype == theirs.dtype and torch.isfinite(new).all()
diff = (new - theirs).double()
pcc = torch.corrcoef(torch.stack([new.double().flatten(), theirs.double().flatten()]))[0, 1]
print(f"mkstate1161 {arm}: {tuple(new.shape)} against the authors': pcc {float(pcc):.6f}, "
      f"rel rms {float(diff.norm() / theirs.double().norm()):.5f}, max abs diff {float(diff.abs().max()):.3f}")
state["values"]["prompt_embeds"] = new
torch.save(state, out)
