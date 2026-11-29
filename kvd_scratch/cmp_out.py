"""Compare saved per-chip outputs of two transports: python cmp_out.py <dir A> <dir B>."""
import glob, os, sys
import torch

a_dir, b_dir = sys.argv[1:3]
for fa in sorted(glob.glob(f"{a_dir}/*.pt")):
    fb = os.path.join(b_dir, os.path.basename(fa))
    if not os.path.exists(fb):
        print(f"{os.path.basename(fa)}: missing in B")
        continue
    A, B = torch.load(fa), torch.load(fb)
    same = [
        torch.equal(
            x.view(torch.int16) if x.dtype == torch.bfloat16 else x,
            y.view(torch.int16) if y.dtype == torch.bfloat16 else y,
        )
        for x, y in zip(A, B)
    ]
    if all(same):
        print(f"{os.path.basename(fa)}: bit-exact on {len(same)} chips")
    else:
        worst = min(
            float(torch.corrcoef(torch.stack([x.flatten().float(), y.flatten().float()]))[0, 1]) for x, y in zip(A, B)
        )
        print(f"{os.path.basename(fa)}: {same.count(False)} of {len(same)} chips differ, min PCC {worst:.6f}")
