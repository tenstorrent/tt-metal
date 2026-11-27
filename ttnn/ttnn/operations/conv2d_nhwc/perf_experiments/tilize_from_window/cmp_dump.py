"""Compare DUMP outputs of TFW=0 vs TFW=1 (bit identity). usage: python cmp_dump.py <dir>"""
import glob, os, sys


def main():
    import torch

    d = sys.argv[1]
    for f0 in sorted(glob.glob(os.path.join(d, "*_tfw0_real0.pt"))):
        f1 = f0.replace("_tfw0_", "_tfw1_")
        if not os.path.exists(f1):
            continue
        a, b = torch.load(f0).float(), torch.load(f1).float()
        same = torch.equal(a, b)
        print(
            os.path.basename(f0).split("_")[0],
            "BIT-IDENTICAL" if same else f"DIFF max={((a-b).abs().max()).item()} n={(a!=b).sum().item()}",
        )


if __name__ == "__main__":
    main()
