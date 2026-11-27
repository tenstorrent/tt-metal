"""cmp.py a.pt b.pt -> bit-identical? / max abs diff"""
import sys


def main():
    import torch

    a, b = torch.load(sys.argv[1]).float(), torch.load(sys.argv[2]).float()
    same = torch.equal(a, b)
    print(
        sys.argv[2].split("/")[-1],
        "IDENTICAL" if same else f"DIFF max_abs={(a - b).abs().max().item()} n={(a != b).sum().item()}",
    )


if __name__ == "__main__":
    main()
