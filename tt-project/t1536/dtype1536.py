# task 1536: is each kept forward's output a bf16 number (exactly representable in bfloat16)? A float32 transformer's is not.
import sys, torch
def walk(o, p=""):
    if torch.is_tensor(o):
        yield p, o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, f"{p}.{k}" if p else str(k))
    elif isinstance(o, (list, tuple)):
        for i, v in enumerate(o):
            yield from walk(v, f"{p}[{i}]")
for f in sys.argv[1:]:
    d = torch.load(f, map_location="cpu", weights_only=False)
    row = []
    for p, t in walk(d):
        if not t.is_floating_point():
            continue
        x = t.float()
        same = (x.to(torch.bfloat16).float() == x).float().mean().item()
        row.append(f"{p} {tuple(t.shape)} {str(t.dtype).replace('torch.', '')} std {x.std().item():.4f} bf16-exact {same * 100:.1f}%")
    print(f.split('/')[-2] + '/' + f.split('/')[-1], '|', ' | '.join(row))
