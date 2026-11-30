import sys, hashlib, importlib.util, torch
from safetensors.torch import load_file
def mod(path, name):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m
W = sys.argv[1] + "/models/tt_dit/pipelines/minimax_h3/"
pk, sc = mod(W + "packing.py", "pk"), mod(W + "scheduler.py", "sc")
sha = lambda t: hashlib.sha256(t.detach().to(torch.float32).contiguous().numpy().tobytes()).hexdigest()[:16]
d = load_file(sys.argv[2]); rows, arows = d["rows"], d["audio_rows"]
print("saved rows", rows.dtype, list(rows.shape), sha(rows))
found = None
for ps in [(1, 2, 2), (4, 1, 1), (2, 2, 1), (2, 1, 2)]:
    for (F, H, Wd) in [(72, 48, 84), (18, 48, 84), (72, 24, 42)]:
        C = 96 // (ps[0] * ps[1] * ps[2])
        if F % ps[0] or H % ps[1] or Wd % ps[2] or (F // ps[0]) * (H // ps[1]) * (Wd // ps[2]) != 72576: continue
        g = torch.Generator().manual_seed(1042)
        v = pk.patchify_video_latents(torch.randn((1, C, F, H, Wd), generator=g, dtype=torch.float32), ps)
        print(ps, (F, H, Wd), list(v.shape), sha(v))
        if sha(v) == "edc20f665521b218": found = v; break
    if found is not None: break
if found is not None:
    v = found; sv = 0.813
    s45 = ((1.0 - sv) * rows.to(torch.float32).reshape(v.shape) + sv * v.to(torch.float32)).to(v.dtype)
    print("1045 formula start", sha(s45), "(1045 recorded ce7e89fb9c7ec50a)")
    s32 = torch.tensor([float(x) for x in sc.refine_sigmas(3)], dtype=torch.float32)
    t0 = 1.0 - s32[0]
    ssw = t0 * rows.to(torch.float32).reshape(v.shape) + (1.0 - t0) * v
    df = (s45 - ssw).abs()
    print("switch formula start", sha(ssw))
    print("differ: %d of %d values (%.1f%%), largest %.3g, mean size %.2f" % ((s45 != ssw).sum(), s45.numel(), 100 * (s45 != ssw).float().mean(), df.max(), s45.abs().mean()))
    b = lambda t: t.to(torch.bfloat16)
    print("after a bfloat16 cast: %d values differ" % (b(s45) != b(ssw)).sum())
