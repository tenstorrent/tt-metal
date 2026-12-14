# selftest1876.py WORK: a tiny made-up dump in both formats (the authors' with index lists, the device's packed
# text | audio | video), through sub1876.py and cmpsub1876.py. CPU, seconds. Task 1876.
import json, subprocess, sys
from pathlib import Path
import torch
W = Path(sys.argv[1]); K = Path(__file__).parent
nt, na, nv, C = 40, 24, 3000, 8
g = torch.Generator().manual_seed(1)
streams = {"text": torch.randn(nt, C, generator=g), "audio": torch.randn(na, C, generator=g), "video": torch.randn(nv, C, generator=g)}
perm = torch.randperm(nt + na + nv, generator=g)
idx = {"video": perm[:nv], "audio": perm[nv:nv + na], "text": perm[nv + na:]}  # the authors' side: scattered rows
def packed_authors(scale, noise):
    t = torch.zeros(1, nt + na + nv, C)
    for s in streams:
        t[0, idx[s]] = streams[s] * scale
    return t + noise * torch.randn(t.shape, generator=g)
def packed_device(scale, noise):
    t = torch.cat([streams["text"], streams["audio"], streams["video"]]).unsqueeze(0) * scale
    return t + noise * torch.randn(t.shape, generator=g)
for tag, noise in (("fp32", 0.0), ("bf16", 0.01)):
    d = W / tag / "blocks-f1"; d.mkdir(parents=True, exist_ok=True)
    torch.save({"hidden_states": torch.zeros(1, nv, 4), "audio_hidden_states": torch.zeros(1, na, 4), "encoder_hidden_states": torch.zeros(1, nt, 4),
                "video_indices": idx["video"], "audio_indices": idx["audio"], "text_indices": idx["text"]}, d / "inputs.pt")
    for name, s in (("proj_in", "video"), ("audio_proj_in", "audio"), ("token_refiner", "text"), ("context_embedder", "text")):
        torch.save((streams[s] + noise * torch.randn(streams[s].shape, generator=g)).unsqueeze(0), d / f"{name}.pt")
    for i in range(3):
        torch.save(packed_authors(i + 1.0, noise).to(torch.bfloat16 if tag == "bf16" else torch.float32), d / f"block{i:02d}.pt")
    torch.save(packed_authors(5.0, noise), d / "norm_out.pt"); torch.save(packed_authors(6.0, noise), d / "proj_out.pt")
    torch.save(streams["video"].unsqueeze(0) + noise, d / "v.pt"); torch.save(streams["audio"].unsqueeze(0) + noise, d / "va.pt")
    torch.save(torch.randn(2, 16, generator=g), d / "temb.pt")
d = W / "ours" / "blocks-f1"; d.mkdir(parents=True, exist_ok=True)
for name, s in (("proj_in", "video"), ("audio_proj_in", "audio"), ("token_refiner", "text")):
    torch.save((streams[s] + 0.02 * torch.randn(streams[s].shape, generator=g)).unsqueeze(0), d / f"{name}.pt")
for i in range(3):
    torch.save(packed_device(i + 1.0, 0.02), d / f"block{i:02d}.pt")
torch.save(packed_device(5.0, 0.02), d / "norm_out.pt"); torch.save(packed_device(6.0, 0.02), d / "proj_out.pt")
torch.save(streams["video"].unsqueeze(0) + 0.02, d / "v.pt"); torch.save(streams["audio"].unsqueeze(0) + 0.02, d / "va.pt")
py = [sys.executable, "-I"]
for tag, extra in (("fp32", []), ("bf16", ["--bf16"]), ("ours", ["--layout", f"text:0:{nt},audio:{nt}:{nt + na},video:{nt + na}:{nt + na + nv}"])):
    for _ in range(2):  # the second pass must skip every point
        print(subprocess.run(py + [str(K / "sub1876.py"), str(W / tag / "blocks-f1"), str(W / f"sub-{tag}")] + extra, capture_output=True, text=True).stdout.strip()[:300])
r = subprocess.run(py + [str(K / "cmpsub1876.py"), "--ours", str(W / "sub-ours"), "--fp32", str(W / "sub-fp32"), "--bf16", str(W / "sub-bf16"), "--out", str(W / "T.md")], capture_output=True, text=True)
print(r.stdout.strip()[:700], r.stderr.strip()[-600:])
r = subprocess.run(py + [str(K / "cmpsub1876.py"), "--ours", str(W / "sub-ours"), "--bf16", str(W / "sub-bf16"), "--ours-fed", str(W / "sub-ours"), "--out", str(W / "T2.md")], capture_output=True, text=True)
print(r.stdout.strip()[:200], r.stderr.strip()[-600:])
print((W / "T.md").read_text()[:1800])
