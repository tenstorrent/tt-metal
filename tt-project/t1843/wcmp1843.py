#!/usr/bin/env python3
"""Flash block 0: to_qkv's weight (and the norms' weights) as each device holds them against the checkpoint.

  venv/bin/python -I wcmp1843.py --dev dev-b0w/blocks-f1 --weights W --out cmp/b0weights

The device files come from a job with T1843_B0STEPS=1 T1843_WREAD=1 (drive1843.py, _b0_weights): one file per
distinct device copy and the sha1 of every copy in b0weights.json. Each output channel of a device copy is matched
to a checkpoint row (to_q / to_k / to_v, cast to bf16) by a fingerprint, then compared value by value. CPU only.
"""
import argparse
import json
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--dev", required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
DEV = Path(a.dev)
H, D, ROT = 56, 128, 96
half = ROT // 2
PERM = torch.cat([torch.stack([torch.arange(half), torch.arange(half) + half], dim=1).flatten(), torch.arange(ROT, D)])
L, J = [], {}


def say(text):
    L.append(text)
    print(text, flush=True)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def rel(x, y):
    x, y = x.double(), y.double()
    return float((x - y).norm() / y.norm().clamp_min(1e-30) * 100)


from safetensors import safe_open

sd = {}
with safe_open(str(Path(a.weights) / "diffusion_pytorch_model-00001-of-00006.safetensors"), "pt") as fh:
    for key in fh.keys():
        if key.startswith("transformer_blocks.0."):
            sd[key[len("transformer_blocks.0."):]] = fh.get_tensor(key)
facts = json.loads((DEV / "b0weights.json").read_text())
say("Flash block 0: weights as held on the device (job with T1843_WREAD=1) against the checkpoint")
say(f"checkpoint keys of the attention projections and norms: "
    f"{sorted(k + ' ' + str(list(v.shape)) + ' ' + str(v.dtype) for k, v in sd.items() if k.startswith(('attn.to_', 'attn.norm_', 'norm')))}")

# ---- to_qkv ----
names = [n for n in ("attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight")]
C32 = torch.cat([sd[n].float() for n in names], dim=0)  # [3 * 7168, 5376], one row per output channel
C16 = C32.to(torch.bfloat16)
C16f = C16.float()
say(f"checkpoint to_q/to_k/to_v weights {list(C32.shape)} stored {sd[names[0]].dtype}; cast to bf16 they are "
    f"{rel(C16f, C32):.3f} % off their stored values")
g = torch.Generator().manual_seed(1843)
r = torch.randn(C32.shape[1], generator=g, dtype=torch.float64)
fc = C16f.double() @ r
order = torch.argsort(fc)
fcs = fc[order]
rec = facts.get("to_qkv.weight", {})
say(f"to_qkv.weight on the device: {rec.get('shape')} {rec.get('dtype')} a device, {rec.get('n_devices')} copies read, "
    f"{len({c['sha1'] for c in rec.get('copies', [])})} distinct; read back as {rec.get('torch_dtype')} {rec.get('torch_shape')}")
groups = {}
for c in rec.get("copies", []):
    groups.setdefault(c["file_of"], []).append(c["dev"])
say("devices that hold the same copy: " + "; ".join(f"{k}: {v}" for k, v in sorted(groups.items())))
J["to_qkv"] = {"groups": {str(k): v for k, v in groups.items()}, "copies": {}}
say("copy (first device) | channels bit-equal to the bf16 checkpoint row | max abs diff | rel err % vs bf16 ckpt | "
    "vs fp32 ckpt | layout")
tot_eq = tot = 0
seen_rows = torch.zeros(C32.shape[0], dtype=torch.bool)
for dev0 in sorted(groups):
    W = load(DEV / f"block00.w.to_qkv.weight.dev{dev0:02d}.pt").float()
    W = W.reshape(W.shape[-2], W.shape[-1])
    best = None
    for orient, M in (("[in, out]", W.t()), ("[out, in]", W)):  # M: one row per output channel
        if M.shape[1] != C32.shape[1]:
            continue
        fd = M.double() @ r
        pos = torch.searchsorted(fcs, fd).clamp(1, len(fcs) - 1)
        lo, hi = fcs[pos - 1], fcs[pos]
        pick = torch.where((fd - lo).abs() <= (hi - fd).abs(), pos - 1, pos)
        idx = order[pick]
        ref = C16f[idx]
        eq = (M == ref).all(dim=1)
        cand = (int(eq.sum()), orient, idx, M, ref, eq)
        if best is None or cand[0] > best[0]:
            best = cand
    n_eq, orient, idx, M, ref, eq = best
    which = idx // (H * D)
    ch = idx % (H * D)
    head, j = ch // D, ch % D
    n_out = M.shape[0]
    per = n_out // 3
    blocks = []
    perm_ok = []
    for b in range(3):
        sl = slice(b * per, (b + 1) * per)
        kinds = sorted(set(which[sl].tolist()))
        kind = "qkv"[kinds[0]] if len(kinds) == 1 else "mixed" + str(kinds)
        hs = head[sl].reshape(-1, D)
        head_major = bool((hs == hs[:, :1]).all())
        jj = j[sl].reshape(-1, D)
        if bool((jj == PERM).all()):
            lay = "rotary pairs interleaved"
        elif bool((jj == torch.arange(D)).all()):
            lay = "checkpoint order"
        else:
            lay = "other order"
        blocks.append(f"{kind}: heads {int(hs.min())}-{int(hs.max())}{'' if head_major else ' (not head-major)'}, {lay}")
        perm_ok.append(lay)
    seen_rows[idx[eq]] = True
    tot_eq += n_eq
    tot += n_out
    row = {"devices": groups[dev0], "orientation": orient, "channels": n_out, "bit_equal": n_eq,
           "max_abs_diff": float((M - ref).abs().max()), "rel_vs_bf16_ckpt": rel(M, ref),
           "rel_vs_fp32_ckpt": rel(M, C32[idx]), "blocks": blocks}
    J["to_qkv"]["copies"][str(dev0)] = row
    say(f"dev {dev0:02d} {orient} | {n_eq} of {n_out} | {row['max_abs_diff']:.3g} | {row['rel_vs_bf16_ckpt']:.4f} | "
        f"{row['rel_vs_fp32_ckpt']:.3f} | " + " / ".join(blocks))
say(f"to_qkv.weight total: {tot_eq} of {tot} output channels bit-equal to the checkpoint row cast to bf16; "
    f"{int(seen_rows.sum())} of {C32.shape[0]} checkpoint rows found on the device")
J["to_qkv"].update(bit_equal=tot_eq, channels=tot, ckpt_rows_found=int(seen_rows.sum()), ckpt_rows=C32.shape[0])
brec = facts.get("to_qkv.bias", {})
ck_bias = [n for n in ("attn.to_q.bias", "attn.to_k.bias", "attn.to_v.bias") if n in sd]
say(f"to_qkv.bias: on the device {'present ' + str(brec.get('shape')) if brec.get('present') else 'none (' + str(brec.get('attr')) + ')'}; "
    f"in the checkpoint {ck_bias if ck_bias else 'none'}")
J["to_qkv"]["bias"] = {"device": brec.get("present"), "checkpoint": ck_bias}

# ---- norms (small): values as held, beside the checkpoint's ----
for role, key in (("norm_q", "attn.norm_q.weight"), ("norm_k", "attn.norm_k.weight"), ("norm1", "norm1.weight"),
                  ("norm2", "norm2.weight")):
    try:
        rec = facts.get(f"{role}.weight", {})
        if not rec.get("present"):
            say(f"{role}.weight: none on the device ({rec.get('attr')}); checkpoint {key} "
                f"{list(sd[key].shape) if key in sd else 'none'}")
            continue
        firsts = sorted({c["file_of"] for c in rec["copies"]})
        devw = [load(DEV / f"block00.w.{role}.weight.dev{d:02d}.pt").float().flatten() for d in firsts]
        ck = sd[key].float().flatten() if key in sd else None
        text = f"{role}.weight: device {rec['shape']} {rec['dtype']}, {len(firsts)} distinct copies"
        allw = torch.cat(devw)
        if ck is None:
            text += "; no such checkpoint key"
        else:
            c16 = ck.to(torch.bfloat16).float()
            if role in ("norm_q", "norm_k"):
                exp = c16[PERM] if ck.numel() == D else c16
                ok = [bool((w.reshape(-1, exp.numel()) == exp).all()) for w in devw]
                text += f"; checkpoint {list(sd[key].shape)}: each head's row bit-equal to it (bf16, rotary pairs interleaved): {ok}"
            else:
                same = allw.numel() == c16.numel() and bool((allw == c16).all())
                text += (f"; checkpoint {list(sd[key].shape)}: the copies joined in device order bit-equal to it (bf16): {same}"
                         f"; device values min {float(allw.min()):.4f} max {float(allw.max()):.4f}, "
                         f"checkpoint min {float(ck.min()):.4f} max {float(ck.max()):.4f}")
        say(text)
        J[role] = text
    except Exception as exc:  # noqa: BLE001
        say(f"{role}.weight: compare failed: {type(exc).__name__}: {str(exc)[:200]}")

Path(a.out + ".txt").write_text("\n".join(L) + "\n")
Path(a.out + ".json").write_text(json.dumps(J, indent=1))
print("WROTE", a.out + ".txt", flush=True)
