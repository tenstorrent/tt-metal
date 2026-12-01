"""t1108: Mystic 0.25 as sulphur serves it (/home/sulphur/models/v1/v1tm025.safetensors, ComfyUI "pruned" layout),
re-packed in memory into the layout tt-metal main's MiniMax H3 transformer loads. Driver side only: no file of main
is edited, nothing is written to disk here.

Main has no loader for this file: it wants diffusers names, a time embedder and AdaLN linears with 2688 inputs,
`adaln_proj(silu(time_embedder(t)))`. The file has ComfyUI names, no time embedder, a table `adaln_t_table`
[1025, 8] and AdaLN linears with 8 inputs; it is served as `W8 @ lerp(adaln_t_table, t) + b8` (ltx-rt's
models/tt_dit/pipelines/minimax_h3/comfy_layout.py, ComfyUI's comfy/ldm/minimax/model.py).

The re-pack:
- names, the qkv split and the fc1 [gate; value] -> [value; gate] swap as ltx-rt's convert_comfy_state_dict;
- the time embedder of base H3 (/home/smarton/models/minimax-h3/transformer, fp32), which the table was cut from:
  with X(t) = silu(time_embedder(t)) and C0 = (X - adaln_mean) @ adaln_basis^T, the table is C0 @ A^T + d for an
  8x8 A and an offset d (least squares over the 1025 grid points; `fit` gives the residual);
- every AdaLN linear unfolded to 2688 inputs: W' = bf16(W8 @ A @ adaln_basis),
  b' = bf16(b8 + W8 @ d - W' @ adaln_mean), so W' @ X(t) + b' = W8 @ table(t) + b8 up to the fit and bf16;
- each tensor cast to the dtype base H3's checkpoint has under that name (main reads proj_in, audio_proj_in,
  proj_out and audio_proj_out as fp32), key set and shapes asserted equal to base H3's.

`python -I repack1108.py check` (through fasth3-cpu): headers against base H3, the fit, the AdaLN error against the
served formula at the timesteps the 4- and 8-forward jobs sample, and a layout check on real data.
"""
import json
import math
import struct
import sys
import time

import torch
from safetensors import safe_open

MYSTIC = "/home/sulphur/models/v1/v1tm025.safetensors"
BASE = "/home/smarton/models/minimax-h3/transformer"
TAG = "mystic025unfold"
TABLE = "adaln_t_table"
_PREFIX_RENAMES = (("blocks.", "transformer_blocks."),)
_RENAMES = (
    ("token_refiner.blocks.", "token_refiner.refiner_blocks."),
    ("time_embedder.proj_in.", "time_embedder.linear_1."),
    ("time_embedder.proj_out.", "time_embedder.linear_2."),
    ("video_patch_proj.", "proj_in."),
    ("audio_patch_proj.", "audio_proj_in."),
    ("condition_proj.", "context_embedder."),
    ("final_layer.norm.", "norm_out.norm."),
    ("final_layer.adaln_proj.linear.", "norm_out.linear."),
    ("final_layer.video_out.", "proj_out."),
    ("final_layer.audio_out.", "audio_proj_out."),
    (".attn.q_norm.", ".attn.norm_q."),
    (".attn.k_norm.", ".attn.norm_k."),
    (".attn.out_proj.", ".attn.to_out.0."),
    (".mlp.fc1.", ".ff.net.0.proj."),
    (".mlp.fc2.", ".ff.net.2."),
)
_DROPPED = ("rope.inv_freq", "adaln_basis", "adaln_mean", TABLE)
_TIME_KEYS = tuple(f"time_embedder.{k}" for k in ("linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias"))
_DTYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16, "F64": torch.float64}
silu = torch.nn.functional.silu


def rename(key):
    for old, new in _PREFIX_RENAMES:
        if key.startswith(old):
            key = new + key[len(old) :]
    for old, new in _RENAMES:
        key = key.replace(old, new)
    return key


def is_adaln_weight(key):
    return key.endswith("adaln_proj.linear.weight")


def convert(key, tensor):
    """One ComfyUI tensor as [(diffusers name, tensor)]; the AdaLN linears and the dropped keys are not for this."""
    new = rename(key)
    if new.endswith("qkv_proj.weight"):
        stem = new[: -len("qkv_proj.weight")]
        return [(f"{stem}to_{p}.weight", part.contiguous()) for p, part in zip("qkv", tensor.chunk(3, dim=0))]
    if new.endswith(".ff.net.0.proj.weight") or new.endswith(".ff.net.0.proj.bias"):
        gate, value = tensor.chunk(2, dim=0)
        return [(new, torch.cat([value, gate], dim=0))]
    return [(new, tensor)]


def header(path):
    with open(path, "rb") as f:
        h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    h.pop("__metadata__", None)
    return {k: (list(v["shape"]), v["dtype"]) for k, v in h.items()}


def base_map():
    return json.load(open(f"{BASE}/diffusion_pytorch_model.safetensors.index.json"))["weight_map"]


def base_headers():
    out = {}
    for shard in sorted(set(base_map().values())):
        out.update(header(f"{BASE}/{shard}"))
    return out


def base_tensor(key, wm=None):
    with safe_open(f"{BASE}/{(wm or base_map())[key]}", framework="pt", device="cpu") as h:
        return h.get_tensor(key)


def plan(mystic_header, in_dim):
    """Diffusers name -> shape the re-pack gives, from the file's header alone."""
    out = {}
    for key, (shape, _) in mystic_header.items():
        if key in _DROPPED:
            continue
        new = rename(key)
        if is_adaln_weight(key):
            out[new] = [shape[0], in_dim]
        elif new.endswith("qkv_proj.weight"):
            stem = new[: -len("qkv_proj.weight")]
            for p in "qkv":
                out[f"{stem}to_{p}.weight"] = [shape[0] // 3, *shape[1:]]
        else:
            out[new] = list(shape)
    return out


def x_of(t, te):
    """silu(time_embedder(t)) as main computes it, float64: cos-first sinusoid, max period 10000, t in [0, 1]."""
    l1, b1, l2, b2 = (v.double() for v in te)
    half = l1.shape[1] // 2
    factor = torch.exp(-math.log(10000.0) * torch.arange(half, dtype=torch.float64) / half)
    emb = t.double()[:, None] * factor[None]
    e = torch.cat([emb.cos(), emb.sin()], dim=-1)
    return silu(silu(e @ l1.T + b1) @ l2.T + b2)


def fit(table, basis, mean, te):
    """A [8, 8], d [8] with table ~ ((X - mean) @ basis^T) @ A^T + d over the table's grid, and the max residual."""
    grid = table.shape[0]
    c0 = (x_of(torch.arange(grid, dtype=torch.float64) / (grid - 1), te) - mean) @ basis.T
    design = torch.cat([c0, torch.ones(grid, 1, dtype=torch.float64)], dim=1)
    sol = torch.linalg.lstsq(design, table).solution
    return sol[:-1].T, sol[-1], float((design @ sol - table).abs().max())


def unfold(w8, b8, proj, d, mean):
    """The 2688-input bf16 weight and bias of one AdaLN linear. proj = A @ basis [8, 2688] float64."""
    wq = (w8.float() @ proj.float()).to(torch.bfloat16)
    bias = b8.double() + w8.double() @ d - (wq.float() @ mean.float()).double()
    return wq, bias.to(torch.bfloat16)


def lerp_table(table, t):
    grid = table.shape[0]
    pos = t.double().clamp(0, 1) * (grid - 1)
    i0 = pos.floor().long().clamp(max=grid - 2)
    return torch.lerp(table[i0], table[i0 + 1], (pos - i0.double()).unsqueeze(-1))


def repack(log=print, path=MYSTIC):
    """The whole state dict main's transformer loads, and a record of what was done."""
    t0 = time.time()
    base = base_headers()
    wm = base_map()
    te = [base_tensor(k, wm) for k in _TIME_KEYS]
    out = {}
    with safe_open(path, framework="pt", device="cpu") as h:
        keys = list(h.keys())
        table, basis, mean = (h.get_tensor(k).double() for k in (TABLE, "adaln_basis", "adaln_mean"))
        a, d, resid = fit(table, basis, mean, te)
        proj = a @ basis
        log(f"[repack] fit residual {resid:.2e} (table max {float(table.abs().max()):.2f}) at {time.time() - t0:.0f} s")
        unfolded = 0
        for key in keys:
            if key in _DROPPED or key.endswith("adaln_proj.linear.bias"):
                continue
            tensor = h.get_tensor(key)
            if is_adaln_weight(key):
                bias_key = key[: -len("weight")] + "bias"
                w, b = unfold(tensor, h.get_tensor(bias_key), proj, d, mean)
                out[rename(key)], out[rename(bias_key)] = w, b
                unfolded += 1
                continue
            for name, value in convert(key, tensor):
                out[name] = value
    for key, value in zip(_TIME_KEYS, te):
        out[key] = value
    missing, extra = sorted(set(base) - set(out)), sorted(set(out) - set(base))
    if missing or extra:
        raise RuntimeError(f"re-pack keys differ from base H3: missing {missing[:5]} extra {extra[:5]}")
    casts = {}
    for key, (shape, dtype) in base.items():
        if list(out[key].shape) != shape:
            raise RuntimeError(f"re-pack shape of {key}: {list(out[key].shape)} against base {shape}")
        want = _DTYPES[dtype]
        if out[key].dtype != want:
            casts[key] = f"{out[key].dtype}->{want}".replace("torch.", "")
            out[key] = out[key].to(want)
    info = {
        "file": path,
        "tensors": len(out),
        "bytes": sum(v.numel() * v.element_size() for v in out.values()),
        "adaln_linears_unfolded": unfolded,
        "fit_max_residual": resid,
        "casts": casts,
        "seconds": round(time.time() - t0, 1),
    }
    log(f"[repack] {info['tensors']} tensors, {info['bytes'] / 1e9:.1f} GB, {unfolded} AdaLN linears unfolded, "
        f"{len(casts)} cast to base dtype, {info['seconds']} s")
    return out, info


def sampled_timesteps():
    def shift(s, sig):
        return s * sig / (1 + (s - 1) * sig)

    ts = {1.0}
    for n in (5, 9):
        for s in (12.0, 3.0):
            sig = shift(s, torch.linspace(1, 0, n, dtype=torch.float64))
            for v in (1 - sig[:-1]).tolist():
                ts.add(round(v, 9))
                ts.add(round(max(v, 0.999), 9))
    return torch.tensor(sorted(ts), dtype=torch.float64)


def check(path=MYSTIC):
    torch.set_num_threads(4)
    bf16 = lambda v: v.to(torch.bfloat16).to(v.dtype)
    cos = lambda x, y: float(torch.nn.functional.cosine_similarity(x.double().flatten(), y.double().flatten(), dim=0))
    mh, base, wm = header(path), base_headers(), base_map()
    te = [base_tensor(k, wm) for k in _TIME_KEYS]
    in_dim = te[2].shape[0]
    want = plan(mh, in_dim)
    for key in _TIME_KEYS:
        want[key] = base[key][0]
    missing, extra = sorted(set(base) - set(want)), sorted(set(want) - set(base))
    shapes = [k for k in want if k in base and want[k] != base[k][0]]
    src_dtype = {}
    for key, (_, dtype) in mh.items():
        src_dtype.setdefault(dtype, 0)
        src_dtype[dtype] += 1
    fp32 = sorted(k for k, (_, dt) in base.items() if dt != "BF16")
    print(f"headers: mystic {len(mh)} keys {src_dtype}; base {len(base)} keys; re-pack {len(want)} keys; "
          f"missing {missing[:6]} extra {extra[:6]} shape mismatches {shapes[:6]}")
    print(f"base keys not bf16 ({len(fp32)}): {[(k, base[k][1]) for k in fp32]}")
    ok = not (missing or extra or shapes)
    with safe_open(path, framework="pt", device="cpu") as h:
        table, basis, mean = (h.get_tensor(k).double() for k in (TABLE, "adaln_basis", "adaln_mean"))
        a, d, resid = fit(table, basis, mean, te)
        proj = a @ basis
        print(f"fit: max |fit - table| {resid:.2e}, table max {float(table.abs().max()):.3f}")
        ts = sampled_timesteps()
        print("sampled timesteps", [round(v, 5) for v in ts.tolist()])
        x = x_of(ts, te)
        ref_c = lerp_table(table, ts)
        print(f"|X| {float(x.norm(dim=1).mean()):.2f}  |X - mean| {float((x - mean).norm(dim=1).mean()):.2f}  "
              f"|mean| {float(mean.norm()):.2f}")
        for name in ("blocks.0.adaln_proj", "blocks.25.adaln_proj", "blocks.49.adaln_proj", "final_layer.adaln_proj"):
            w8, b8 = h.get_tensor(f"{name}.linear.weight"), h.get_tensor(f"{name}.linear.bias")
            t0 = time.time()
            wq, bq = unfold(w8, b8, proj, d, mean)
            took = time.time() - t0
            ref = ref_c @ w8.double().T + b8.double()
            part = ref - ref.mean(dim=0, keepdim=True)
            row = [name, f"unfold {took:.1f} s"]
            for label, xin in (("x f64", x), ("x bf16", bf16(x.float()).double())):
                got = xin @ wq.double().T + bq.double()
                err = got - ref
                row.append(f"{label}: rel whole {float(err.norm() / ref.norm()):.2e}, of time part "
                           f"{float(err.norm() / part.norm()):.2e}, worst step {float((err.norm(dim=1) / part.norm(dim=1).clamp(min=1e-9)).max()):.2e}")
            # the output is bf16 on both trees: the served formula's own bf16 rounding, for scale
            row.append(f"bf16 grain of the output itself: of time part {float((bf16(ref.float()).double() - ref).norm() / part.norm()):.2e}")
            print("  ".join(row))
        # layout on real data: a fine-tune stays close to base H3 under the right mapping only
        for key in ("blocks.0.attn.qkv_proj.weight", "blocks.0.mlp.fc1.weight", "blocks.0.mlp.fc2.weight",
                    "blocks.0.attn.out_proj.weight", "video_patch_proj.weight", "final_layer.video_out.weight"):
            tensor = h.get_tensor(key)
            for new, value in convert(key, tensor):
                line = f"layout {key} -> {new}: cos with base {cos(value, base_tensor(new, wm)):.4f}"
                if ".ff.net.0.proj." in new:
                    line += f" (unswapped {cos(tensor, base_tensor(new, wm)):.4f})"
                print(line)
            if key.endswith("qkv_proj.weight"):
                q, k, _ = tensor.chunk(3, dim=0)
                print(f"layout {key}: q against base to_k {cos(q, base_tensor(rename(key)[:-len('qkv_proj.weight')] + 'to_k.weight', wm)):.4f}")
    print("HEADERS_OK" if ok else "HEADERS_DIFFER")
    return 0 if ok else 1


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:
        sys.exit(check(*sys.argv[2:3]))
    if sys.argv[1:2] == ["dry"]:  # the whole re-pack once on the CPU, nothing kept
        torch.set_num_threads(4)
        state, info = repack(path=sys.argv[2])
        print("DRY_OK", json.dumps({k: v for k, v in info.items() if k != "casts"}), len(info["casts"]), "casts")
        sys.exit(0)
    sys.exit(2)
