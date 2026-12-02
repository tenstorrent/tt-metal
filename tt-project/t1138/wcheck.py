"""t1138 weight check: is (10Eros-Max Turbo - non-Turbo) a known step adapter?

Reads single tensors only (safetensors header + one byte range each), never a whole model.
For each chosen weight (diffusers name) it writes one JSON line with
  norms of base H3, non-Turbo N, Turbo T, D = T - N, E = N - base, F = T - base;
  the singular-value spectrum of D (energy in the top k, rank for 90% / 99%, stable rank);
  per adapter: |delta|, cosine of delta with D, E and F, the least-squares coefficient of delta in D,
  and the share of D's energy inside the adapter's own row and column spaces;
  a joint least-squares fit of D on all adapters' deltas (R^2) and the adapters' own cosine matrix.
Usage: wcheck.py OUT.jsonl
"""
import json
import struct
import sys
import time

import torch

torch.set_num_threads(4)

V1N = "/home/sulphur/models/v1/v1n.safetensors"
V1T = "/home/sulphur/models/v1/v1t.safetensors"
V1TM025 = "/home/sulphur/models/v1/v1tm025.safetensors"
MYSTIC = "/home/sulphur/models/mystic-h3/MysticXXX_MMH3-V5.safetensors"
BASE_DIR = "/home/smarton/models/minimax-h3/transformer/"
LX = "/home/smarton/models/lightx2v-h3-turbo/"
ADAPTERS = {
    # name: (path, key prefix, A suffix, B suffix)
    "lightx2v_fl2v_4step_v1.3": (LX + "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors", "", ".lora_A.default.weight", ".lora_B.default.weight"),
    "lightx2v_fl2v_4step_v1.2": (LX + "minimax_h3_fl2v_turbo_4step_v1.2_768p_bf16.safetensors", "", ".lora_A.default.weight", ".lora_B.default.weight"),
    "lightx2v_fl2v_4step_v1.0": (LX + "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors", "", ".lora_A.default.weight", ".lora_B.default.weight"),
    "lightx2v_ref2v_4step_v1.0": (LX + "minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors", "", ".lora_A.default.weight", ".lora_B.default.weight"),
    "lightx2v_ref2v_8step_v1.0": (LX + "minimax_h3_ref2v_turbo_8step_v1.0_768p_bf16.safetensors", "", ".lora_A.default.weight", ".lora_B.default.weight"),
    "hyperflow_8step_v1.0": (LX + "minimax_h3_hyperflow_8step_v1.0.safetensors", "transformer.", ".lora_A.weight", ".lora_B.weight"),
    "fasth3_dense_4step_v1": ("/home/smarton/models/fasth3-preview-v1-lora/dense-datafree/adapter_model.safetensors", "", ".lora_A.weight", ".lora_B.weight"),
    "fasth3_vsa_4step_v1": ("/home/smarton/models/fasth3-preview-v1-lora/vsa-datafree/adapter_model.safetensors", "", ".lora_A.weight", ".lora_B.weight"),
}

_HDR = {}
_DT = {"BF16": (torch.bfloat16, 2), "F32": (torch.float32, 4), "F16": (torch.float16, 2), "F64": (torch.float64, 8)}


def header(path):
    if path not in _HDR:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        meta = h.pop("__metadata__", {}) or {}
        _HDR[path] = (h, meta, 8 + n)
    return _HDR[path]


def has(path, name):
    return name in header(path)[0]


def tensor(path, name, rows=None):
    """One tensor as fp32; `rows` = (start, stop) reads only those leading-dimension rows."""
    h, _, off = header(path)
    e = h[name]
    dt, size = _DT[e["dtype"]]
    shape = list(e["shape"])
    begin, end = e["data_offsets"]
    if rows is not None:
        per_row = size
        for s in shape[1:]:
            per_row *= s
        begin, end = begin + rows[0] * per_row, begin + rows[1] * per_row
        shape[0] = rows[1] - rows[0]
    with open(path, "rb") as f:
        f.seek(off + begin)
        buf = bytearray(f.read(end - begin))
    return torch.frombuffer(buf, dtype=dt).reshape(shape).float()


_BASE_INDEX = None


def base_tensor(name):
    global _BASE_INDEX
    if _BASE_INDEX is None:
        with open(BASE_DIR + "diffusion_pytorch_model.safetensors.index.json") as f:
            _BASE_INDEX = json.load(f)["weight_map"]
    return tensor(BASE_DIR + _BASE_INDEX[name], name)


def comfy_weight(path, block, module):
    """A 10Eros-Max (ComfyUI layout) weight in the diffusers layout, as convert_comfy_minimax_h3.py maps it."""
    p = f"blocks.{block}."
    if module in ("attn.to_q", "attn.to_k", "attn.to_v"):
        third = header(path)[0][p + "attn.qkv_proj.weight"]["shape"][0] // 3
        i = "qkv".index(module[-1])
        return tensor(path, p + "attn.qkv_proj.weight", rows=(i * third, (i + 1) * third))
    if module == "attn.to_out.0":
        return tensor(path, p + "attn.out_proj.weight")
    if module == "ff.net.2":
        return tensor(path, p + "mlp.fc2.weight")
    if module == "ff.net.0.proj":
        w = tensor(path, p + "mlp.fc1.weight")  # [gate; value] -> diffusers [value; gate]
        gate, value = w.chunk(2, dim=0)
        return torch.cat([value, gate], dim=0)
    raise KeyError(module)


def adapter_delta(name, target):
    """(delta fp32, A, B, scale) of one adapter on `target` (diffusers module name), or None."""
    path, prefix, sa, sb = ADAPTERS[name]
    ka, kb = prefix + target + sa, prefix + target + sb
    if not (has(path, ka) and has(path, kb)):
        return None
    a, b = tensor(path, ka), tensor(path, kb)
    meta = header(path)[1]
    alpha = meta.get("alpha") or meta.get("training_alpha") or meta.get("lora_alpha")
    if has(path, prefix + target + ".alpha"):
        alpha = tensor(path, prefix + target + ".alpha").item()
    scale = 1.0 if alpha is None else float(alpha) / a.shape[0]
    delta = scale * (b @ a)
    kd = prefix + target + ".diff"
    extra = has(path, kd)
    if extra:
        delta = delta + tensor(path, kd)
    return delta, a, b, scale, extra


def fro(x):
    return float(torch.linalg.vector_norm(x.double()))


def cos(x, y):
    return float((x.double() * y.double()).sum() / (torch.linalg.vector_norm(x.double()) * torch.linalg.vector_norm(y.double()) + 1e-30))


def spectrum(d):
    """Singular values of d (descending) through the smaller Gram matrix in fp64."""
    x = d.double()
    g = x.T @ x if x.shape[0] >= x.shape[1] else x @ x.T
    ev = torch.linalg.eigvalsh(g).flip(0).clamp_min(0)
    return ev.sqrt()


def spectrum_stats(s):
    e = s**2
    tot = float(e.sum())
    c = torch.cumsum(e, 0) / tot
    out = {f"top{k}": round(float(c[k - 1]), 5) for k in (1, 8, 16, 32, 64, 128, 256, 512, 1024) if k <= len(s)}
    out["rank90"] = int((c < 0.90).sum()) + 1
    out["rank99"] = int((c < 0.99).sum()) + 1
    out["stable_rank"] = round(tot / float(e[0]), 2)
    out["full_rank"] = len(s)
    out["sigma"] = [round(float(v), 5) for v in s[[0, 15, 63, 127, 255, 511, 1023, len(s) - 1]]]
    return out


def one(block, module, out, svd_e=False):
    t0 = time.time()
    target = f"transformer_blocks.{block}.{module}"
    n, t = comfy_weight(V1N, block, module), comfy_weight(V1T, block, module)
    base = base_tensor(target + ".weight")
    d, e, f = t - n, n - base, t - base
    rec = {
        "target": target,
        "shape": list(n.shape),
        "norm": {"base": fro(base), "N": fro(n), "T": fro(t), "D=T-N": fro(d), "E=N-base": fro(e), "F=T-base": fro(f)},
        "cos(D,E)": round(cos(d, e), 5),
        "cos(N,base)": round(cos(n, base), 6),
        "cos(T,N)": round(cos(t, n), 6),
    }
    rec["spectrum_D"] = spectrum_stats(spectrum(d))
    if svd_e:
        rec["spectrum_E"] = spectrum_stats(spectrum(e))
    dn = fro(d)
    deltas = {}
    rec["adapters"] = {}
    for name in ADAPTERS:
        got = adapter_delta(name, target)
        if got is None:
            rec["adapters"][name] = None
            continue
        delta, a, b, scale, extra = got
        deltas[name] = delta
        qa = torch.linalg.qr(a.double().T).Q  # row space of the delta, [in, r]
        qb = torch.linalg.qr(b.double()).Q  # column space, [out, r]
        dd = d.double()
        rows = float(torch.linalg.vector_norm(dd @ qa) ** 2) / dn**2
        cols = float(torch.linalg.vector_norm(qb.T @ dd) ** 2) / dn**2
        both = float(torch.linalg.vector_norm(qb.T @ dd @ qa) ** 2) / dn**2
        r = a.shape[0]
        rec["adapters"][name] = {
            "rank": r,
            "scale": scale,
            "has_diff": extra,
            "norm": fro(delta),
            "cos(D,delta)": round(cos(d, delta), 5),
            "cos(E,delta)": round(cos(e, delta), 5),
            "cos(F,delta)": round(cos(f, delta), 5),
            "coef_in_D": round(float((d.double() * delta.double()).sum() / (delta.double() ** 2).sum()), 5),
            "D_energy_in_rowspace": round(rows, 5),
            "D_energy_in_colspace": round(cols, 5),
            "D_energy_in_both": round(both, 5),
            "chance_rowspace": round(r / d.shape[1], 5),
            "chance_colspace": round(r / d.shape[0], 5),
        }
    names = list(deltas)
    if names:
        k = len(names)
        dot = lambda x, y: float(torch.dot(x.flatten(), y.flatten()))  # fp32 dot, summed pairwise by torch
        gram = torch.zeros(k, k, dtype=torch.float64)
        for i in range(k):
            for j in range(i, k):
                gram[i, j] = gram[j, i] = dot(deltas[names[i]], deltas[names[j]])
        rhs = torch.tensor([dot(deltas[x], d) for x in names], dtype=torch.float64)
        coef = torch.linalg.lstsq(gram, rhs.unsqueeze(1)).solution.squeeze(1)
        fit = torch.zeros_like(d)
        for c, x in zip(coef, names):
            fit += float(c) * deltas[x]
        rec["joint_fit"] = {
            "adapters": names,
            "coef": [round(float(c), 5) for c in coef],
            "R2": round(1 - fro(d - fit) ** 2 / dn**2, 5),
        }
        nrm = gram.diag().sqrt()
        rec["adapter_cos"] = [[round(float(gram[i, j] / (nrm[i] * nrm[j])), 4) for j in range(k)] for i in range(k)]
        del fit
    rec["seconds"] = round(time.time() - t0, 1)
    out.write(json.dumps(rec) + "\n")
    out.flush()


def mystic(block, key, out):
    """Is the served Mystic fuse (v1tm025 - v1t) the Mystic LoRA at 0.25? ComfyUI layout, one weight."""
    name = f"blocks.{block}.{key}.weight"
    t, tm = tensor(V1T, name), tensor(V1TM025, name)
    a = tensor(MYSTIC, f"diffusion_model.blocks.{block}.{key}.lora_A.weight")
    b = tensor(MYSTIC, f"diffusion_model.blocks.{block}.{key}.lora_B.weight")
    delta, d = b @ a, tm - t
    rec = {
        "mystic_target": name,
        "norm": {"T": fro(t), "v1tm025-v1t": fro(d), "B@A": fro(delta)},
        "cos(v1tm025-v1t, B@A)": round(cos(d, delta), 5),
        "coef": round(float((d.double() * delta.double()).sum() / (delta.double() ** 2).sum()), 5),
        "rank": a.shape[0],
        "residual_norm_at_0.25": fro(d - 0.25 * delta),
    }
    out.write(json.dumps(rec) + "\n")
    out.flush()


def main():
    with open(sys.argv[1], "a") as out:
        mystic(12, "attn.qkv_proj", out)
        mystic(37, "mlp.fc2", out)
        first = [(12, "attn.to_q"), (12, "attn.to_out.0"), (12, "ff.net.2")]
        rest = [(b, m) for b in (2, 25, 37, 47) for m in ("attn.to_q", "attn.to_out.0")] + [
            (37, "ff.net.2"),
            (12, "attn.to_v"),
            (37, "ff.net.0.proj"),
        ]
        for i, (b, m) in enumerate(first + rest):
            one(b, m, out, svd_e=i < 3)
        out.write(json.dumps({"done": True}) + "\n")


if __name__ == "__main__":
    main()
