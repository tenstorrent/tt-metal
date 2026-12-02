"""adaln1123.py BASE_MODEL_DIR CONVERTER.py S3.safetensors OUT.json FILE.safetensors...   (CPU only, reads only)

Before a pruned single file is built into a regular H3 folder by task #1140's hybrid1140.py: how far its 51 AdaLN
linears are from base H3's, on all 1025 grid points of its curve table, without stopping at the builder's limit (2e-3).
Per file and linear:
  base_w   the builder's own check: base H3's  W @ silu(time_embedder(t)) + b  against the file's  W8 @ table[t] + b8
  basis    the file's own full-width linear, where it carries adaln_basis and adaln_mean (the ErosMax files do):
           W' = W8 @ basis, b' = b8 - W' @ mean, so  W' @ silu(time_embedder(t)) + b'  against the same  W8 @ table[t] + b8
  vs_s3    the file's  W8 @ table[t] + b8  against Sulphur 3's: 0 when the file left these tensors as Sulphur 3 has them
base_w over the limit with vs_s3 near 0 would be rounding only; with vs_s3 large the file's training moved them, and
base H3's linears do not stand for the file's.
Run through fasth3-cpu with python -I from another folder.
"""
import importlib.util
import json
import math
import os
import sys

import torch
from safetensors import safe_open

LIMIT = 2e-3  # hybrid1140.py's


def time_proj(t, dim=256):  # hybrid1140.py's
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def rel(a, b):
    return float((a - b).norm() / b.norm())


def main(base_dir, conv_path, s3_path, out, *files):
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    spec = importlib.util.spec_from_file_location("conv1123", conv_path)
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    base_t = os.path.join(base_dir, "transformer")
    wmap = json.load(open(os.path.join(base_t, "diffusion_pytorch_model.safetensors.index.json")))["weight_map"]

    def base(name):
        with safe_open(os.path.join(base_t, wmap[name]), "pt") as h:
            return h.get_tensor(name).float()

    stems = sorted(k[: -len(".weight")] for k in wmap if k.endswith(".weight") and (".adaln_proj.linear." in k or k.startswith("norm_out.linear.")))
    assert len(stems) == 51, len(stems)
    lin = torch.nn.functional.linear
    result = {"limit": LIMIT, "base": base_dir, "s3": s3_path, "files": {}}
    with safe_open(s3_path, "pt") as s3:
        s3_table = s3.get_tensor(conv.CURVE_TABLE_KEY).float()
        t = torch.arange(s3_table.shape[0], dtype=torch.float32) / (s3_table.shape[0] - 1)
        temb = lin(torch.nn.functional.silu(lin(time_proj(t), base("time_embedder.linear_1.weight"), base("time_embedder.linear_1.bias"))),
                   base("time_embedder.linear_2.weight"), base("time_embedder.linear_2.bias"))
        act = torch.nn.functional.silu(temb)
        for path in files:
            with safe_open(path, "pt") as f:
                keys = set(f.keys())
                source = {conv.comfy_key_to_diffusers(k): k for k in keys if k not in conv._DROPPED and k != conv.CURVE_TABLE_KEY and "qkv_proj" not in k}
                table = f.get_tensor(conv.CURVE_TABLE_KEY).float()
                has_basis = "adaln_basis" in keys and "adaln_mean" in keys
                basis, mean = (f.get_tensor("adaln_basis").float(), f.get_tensor("adaln_mean").float()) if has_basis else (None, None)
                rec = {"table_dtype": str(f.get_slice(conv.CURVE_TABLE_KEY).get_dtype()), "table_vs_s3": rel(table, s3_table), "has_basis": has_basis, "rows": []}
                if has_basis:
                    rec["table_from_basis"] = rel((act - mean) @ basis.T, table)  # is the table the activation's own coordinates on the basis
                    rec["act_from_table"] = rel(mean + table @ basis, act)
                for stem in stems:
                    key = source[stem + ".weight"][: -len(".weight")]
                    w, b = base(stem + ".weight"), base(stem + ".bias")
                    w8, b8 = f.get_tensor(key + ".weight").float(), f.get_tensor(key + ".bias").float()
                    small = table @ w8.T + b8
                    row = {"base": stem, "file": key, "base_w": rel(small, act @ w.T + b),
                           "vs_s3": rel(small, s3_table @ s3.get_tensor(key + ".weight").float().T + s3.get_tensor(key + ".bias").float()),
                           "w8_vs_s3": rel(w8, s3.get_tensor(key + ".weight").float()), "max_abs": float(small.abs().max())}
                    if has_basis:
                        wf = w8 @ basis
                        row["basis"] = rel(act @ wf.T + (b8 - wf @ mean), small)
                        row["w_basis_vs_base_w"] = rel(wf, w)
                    rec["rows"].append(row)
                for name in ("base_w", "vs_s3", "w8_vs_s3") + (("basis", "w_basis_vs_base_w") if has_basis else ()):
                    vals = sorted(r[name] for r in rec["rows"])
                    rec[name + "_worst"], rec[name + "_median"] = vals[-1], vals[len(vals) // 2]
                rec["over_limit"] = sum(1 for r in rec["rows"] if r["base_w"] >= LIMIT)
                result["files"][path] = rec
                print(f"ADALN1123 {os.path.basename(path)}: base_w worst {rec['base_w_worst']:.2e} median {rec['base_w_median']:.2e}, "
                      f"{rec['over_limit']} of 51 over {LIMIT:g}; vs_s3 worst {rec['vs_s3_worst']:.2e} median {rec['vs_s3_median']:.2e}; "
                      f"table vs s3 {rec['table_vs_s3']:.2e}" + (f"; basis worst {rec['basis_worst']:.2e} median {rec['basis_median']:.2e}; "
                      f"table from basis {rec['table_from_basis']:.2e}" if has_basis else "; no basis in the file"), flush=True)
    with open(out + ".tmp", "w") as fo:
        json.dump(result, fo, indent=1)
    os.replace(out + ".tmp", out)
    print("ADALN1123 done", out, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
