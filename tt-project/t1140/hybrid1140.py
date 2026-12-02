"""hybrid1140.py S3.safetensors BASE_MODEL_DIR OUT_DIR CONVERTER.py: Sulphur 3 as a regular (Diffusers-layout) H3 folder.

tt-metal main and the tree's adapter pipeline load a model folder, not a ComfyUI single file. OUT_DIR gets
  transformer/   base H3's 14 shards by name and tensor order, with every tensor Sulphur 3 publishes taken from
                 s3.safetensors (the tree's own converter: names, q/k/v split, fc1 halves swapped), config.json and the
                 index copied from base H3
  the rest       links to base H3's folders (text encoder, VAE, audio, scheduler, tokenizer, processor)
Sulphur 3's file is pruned: it has no time embedder and its AdaLN linears take an 8-wide curve table (adaln_t_table)
in place of the 2688-wide time embedding. Those 106 tensors (time_embedder.*, *.adaln_proj.linear.*, norm_out.linear.*)
come from base H3, and for each of the 51 AdaLN linears the script checks, on all 1025 grid points of the table, that
base H3's path  W @ silu(time_embedder(t)) + b  gives what Sulphur 3's  W8 @ table[t] + b8  gives; the worst relative
error is written to OUT_DIR/SOURCE.json and a linear over LIMIT stops the build.
CPU only, one shard in memory at a time. Run with python -I from another directory, through fasth3-cpu.
"""
import hashlib
import importlib.util
import json
import math
import os
import struct
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

LIMIT = 2e-3
MEM_FLOOR_KB = 120 * 1024 * 1024  # host rule of 03:05 PST 12-02: no CPU merge starts under 120 GB available
PARTS = ("audio_scheduler", "audio_vae", "processor", "scheduler", "text_encoder", "tokenizer", "vae", "transformer_ref",
         "model_index.json", "modular_model_index.json", "LICENSE")


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return {k: v for k, v in json.loads(f.read(n)).items() if k != "__metadata__"}


def mem_available_kb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    raise RuntimeError("no MemAvailable")


def base_own(name):
    return name.startswith("time_embedder.") or ".adaln_proj.linear." in name or name.startswith("norm_out.linear.")


def time_proj(t, dim=256):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def main():
    s3_path, base_dir, out_dir, conv_path = sys.argv[1:5]
    torch.set_num_threads(4)
    n = 0
    while mem_available_kb() < MEM_FLOOR_KB:
        n += 1
        if n > 240:
            print("HYBRID1140 stopped: under 120 GB available for 4 h", flush=True)
            sys.exit(75)
        print(f"HYBRID1140 waits: MemAvailable {mem_available_kb() / 1048576:.0f} GB under 120 GB", flush=True)
        time.sleep(60)
    spec = importlib.util.spec_from_file_location("conv1140", conv_path)
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)

    base_t = os.path.join(base_dir, "transformer")
    index = json.load(open(os.path.join(base_t, "diffusion_pytorch_model.safetensors.index.json")))
    shards = sorted(set(index["weight_map"].values()))
    s3_hdr = header(s3_path)
    source = {}  # diffusers name -> Sulphur 3 key
    for key in s3_hdr:
        if key in conv._DROPPED or key == conv.CURVE_TABLE_KEY:
            continue
        new = conv.comfy_key_to_diffusers(key)
        for name in conv._qkv_names(new) if new.endswith("qkv_proj.weight") else [new]:
            assert name not in source, name
            source[name] = key
    names = set(index["weight_map"])
    own = sorted(k for k in names if base_own(k))
    missing = sorted(k for k in names if not base_own(k) and k not in source)
    extra = sorted(k for k in source if k not in names)
    pruned = sorted(k for k in source if base_own(k))
    assert not missing and not extra, (missing[:5], extra[:5])
    assert len(own) == 106 and len(names) == 638, (len(own), len(names))
    print(f"HYBRID1140 plan: {len(names) - len(own)} tensors from Sulphur 3, {len(own)} from base H3 "
          f"({len(pruned)} of them stand for Sulphur 3's pruned AdaLN linears)", flush=True)

    tmp = out_dir + ".building"
    os.makedirs(os.path.join(tmp, "transformer"), exist_ok=True)
    rec = {"s3": s3_path, "s3_bytes": os.path.getsize(s3_path), "base": base_dir, "from_s3": len(names) - len(own),
           "from_base": own, "limit": LIMIT, "adaln": [], "shards": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    with safe_open(s3_path, "pt") as s3:
        table = s3.get_tensor(conv.CURVE_TABLE_KEY).float()
        t = torch.arange(table.shape[0], dtype=torch.float32) / (table.shape[0] - 1)
        te = {}
        for shard in shards:
            with safe_open(os.path.join(base_t, shard), "pt") as h:
                for k in h.keys():
                    if k.startswith("time_embedder."):
                        te[k] = h.get_tensor(k).float()
        lin = torch.nn.functional.linear
        temb = lin(torch.nn.functional.silu(lin(time_proj(t), te["time_embedder.linear_1.weight"], te["time_embedder.linear_1.bias"])),
                   te["time_embedder.linear_2.weight"], te["time_embedder.linear_2.bias"])
        act = torch.nn.functional.silu(temb)
        last = (None, None)
        for shard in shards:
            dst = os.path.join(tmp, "transformer", shard)
            if os.path.exists(dst) and os.path.exists(tmp + "/progress.json") and shard in json.load(open(tmp + "/progress.json")):
                rec["shards"][shard] = json.load(open(tmp + "/progress.json"))[shard]
                rec["adaln"] += rec["shards"][shard].pop("adaln_rows", [])
                print(f"HYBRID1140 {shard}: kept from an earlier run", flush=True)
                continue
            out, rows = {}, []
            with safe_open(os.path.join(base_t, shard), "pt") as h:
                for name in h.keys():
                    base = h.get_slice(name)
                    if base_own(name):
                        out[name] = h.get_tensor(name)
                        if name.endswith(".weight") and not name.startswith("time_embedder."):
                            stem = name[: -len(".weight")]
                            w, b = out[name].float(), h.get_tensor(stem + ".bias").float() if stem + ".bias" in h.keys() else None
                            if b is None:  # the bias sits in another shard
                                with safe_open(os.path.join(base_t, index["weight_map"][stem + ".bias"]), "pt") as h2:
                                    b = h2.get_tensor(stem + ".bias").float()
                            key = source[name][: -len(".weight")]
                            w8, b8 = s3.get_tensor(key + ".weight").float(), s3.get_tensor(key + ".bias").float()
                            full, small = act @ w.T + b, table @ w8.T + b8
                            per = (small - full).norm(dim=1) / full.norm(dim=1)
                            row = {"base": stem, "s3": key, "rel_err": float((small - full).norm() / full.norm()),
                                   "rel_err_worst_grid_point": float(per.max()), "max_abs_diff": float((small - full).abs().max()),
                                   "max_abs": float(full.abs().max())}
                            rows.append(row)
                            print("HYBRID1140 adaln", json.dumps(row), flush=True)
                            assert row["rel_err"] < LIMIT, row
                            del w, b, w8, b8, full, small
                        continue
                    key = source[name]
                    if last[0] != key:
                        last = (key, conv.convert_comfy_state_dict({key: s3.get_tensor(key)}))
                    tensor = last[1][name]
                    assert list(tensor.shape) == list(base.get_shape()), (name, tensor.shape, base.get_shape())
                    out[name] = tensor.contiguous()
            dtypes = sorted({str(v.dtype) for v in out.values()})
            save_file(out, dst + ".tmp", metadata={"format": "pt"})
            os.replace(dst + ".tmp", dst)
            got, want = header(dst), header(os.path.join(base_t, shard))
            assert set(got) == set(want), shard
            bad = [k for k in want if got[k]["shape"] != want[k]["shape"] or got[k]["dtype"] != want[k]["dtype"]]
            assert not bad, (shard, bad[:5], got[bad[0]], want[bad[0]])
            rec["shards"][shard] = {"tensors": len(out), "bytes": os.path.getsize(dst), "dtypes": dtypes}
            rec["adaln"] += rows
            prog = json.load(open(tmp + "/progress.json")) if os.path.exists(tmp + "/progress.json") else {}
            prog[shard] = dict(rec["shards"][shard], adaln_rows=rows)
            json.dump(prog, open(tmp + "/progress.json.tmp", "w"))
            os.replace(tmp + "/progress.json.tmp", tmp + "/progress.json")
            print(f"HYBRID1140 {shard}: {len(out)} tensors, {os.path.getsize(dst) / 1e9:.2f} GB, {dtypes}, "
                  f"MemAvailable {mem_available_kb() / 1048576:.0f} GB", flush=True)
            del out
        # spot check against the raw file: one q/k/v split and one fc1 swap, read back from the written shards
        for name in ("transformer_blocks.17.attn.to_k.weight", "transformer_blocks.31.ff.net.0.proj.weight"):
            raw = s3.get_tensor(source[name])
            with safe_open(os.path.join(tmp, "transformer", index["weight_map"][name]), "pt") as h:
                got = h.get_tensor(name)
            if name.endswith("to_k.weight"):
                third = raw.shape[0] // 3
                ok = torch.equal(got, raw[third : 2 * third])
            else:
                half = raw.shape[0] // 2
                ok = torch.equal(got[:half], raw[half:]) and torch.equal(got[half:], raw[:half])
            assert ok, name
            print(f"HYBRID1140 spot check {name} <- {source[name]}: equal", flush=True)
    assert len(rec["adaln"]) == 51, len(rec["adaln"])
    for f in ("config.json", "diffusion_pytorch_model.safetensors.index.json"):
        data = open(os.path.join(base_t, f), "rb").read()
        open(os.path.join(tmp, "transformer", f), "wb").write(data)
    for part in PARTS:
        src = os.path.join(base_dir, part)
        if os.path.exists(src) and not os.path.lexists(os.path.join(tmp, part)):
            os.symlink(src, os.path.join(tmp, part))
    rec["adaln_worst_rel_err"] = max(r["rel_err"] for r in rec["adaln"])
    rec["adaln_worst_grid_point"] = max(r["rel_err_worst_grid_point"] for r in rec["adaln"])
    rec["total_bytes"] = sum(v["bytes"] for v in rec["shards"].values())
    rec["ended"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    rec["index_sha256"] = hashlib.sha256(open(os.path.join(tmp, "transformer", "diffusion_pytorch_model.safetensors.index.json"), "rb").read()).hexdigest()
    os.remove(tmp + "/progress.json")
    json.dump(rec, open(os.path.join(tmp, "SOURCE.json"), "w"), indent=1)
    os.rename(tmp, out_dir)
    print(f"HYBRID1140 ok {out_dir}: {rec['total_bytes'] / 1e9:.1f} GB, 51 AdaLN linears, worst relative error "
          f"{rec['adaln_worst_rel_err']:.2e} (worst grid point {rec['adaln_worst_grid_point']:.2e})", flush=True)


main()
