"""hybrid1123.py FILE.safetensors BASE_MODEL_DIR OUT_DIR CONVERTER.py: an ErosMax pruned file as a regular H3 folder.

Task #1140's hybrid1140.py (the Sulphur 3 builder; this is a copy of it with one change) takes the time embedder and
the 51 AdaLN linears from base H3 and stops when base H3's linears do not give what the file's 8-wide ones give. On
ErosMax they do not: adaln1123.py read 3 to 5 % on all 51 (v1n: worst 4.78e-02; the builder's limit is 2e-3), because
ErosMax's training moved them. So here the 51 AdaLN linears are built from the file's own 8-wide ones and the two
tensors ErosMax files carry beside the curve table (adaln_basis B [8, 2688], adaln_mean [2688]). With
a = silu(time_embedder(t)) from base H3's time embedder and z = (a - mean) @ B.T, the folder's linear gives
    out(a) = W8 @ (z @ Q + c) + b8  +  W_base @ rest(a - mean)
  first term   the file's own linear on its 8 table directions. FIT "basis": Q = identity, c = 0 (the file's factors as
               they are). FIT "refit": Q (8x8) and c (8) are the least-squares fit of the file's table from base H3's
               curve, table ~ z @ Q + c, which takes up what the file's table differs by inside those 8 directions
               (v1n: table against z 2.0e-02, against the fit 1.6e-03).
  second term  REST "base": rest(x) is the part of x outside the 8 directions, x - x @ B.T @ inv(B @ B.T) @ B, and
               W_base is base H3's linear. The file says nothing there (pruning dropped it); base H3's linear is what
               Sulphur 3 keeps there (hybrid1140.py: 2e-4) and what the step adapters were trained against, so a
               change of the time embedder (HyperFlow's time-embedder targets) reaches the AdaLN at full width.
               REST "none": nothing, the AdaLN follows such a change only along the 8 directions.
As one linear:  W = W8 @ Q.T @ B + W_base - W_base @ B.T @ inv(B @ B.T) @ B,  b = b8 + W8 @ c - W @ mean  (cast to
base H3's dtype). The time embedder (4 tensors) stays base H3's: the file has none.
A tensor taken from the file as it is and stored in another dtype than base H3's (base H3 keeps proj_in/out and
audio_proj_in/out in F32, the ErosMax files are all BF16) is cast to base H3's dtype; a cast that changes a value stops
the build (the first builds of v1n and v1nm025 stopped on the folder's dtype check instead, 15:26 PST 12-02).
For each linear the script checks on all 1025 grid points that  W @ silu(time_embedder(t)) + b  (the tensors as
written) gives what the file's  W8 @ table[t] + b8  gives; a linear over LIMIT stops the build.
HYBRID1123_DRY=N: the plan, the curve residuals and the check on N of the 51 linears; nothing is written.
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

FIT = "refit"  # the 8 table directions: "basis" or "refit" (see above)
REST = "base"  # outside them: "base" or "none"
FORM = FIT + "+" + REST
LIMIT = 2e-3  # the stock builder's. All 51 on v1n, refit+base: worst 8.01e-04, worst grid point 1.03e-03 (basis+none: 2.82e-03; Sulphur 3 through base H3's: 2.14e-04)
MEM_FLOOR_KB = 120 * 1024 * 1024  # host rule of 03:05 PST 12-02: no CPU merge starts under 120 GB available
PARTS = ("audio_scheduler", "audio_vae", "processor", "scheduler", "text_encoder", "tokenizer", "vae", "transformer_ref",
         "model_index.json", "modular_model_index.json", "LICENSE")
DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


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


def rel(a, b):
    return float((a - b).norm() / b.norm())


def main():
    src_path, base_dir, out_dir, conv_path = sys.argv[1:5]
    dry = int(os.environ.get("HYBRID1123_DRY", "0"))
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    n = 0
    while mem_available_kb() < MEM_FLOOR_KB:
        n += 1
        if n > 240:
            print("HYBRID1123 stopped: under 120 GB available for 4 h", flush=True)
            sys.exit(75)
        print(f"HYBRID1123 waits: MemAvailable {mem_available_kb() / 1048576:.0f} GB under 120 GB", flush=True)
        time.sleep(60)
    spec = importlib.util.spec_from_file_location("conv1123", conv_path)
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)

    base_t = os.path.join(base_dir, "transformer")
    index = json.load(open(os.path.join(base_t, "diffusion_pytorch_model.safetensors.index.json")))
    shards = sorted(set(index["weight_map"].values()))
    src_hdr = header(src_path)
    assert "adaln_basis" in src_hdr and "adaln_mean" in src_hdr, "the file carries no adaln_basis / adaln_mean: use hybrid1140.py"
    source = {}  # diffusers name -> the file's key
    for key in src_hdr:
        if key in conv._DROPPED or key == conv.CURVE_TABLE_KEY:
            continue
        new = conv.comfy_key_to_diffusers(key)
        for name in conv._qkv_names(new) if new.endswith("qkv_proj.weight") else [new]:
            assert name not in source, name
            source[name] = key
    names = set(index["weight_map"])
    own = sorted(k for k in names if base_own(k))
    kept = sorted(k for k in own if k.startswith("time_embedder."))
    missing = sorted(k for k in names if not k.startswith("time_embedder.") and k not in source)
    extra = sorted(k for k in source if k not in names)
    assert not missing and not extra, (missing[:5], extra[:5])
    assert len(own) == 106 and len(names) == 638 and len(kept) == 4, (len(own), len(names), len(kept))
    print(f"HYBRID1123 plan: {len(names) - len(own)} tensors from the file as they are, {len(own) - len(kept)} AdaLN tensors "
          f"built from the file ({FORM}), {len(kept)} from base H3 (the time embedder)", flush=True)

    tmp = out_dir + ".building"
    rec = {"file": src_path, "file_bytes": os.path.getsize(src_path), "base": base_dir, "from_file": len(names) - len(own),
           "unfolded_from_file": len(own) - len(kept), "from_base": kept, "adaln_form": FORM, "limit": LIMIT, "adaln": [], "shards": {},
           "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    with safe_open(src_path, "pt") as src:
        table = src.get_tensor(conv.CURVE_TABLE_KEY).float()
        basis, mean = src.get_tensor("adaln_basis").float(), src.get_tensor("adaln_mean").float()
        assert basis.shape[0] == table.shape[1] and mean.shape[0] == basis.shape[1], (basis.shape, mean.shape, table.shape)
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
        # the file's curve table against base H3's curve on the file's basis, as it is and after the 8x8 fit
        proj = (act - mean) @ basis.T
        fit = torch.linalg.lstsq(torch.cat([proj, torch.ones(len(proj), 1)], dim=1).double(), table.double()).solution.float()
        fit_q, fit_c = fit[:-1], fit[-1]
        eye = torch.eye(basis.shape[0])
        rec["curve"] = {"table_from_basis": rel(proj, table), "table_from_refit": rel(proj @ fit_q + fit_c, table),
                        "act_from_table": rel(mean + table @ basis, act), "refit_q_minus_identity": rel(fit_q, eye),
                        "refit_q_cond": float(torch.linalg.cond(fit_q.double())), "refit_c_over_table_rms": float(fit_c.norm() / table.norm() * len(table) ** 0.5),
                        "basis_rows_orthonormal": rel(basis @ basis.T, eye), "table_dtype": src_hdr[conv.CURVE_TABLE_KEY]["dtype"],
                        "refit_q": [[round(float(v), 4) for v in row] for row in fit_q], "refit_c": [round(float(v), 5) for v in fit_c],
                        "curve_col_rms": [round(float(v), 5) for v in proj.pow(2).mean(0).sqrt()],
                        "table_col_rms": [round(float(v), 5) for v in table.pow(2).mean(0).sqrt()]}
        print("HYBRID1123 curve", json.dumps(rec["curve"]), flush=True)
        assert FIT in ("basis", "refit") and REST in ("base", "none"), FORM
        q, c = (fit_q, fit_c) if FIT == "refit" else (eye, torch.zeros(basis.shape[0]))
        coords = proj @ q + c  # the file's table as this build gets it from base H3's curve
        gram_inv = torch.linalg.inv((basis @ basis.T).double()).float()
        held = [None, None]

        def unfold(stem):  # the folder's linear: (W, b, W8, b8, key), float32
            if held[0] != stem:
                key = source[stem + ".weight"][: -len(".weight")]
                w8, b8 = src.get_tensor(key + ".weight").float(), src.get_tensor(key + ".bias").float()
                wf = (w8 @ q.T) @ basis
                if REST == "base":
                    with safe_open(os.path.join(base_t, index["weight_map"][stem + ".weight"]), "pt") as h:
                        wb = h.get_tensor(stem + ".weight").float()
                    wf += wb - ((wb @ basis.T) @ gram_inv) @ basis
                    del wb
                held[:] = stem, (wf, b8 + w8 @ c - wf @ mean, w8, b8, key)
            return held[1]

        def check(stem, dtype):  # the tensors as they are written (cast to the base's dtype) against the file's table form
            wf, bf, w8, b8, key = unfold(stem)
            full, small = act @ wf.to(dtype).float().T + bf.to(dtype).float(), table @ w8.T + b8
            per = (full - small).norm(dim=1) / small.norm(dim=1)
            row = {"base": stem, "file": key, "rel_err": rel(full, small), "rel_err_worst_grid_point": float(per.max()),
                   "max_abs_diff": float((full - small).abs().max()), "max_abs": float(small.abs().max()),
                   "table_dirs_basis": rel(proj @ w8.T + b8, small), "table_dirs_fit": rel(coords @ w8.T + b8, small)}
            print("HYBRID1123 adaln", json.dumps(row), flush=True)
            assert row["rel_err"] < LIMIT, row
            return row

        if dry:
            stems = sorted(k[: -len(".weight")] for k in own if k.endswith(".weight") and not k.startswith("time_embedder."))
            base_hdr = {}
            for shard in shards:
                base_hdr.update(header(os.path.join(base_t, shard)))
            rows = []
            for stem in stems[:: max(1, len(stems) // dry)][:dry]:
                wf, bf = unfold(stem)[:2]
                for leaf, tensor in ((".weight", wf), (".bias", bf)):
                    assert list(tensor.shape) == base_hdr[stem + leaf]["shape"], (stem + leaf, tensor.shape, base_hdr[stem + leaf])
                rows.append(check(stem, DTYPES[base_hdr[stem + ".weight"]["dtype"]]))
            print(f"HYBRID1123 dry ok ({FORM}): {len(rows)} of {len(stems)} linears, worst relative error "
                  f"{max(r['rel_err'] for r in rows):.2e}, base dtype {base_hdr[stems[0] + '.weight']['dtype']}; nothing written", flush=True)
            return

        os.makedirs(os.path.join(tmp, "transformer"), exist_ok=True)
        last = (None, None)
        for shard in shards:
            dst = os.path.join(tmp, "transformer", shard)
            if os.path.exists(dst) and os.path.exists(tmp + "/progress.json") and shard in json.load(open(tmp + "/progress.json")):
                rec["shards"][shard] = json.load(open(tmp + "/progress.json"))[shard]
                rec["adaln"] += rec["shards"][shard].pop("adaln_rows", [])
                print(f"HYBRID1123 {shard}: kept from an earlier run", flush=True)
                continue
            out, rows, recast = {}, [], []
            with safe_open(os.path.join(base_t, shard), "pt") as h:
                for name in h.keys():
                    base = h.get_slice(name)
                    if name.startswith("time_embedder."):
                        out[name] = h.get_tensor(name)
                        continue
                    if base_own(name):
                        stem, _, leaf = name.rpartition(".")
                        dtype = DTYPES[base.get_dtype()]
                        tensor = unfold(stem)[0 if leaf == "weight" else 1].to(dtype)
                        assert leaf in ("weight", "bias") and list(tensor.shape) == list(base.get_shape()), (name, tensor.shape, base.get_shape())
                        out[name] = tensor.contiguous()
                        if leaf == "weight":
                            rows.append(check(stem, dtype))
                        continue
                    key = source[name]
                    if last[0] != key:
                        last = (key, conv.convert_comfy_state_dict({key: src.get_tensor(key)}))
                    tensor = last[1][name]
                    assert list(tensor.shape) == list(base.get_shape()), (name, tensor.shape, base.get_shape())
                    dtype = DTYPES[base.get_dtype()]
                    if tensor.dtype != dtype:  # base H3 keeps 8 of these in F32 (proj_in/out, audio_proj_in/out); the ErosMax files are all BF16
                        cast = tensor.to(dtype)
                        assert torch.equal(cast.to(tensor.dtype), tensor), (name, str(tensor.dtype), str(dtype), "the cast to base H3's dtype changes values")
                        recast.append(name)
                        tensor = cast
                    out[name] = tensor.contiguous()
            held[:] = None, None
            dtypes = sorted({str(v.dtype) for v in out.values()})
            save_file(out, dst + ".tmp", metadata={"format": "pt"})
            os.replace(dst + ".tmp", dst)
            got, want = header(dst), header(os.path.join(base_t, shard))
            assert set(got) == set(want), shard
            bad = [k for k in want if got[k]["shape"] != want[k]["shape"] or got[k]["dtype"] != want[k]["dtype"]]
            assert not bad, (shard, bad[:5], got[bad[0]], want[bad[0]])
            rec["shards"][shard] = {"tensors": len(out), "bytes": os.path.getsize(dst), "dtypes": dtypes, "recast_to_base_dtype": recast}
            if recast:
                print(f"HYBRID1123 {shard}: {len(recast)} of the file's tensors cast to base H3's dtype, values unchanged: {recast}", flush=True)
            rec["adaln"] += rows
            prog = json.load(open(tmp + "/progress.json")) if os.path.exists(tmp + "/progress.json") else {}
            prog[shard] = dict(rec["shards"][shard], adaln_rows=rows)
            json.dump(prog, open(tmp + "/progress.json.tmp", "w"))
            os.replace(tmp + "/progress.json.tmp", tmp + "/progress.json")
            print(f"HYBRID1123 {shard}: {len(out)} tensors, {os.path.getsize(dst) / 1e9:.2f} GB, {dtypes}, "
                  f"MemAvailable {mem_available_kb() / 1048576:.0f} GB", flush=True)
            del out
        # spot check against the raw file: one q/k/v split and one fc1 swap, read back from the written shards
        for name in ("transformer_blocks.17.attn.to_k.weight", "transformer_blocks.31.ff.net.0.proj.weight"):
            raw = src.get_tensor(source[name])
            with safe_open(os.path.join(tmp, "transformer", index["weight_map"][name]), "pt") as h:
                got = h.get_tensor(name)
            if name.endswith("to_k.weight"):
                third = raw.shape[0] // 3
                ok = torch.equal(got, raw[third : 2 * third])
            else:
                half = raw.shape[0] // 2
                ok = torch.equal(got[:half], raw[half:]) and torch.equal(got[half:], raw[:half])
            assert ok, name
            print(f"HYBRID1123 spot check {name} <- {source[name]}: equal", flush=True)
    assert len(rec["adaln"]) == 51, len(rec["adaln"])
    for f in ("config.json", "diffusion_pytorch_model.safetensors.index.json"):
        data = open(os.path.join(base_t, f), "rb").read()
        open(os.path.join(tmp, "transformer", f), "wb").write(data)
    for part in PARTS:
        part_src = os.path.join(base_dir, part)
        if os.path.exists(part_src) and not os.path.lexists(os.path.join(tmp, part)):
            os.symlink(part_src, os.path.join(tmp, part))
    rec["adaln_worst_rel_err"] = max(r["rel_err"] for r in rec["adaln"])
    rec["adaln_worst_grid_point"] = max(r["rel_err_worst_grid_point"] for r in rec["adaln"])
    rec["total_bytes"] = sum(v["bytes"] for v in rec["shards"].values())
    rec["ended"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    rec["index_sha256"] = hashlib.sha256(open(os.path.join(tmp, "transformer", "diffusion_pytorch_model.safetensors.index.json"), "rb").read()).hexdigest()
    os.remove(tmp + "/progress.json")
    json.dump(rec, open(os.path.join(tmp, "SOURCE.json"), "w"), indent=1)
    os.rename(tmp, out_dir)
    print(f"HYBRID1123 ok {out_dir}: {rec['total_bytes'] / 1e9:.1f} GB, 51 AdaLN linears built from the file ({FORM}), worst relative "
          f"error {rec['adaln_worst_rel_err']:.2e} (worst grid point {rec['adaln_worst_grid_point']:.2e})", flush=True)


main()
