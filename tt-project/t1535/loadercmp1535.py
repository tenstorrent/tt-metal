"""loadercmp1535.py: CPU-only loader compare for task 1535. No device, no ttnn import, no render.

Question: does the single-file route (H3_TRANSFORMER_FILE=v1n.safetensors) hand the TT model the same transformer
state dict as the H3-layout folder (MINIMAX_H3_MODEL_PATH=.../h3-layout/v1n) the FastH3 rows were measured on?

Both state dicts are taken BEFORE the adapter fold (MiniMaxH3TurboPipeline._read_transformer_state calls
super()._read_transformer_state() first and folds after, the same code for both routes).

Route A, single file (pipeline_minimax_h3.py:1482-1501, MiniMaxH3Pipeline._read_transformer_state):
    state = comfy_h3.convert_comfy_state_dict(load_file(file)); pop adaln_t_table;
    the 51 AdaLN weights -> pad_curve(float32) [out, 32]; the 51 AdaLN biases -> float32.
  Here: the tree's own converter module (pure torch, loaded by path, so the package __init__ and ttnn are never
  imported) is called one file key at a time (convert_comfy_state_dict treats every key on its own), and the six
  lines after it (pop / pad_curve / float) are reproduced. The method itself is not called: its module imports ttnn.
Route B, folder (pipeline_minimax_h3.py:1393-1411, _safetensors_files + _read_safetensors):
    load_file of every shard the index names, merged into one dict. Here: the same shards, one tensor at a time.

Every tensor is read through safetensors safe_open (mmap). The source handle is reopened every few GB and a folder
shard is opened per tensor, so mapped pages do not pile up in RSS.

The 102 AdaLN tensors have another form on each route by construction (8-wide on a curve table against 2688-wide
behind base H3's time embedder), so they are also compared by what they compute: the modulation each route's linear
gives at the served timesteps and at a spread of grid and off-grid timesteps (host float32; the device's bfloat16
cast of the folder route's activation is emulated in a second number).

Run (one process):
  fasth3-cpu python -I loadercmp1535.py > loadercmp1535.log 2>&1
"""
import __future__

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
import traceback

import torch
from safetensors import safe_open

P = "/home/smarton/fasth3/tt-metal/tt-project"
DEF_FILE = "/home/sulphur/models/v1/v1n.safetensors"
DEF_FOLDER = "/home/smarton/fasth3/data/t1442/h3-layout/v1n"
DEF_ADAPTER = "/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors"
DEF_TREE = P + "/worktrees/t1535"
DEF_OUT = P + "/t1535/loadercmp1535.json"
CONV_REL = "models/tt_dit/models/transformers/minimax_h3/convert_comfy_minimax_h3.py"
PIPE_REL = "models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py"
TURBO_REL = "models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_turbo.py"
LORA_REL = "models/tt_dit/experimental/lora/h3_adapter_loader.py"
REOPEN_BYTES = 4 << 30
INT_VIEW = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def rss_kb():
    out = {}
    for line in open("/proc/self/status"):
        name = line.split(":")[0]
        if name in ("VmRSS", "VmHWM", "RssAnon", "RssFile"):
            out[name] = int(line.split()[1])
    return out


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def header(path):
    """(tensors, metadata) of a safetensors file from its JSON header only."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        raw = json.loads(f.read(n))
    return {k: v for k, v in raw.items() if k != "__metadata__"}, raw.get("__metadata__") or {}


def load_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tree_names(path, names):
    """Top-level assignments and functions `names` of a tree file, executed on their own (no imports of the file)."""
    tree = ast.parse(open(path).read())
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            body.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets):
            body.append(node)
    got = {n.name if isinstance(n, ast.FunctionDef) else n.targets[0].id for n in body}
    assert got == set(names), (sorted(set(names) - got), path)
    code = compile(ast.Module(body=body, type_ignores=[]), path, "exec",
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    space = {"re": re, "torch": torch}
    exec(code, space)
    return space


class Source:
    """The single file through safe_open, reopened every REOPEN_BYTES so touched pages are unmapped."""

    def __init__(self, path):
        self.path, self.handle, self.done = path, None, 0

    def get(self, key):
        if self.handle is None or self.done > REOPEN_BYTES:
            self.close()
            self.handle = safe_open(self.path, framework="pt")
        tensor = self.handle.get_tensor(key)
        self.done += tensor.numel() * tensor.element_size()
        return tensor

    def close(self):
        if self.handle is not None:
            self.handle.__exit__(None, None, None)
        self.handle, self.done = None, 0


def folder_tensor(folder_t, shard, name):
    with safe_open(os.path.join(folder_t, shard), framework="pt") as h:
        return h.get_tensor(name)


def bits(t):
    t = t.contiguous()
    return t.view(INT_VIEW[t.element_size()])


def compare(a, b):
    row = {"shape_a": list(a.shape), "shape_b": list(b.shape), "dtype_a": str(a.dtype).replace("torch.", ""),
           "dtype_b": str(b.dtype).replace("torch.", "")}
    if a.shape != b.shape:
        row["class"] = "shape_differs"
        return row
    if a.dtype == b.dtype and torch.equal(bits(a), bits(b)):
        row.update({"class": "bit_identical", "values_equal": True, "max_abs_diff": 0.0})
        return row
    af, bf = a.float(), b.float()
    diff = (af - bf).abs()
    equal = bool(torch.equal(af, bf))
    row.update({"values_equal": equal, "max_abs_diff": float(diff.max()), "max_abs_a": float(af.abs().max()),
                "n_differ": int((af != bf).sum()), "n": af.numel(),
                "nonfinite_a": int((~torch.isfinite(af)).sum()), "nonfinite_b": int((~torch.isfinite(bf)).sum())})
    if equal:
        row["class"] = "value_identical_dtype_differs" if a.dtype != b.dtype else "value_identical_bits_differ"
    else:
        row["class"] = "value_differs"
    return row


def is_adaln_weight(name):  # pipeline_minimax_h3.py:1498
    return name.endswith("adaln_proj.linear.weight") or name == "norm_out.linear.weight"


def is_adaln_bias(name):  # pipeline_minimax_h3.py:1500
    return name.endswith("adaln_proj.linear.bias") or name == "norm_out.linear.bias"


def time_proj(t, dim):  # the tree's Timesteps(cos_first=True, max_period=10000, downscale_freq_shift=0, scale=1)
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def shift_sigmas(sigmas, shift):  # scheduler.py:27-34
    return shift * sigmas / (1 + (shift - 1) * sigmas)


def metrics(out, ref):
    d = out - ref
    return {"rel": float(d.norm() / ref.norm()), "rel_worst_point": float((d.norm(dim=1) / ref.norm(dim=1)).max()),
            "max_abs_diff": float(d.abs().max()), "max_abs_ref": float(ref.abs().max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=DEF_FILE)
    ap.add_argument("--folder", default=DEF_FOLDER)
    ap.add_argument("--adapter", default=DEF_ADAPTER)
    ap.add_argument("--tree", default=DEF_TREE)
    ap.add_argument("--out", default=DEF_OUT)
    ap.add_argument("--skip-tensors", action="store_true", help="only the cheap sections (header, adapter targets)")
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    assert os.path.realpath(args.out).startswith(os.path.realpath(P + "/t1535") + "/"), "writes only under t1535/"

    res = {"file": args.file, "file_bytes": os.path.getsize(args.file), "folder": args.folder, "adapter": args.adapter,
           "tree": args.tree, "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "errors": []}
    try:
        res["tree_head"] = subprocess.run(["git", "-C", args.tree, "rev-parse", "HEAD"], capture_output=True, text=True,
                                          timeout=30).stdout.strip()
    except Exception as e:  # noqa: BLE001
        res["tree_head"] = f"unknown ({e})"
    for rel in (CONV_REL, PIPE_REL, TURBO_REL, LORA_REL):
        res.setdefault("tree_sha256", {})[rel] = sha256_file(os.path.join(args.tree, rel))
    log(f"tree {args.tree} head {res['tree_head']}; torch {torch.__version__}, threads {torch.get_num_threads()}")

    conv = load_by_path("conv1535", os.path.join(args.tree, CONV_REL))
    folder_t = os.path.join(args.folder, "transformer")

    # ---- route A header: layout as _transformer_file_from_env reads it (pipeline_minimax_h3.py:896-903)
    src_hdr, src_meta = header(args.file)
    keys = set(src_hdr)
    layout = "comfy_pruned" if conv.is_pruned_layout(keys) else "comfy"
    assert conv.is_comfy_layout(keys), "not a ComfyUI-layout file"
    pdd = conv.pdd_contract(src_meta)
    res["single_file"] = {"layout": layout, "file_tensors": len(src_hdr), "pdd_contract": pdd is not None,
                          "file_dtypes": sorted({v["dtype"] for v in src_hdr.values()}),
                          "dropped_by_converter": sorted(k for k in src_hdr if k in conv._DROPPED),
                          "curve_table": src_hdr.get(conv.CURVE_TABLE_KEY)}
    log(f"route A: {args.file}: {len(src_hdr)} tensors, layout {layout}, pdd heads {pdd is not None}, "
        f"dtypes {res['single_file']['file_dtypes']}, dropped {res['single_file']['dropped_by_converter']}")
    assert layout == "comfy_pruned" and pdd is None, "this script covers the pruned, single-head file only"

    # ---- route B header: the shards _safetensors_files lists (pipeline_minimax_h3.py:1393-1402)
    index = json.load(open(os.path.join(folder_t, "diffusion_pytorch_model.safetensors.index.json")))
    shards = sorted(set(index["weight_map"].values()))
    b_where, b_hdr = {}, {}
    for shard in shards:
        hdr, _ = header(os.path.join(folder_t, shard))
        for k, v in hdr.items():
            assert k not in b_where, k
            b_where[k], b_hdr[k] = shard, v
    source_rec = json.load(open(os.path.join(args.folder, "SOURCE.json")))
    base_dir = source_rec["base"]
    base_t = os.path.join(base_dir, "transformer")
    res["folder_route"] = {"shards": len(shards), "tensors": len(b_where), "index_matches_shards": b_where == index["weight_map"],
                           "dtypes": {d: sum(1 for v in b_hdr.values() if v["dtype"] == d) for d in sorted({v["dtype"] for v in b_hdr.values()})},
                           "source_json": {k: source_rec.get(k) for k in ("file", "file_bytes", "base", "from_file", "unfolded_from_file",
                                                                             "from_base", "adaln_form", "adaln_worst_rel_err",
                                                                             "adaln_worst_grid_point", "index_sha256")},
                           "config_json_same_as_base": sha256_file(os.path.join(folder_t, "config.json")) == sha256_file(os.path.join(base_t, "config.json")),
                           "source_json_file_bytes_match": source_rec.get("file_bytes") == res["file_bytes"]}
    log(f"route B: {folder_t}: {len(shards)} shards, {len(b_where)} tensors, dtypes {res['folder_route']['dtypes']}, "
        f"index matches shards {res['folder_route']['index_matches_shards']}, config.json same as base "
        f"{res['folder_route']['config_json_same_as_base']}")

    # ---- adapter targets, by the tree's own key parsing (h3_adapter_loader.py iter_h3_host_deltas / iter_h3_dense_edits)
    targets, dense = [], []
    try:
        lora = tree_names(os.path.join(args.tree, LORA_REL),
                          ("_STRIP_PREFIXES", "_LOW_RANK_RE", "_SLOT_MAP", "_DENSE_SUFFIXES", "_dense_target", "_file_alpha",
                           "_collect_pairs", "_strip_prefixes", "_scale_of"))
        with safe_open(args.adapter, framework="pt", device="cpu") as h:
            meta = dict(h.metadata() or {})
            raw = {}
            for key in h.keys():
                stripped = lora["_strip_prefixes"](key)
                target = lora["_dense_target"](stripped)
                if target is None:
                    raw[key] = h.get_tensor(key)
                else:
                    dense.append({"key": target[0], "kind": target[1], "shape": list(h.get_slice(key).get_shape())})
            pairs, alphas = lora["_collect_pairs"](raw)
            file_alpha = lora["_file_alpha"](meta)
            for base, ab in sorted(pairs.items()):
                targets.append({"key": f"{base}.weight", "shape": [ab["B"].shape[0], ab["A"].shape[1]], "rank": ab["A"].shape[0],
                                "scale": lora["_scale_of"](base, ab, alphas, file_alpha)})
            del raw, pairs
        leafs = {}
        for t in targets:
            leaf = re.sub(r"^(transformer_blocks|token_refiner\.refiner_blocks)\.\d+\.", r"\1.N.", t["key"])
            leafs[leaf] = leafs.get(leaf, 0) + 1
        res["adapter_targets"] = {"low_rank": len(targets), "dense_edits": len(dense), "by_leaf": leafs,
                                  "scales": sorted({round(t["scale"], 6) for t in targets}),
                                  "dense_kinds": sorted({d["kind"] for d in dense})}
        log(f"adapter: {len(targets)} low-rank targets, {len(dense)} dense edits; by leaf {json.dumps(leafs)}; "
            f"alpha/rank {res['adapter_targets']['scales']}")
    except Exception:  # noqa: BLE001
        res["errors"].append("adapter: " + traceback.format_exc())
        log("adapter section FAILED\n" + traceback.format_exc())

    per, a_keys, adaln_rows = {}, set(), []
    if not args.skip_tensors:
        src = Source(args.file)
        # ---- what the two routes feed the AdaLN linears with
        table = src.get(conv.CURVE_TABLE_KEY).float().clone()  # pipeline_minimax_h3.py:1084-1085
        grid = table.shape[0]
        te = {k: folder_tensor(folder_t, b_where[k], k).clone() for k in sorted(b_where) if k.startswith("time_embedder.")}
        te_rows = {}
        base_index = json.load(open(os.path.join(base_t, "diffusion_pytorch_model.safetensors.index.json")))["weight_map"]
        for k, v in te.items():
            te_rows[k] = compare(v, folder_tensor(base_t, base_index[k], k))
        res["time_embedder_folder_vs_base"] = te_rows
        log("folder's time_embedder against base H3's: " + json.dumps({k: v["class"] for k, v in te_rows.items()}))
        served = {"video_shift6_4fwd": shift_sigmas(torch.linspace(1.0, 0.0, 5), 6.0)[:-1],
                  "audio_shift3_4fwd": shift_sigmas(torch.linspace(1.0, 0.0, 5), 3.0)[:-1]}
        t_served = torch.unique(torch.cat(list(served.values())))
        t_grid = torch.arange(0, grid, 64, dtype=torch.float32) / (grid - 1)
        t_mid = (torch.arange(0, grid - 1, 64, dtype=torch.float32) + 0.5) / (grid - 1)
        t_all = torch.cat([t_served, t_grid, t_mid])
        n_served = len(t_served)
        lin, silu = torch.nn.functional.linear, torch.nn.functional.silu
        tef = {k: v.float() for k, v in te.items()}
        temb = lin(silu(lin(time_proj(t_all, tef["time_embedder.linear_1.weight"].shape[1]), tef["time_embedder.linear_1.weight"],
                            tef["time_embedder.linear_1.bias"])), tef["time_embedder.linear_2.weight"], tef["time_embedder.linear_2.bias"])
        act = silu(temb)  # folder route: transformer_minimax_h3.py:194
        act16 = act.to(torch.bfloat16).float()  # ... :195-196, the device's cast before its bfloat16 linear
        curve = conv.pad_curve(conv.adaln_curve_embedding(table, t_all))  # single-file route: pipeline_minimax_h3.py:3988-3989
        res["adaln_timesteps"] = {"served": {k: [round(float(x), 6) for x in v] for k, v in served.items()},
                                  "grid_points": len(t_grid), "off_grid_midpoints": len(t_mid), "table_shape": list(table.shape)}
        log(f"AdaLN timesteps: served {res['adaln_timesteps']['served']}, {len(t_grid)} grid points, {len(t_mid)} midpoints; "
            f"table {list(table.shape)}")

        # ---- every tensor of route A against route B's
        order = sorted(src_hdr, key=lambda k: src_hdr[k]["data_offsets"][0])
        done_bytes, last_log = 0, time.time()
        for n, key in enumerate(order):
            raw = src.get(key)
            done_bytes += raw.numel() * raw.element_size()
            out = conv.convert_comfy_state_dict({key: raw})  # the tree's converter, this key alone
            del raw
            for name, a in out.items():
                if name == conv.CURVE_TABLE_KEY:  # popped: pipeline_minimax_h3.py:1496
                    continue
                if is_adaln_weight(name):
                    a = conv.pad_curve(a.float())  # pipeline_minimax_h3.py:1499
                elif is_adaln_bias(name):
                    a = a.float()  # pipeline_minimax_h3.py:1501
                assert name not in a_keys, name
                a_keys.add(name)
                if name not in b_where:
                    continue
                b = folder_tensor(folder_t, b_where[name], name)
                row = compare(a, b)
                row["file_key"] = key
                per[name] = row
                if row["class"] != "bit_identical":
                    log(f"  {name} <- {key}: {row['class']} A {row['shape_a']} {row['dtype_a']} B {row['shape_b']} {row['dtype_b']}"
                        + (f" max_abs_diff {row['max_abs_diff']:.3e}" if "max_abs_diff" in row else ""))
                if is_adaln_weight(name):
                    stem, file_stem = name.rpartition(".")[0], key.rpartition(".")[0]
                    wa, wb = a, b
                    ba = conv.convert_comfy_state_dict({file_stem + ".bias": src.get(file_stem + ".bias")})[stem + ".bias"].float()
                    bb = folder_tensor(folder_t, b_where[stem + ".bias"], stem + ".bias")
                    out_a = curve @ wa.T + ba  # float32 linear on the padded curve (adaln_curve)
                    wbf, bbf = wb.float(), bb.float()
                    out_b, out_b16 = act @ wbf.T + bbf, act16 @ wbf.T + bbf
                    sl = slice(0, n_served)
                    arow = {"stem": stem, "file_key": file_stem, "pad_columns_zero": bool((wa[:, 8:] == 0).all()),
                            "all_f32": metrics(out_b, out_a), "all_act_bf16": metrics(out_b16, out_a),
                            "served_f32": metrics(out_b[sl], out_a[sl]), "served_act_bf16": metrics(out_b16[sl], out_a[sl]),
                            "served_same_bf16_value_frac": float((out_a[sl].to(torch.bfloat16) == out_b16[sl].to(torch.bfloat16)).float().mean())}
                    adaln_rows.append(arow)
                    log(f"  AdaLN {stem}: modulation B against A, all rel {arow['all_f32']['rel']:.2e} (bf16 act "
                        f"{arow['all_act_bf16']['rel']:.2e}), served rel {arow['served_act_bf16']['rel']:.2e} "
                        f"max_abs {arow['served_act_bf16']['max_abs_diff']:.2e} of {arow['served_act_bf16']['max_abs_ref']:.2f}")
                    del wa, wb, ba, bb, wbf, bbf, out_a, out_b, out_b16
                del a, b
            del out
            if time.time() - last_log > 30 or n == len(order) - 1:
                last_log = time.time()
                log(f"{n + 1}/{len(order)} file keys, {done_bytes / 1e9:.1f} GB, {len(per)} compared, rss {json.dumps(rss_kb())}")
        src.close()

    # ---- summary
    try:
        only_a, only_b = sorted(a_keys - set(b_where)), sorted(set(b_where) - a_keys)
        classes = {}
        for name, row in per.items():
            classes.setdefault(row["class"], []).append(name)
        res["keys"] = {"single_file": len(a_keys), "folder": len(b_where), "shared": len(per), "only_single_file": only_a,
                       "only_folder": only_b}
        res["classes"] = {k: len(v) for k, v in sorted(classes.items())}
        res["not_bit_identical"] = {k: sorted(v) for k, v in sorted(classes.items()) if k != "bit_identical"}
        differs = [per[n]["max_abs_diff"] for n in classes.get("value_differs", [])]
        res["value_differs_max_abs_diff"] = max(differs) if differs else 0.0
        if adaln_rows:
            res["adaln_functional"] = {
                "linears": len(adaln_rows),
                "worst_rel_all_f32": max(r["all_f32"]["rel"] for r in adaln_rows),
                "worst_rel_all_act_bf16": max(r["all_act_bf16"]["rel"] for r in adaln_rows),
                "worst_point_rel_all_act_bf16": max(r["all_act_bf16"]["rel_worst_point"] for r in adaln_rows),
                "worst_rel_served_f32": max(r["served_f32"]["rel"] for r in adaln_rows),
                "worst_rel_served_act_bf16": max(r["served_act_bf16"]["rel"] for r in adaln_rows),
                "worst_point_rel_served_act_bf16": max(r["served_act_bf16"]["rel_worst_point"] for r in adaln_rows),
                "worst_max_abs_diff_served_act_bf16": max(r["served_act_bf16"]["max_abs_diff"] for r in adaln_rows),
                "mean_served_same_bf16_value_frac": sum(r["served_same_bf16_value_frac"] for r in adaln_rows) / len(adaln_rows),
                "rows": adaln_rows}
        if per and "adapter_targets" in res:
            # the fold is one function for both routes (pipeline_minimax_h3_turbo.py:196-242): the same deltas in the
            # same order, and a seeded generator that a bfloat16 target draws from. Its results are the same on both
            # routes when every target is bit identical with the same dtype on both.
            every = [t["key"] for t in targets] + [d["key"] for d in dense if d["kind"] == "add"]
            bad = sorted({k for k in every if per.get(k, {}).get("class") != "bit_identical"})
            shape_bad = sorted(t["key"] for t in targets if t["key"] in per and per[t["key"]]["shape_a"] != t["shape"])
            res["adapter_targets"].update({"targets_not_bit_identical_pre_fold": bad, "targets_shape_mismatch": shape_bad,
                                           "target_dtypes": sorted({per[k]["dtype_a"] for k in every if k in per}),
                                           "fold_same_on_both_routes": not bad and not shape_bad})
            log(f"adapter fold: {len(every)} targets, not bit identical before the fold on both routes: {len(bad)} {bad[:5]}; "
                f"target dtypes {res['adapter_targets']['target_dtypes']}")
        res["per_tensor"] = per
    except Exception:  # noqa: BLE001
        res["errors"].append("summary: " + traceback.format_exc())
        log("summary FAILED\n" + traceback.format_exc())
    res["rss_kb_end"] = rss_kb()
    res["wall_s"] = round(time.time() - T0, 1)
    res["ended"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    with open(args.out + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(args.out + ".tmp", args.out)
    short = {k: res.get(k) for k in ("keys", "classes", "value_differs_max_abs_diff", "rss_kb_end", "wall_s")}
    short["not_bit_identical"] = {k: (v if len(v) <= 8 else v[:4] + [f"... {len(v)} in all"]) for k, v in res.get("not_bit_identical", {}).items()}
    if "adaln_functional" in res:
        short["adaln_functional"] = {k: v for k, v in res["adaln_functional"].items() if k != "rows"}
    short["adapter_targets"] = res.get("adapter_targets")
    log("LOADERCMP1535 " + json.dumps(short, indent=1))
    log(f"LOADERCMP1535 done: {args.out}, errors {len(res['errors'])}")
    sys.exit(1 if res["errors"] else 0)


main()
