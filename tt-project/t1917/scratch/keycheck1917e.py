# keycheck1917e.py (task 1917 row R5): names and shapes only, no tensor is read.
# A ComfyUI "comfy_pruned" file's header keys go through the rename rules of the tree's converter
# (convert_comfy_minimax_h3.py at commit c1386094baad: _PREFIX_RENAMES, _RENAMES, _DROPPED, the qkv split; copied
# here by hand because that module imports torch) and are compared with the header keys of the authors' Diffusers
# shards (minimax-h3/transformer). Run: tt-project/harness/bin/fasth3-cpu python3 -I <this file>
import json
import struct

SHARDS = ["/home/smarton/models/minimax-h3/transformer/diffusion_pytorch_model-%05d-of-00014.safetensors" % n
          for n in range(1, 15)]
COMFY = ["/home/sulphur/models/v1/v1t.safetensors",                      # the file R5 runs (on this host, readable)
         "/home/sulphur/models/v1/staging-m025/v1tm025.safetensors",     # two more of the same family, for comparison
         "/home/sulphur/models/v1/v1n.safetensors"]

PREFIX_RENAMES = (("blocks.", "transformer_blocks."),)
RENAMES = (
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
DROPPED = ("rope.inv_freq", "adaln_basis", "adaln_mean")
TABLE = "adaln_t_table"


def header(path):
    with open(path, "rb") as fh:
        (size,) = struct.unpack("<Q", fh.read(8))
        if size > 100 * 2 ** 20:
            raise SystemExit(f"{path}: header of {size} bytes: not a safetensors file")
        return json.loads(fh.read(size)), 8 + size


def rename(key):
    for old, new in PREFIX_RENAMES:
        if key.startswith(old):
            key = new + key[len(old):]
    for old, new in RENAMES:
        key = key.replace(old, new)
    return key


def is_adaln(name):
    return name.endswith("adaln_proj.linear.weight") or name == "norm_out.linear.weight"


diffusers, ddtypes = {}, {}
for path in SHARDS:
    head, _ = header(path)
    for key, row in head.items():
        if key != "__metadata__":
            diffusers[key] = row["shape"]
            ddtypes[row["dtype"]] = ddtypes.get(row["dtype"], 0) + 1
print(f"diffusers shards: {len(diffusers)} tensors, dtypes {ddtypes}")
print("  not in the authors' file:", [k for k in ("rope.inv_freq",) if k not in diffusers])

for path in COMFY:
    try:
        head, offset = header(path)
    except FileNotFoundError:
        print(f"\n{path}: not on this host")
        continue
    meta = head.pop("__metadata__", None) or {}
    dtypes, end = {}, 0
    for key, row in head.items():
        dtypes[row["dtype"]] = dtypes.get(row["dtype"], 0) + 1
        end = max(end, row["data_offsets"][1])
    print(f"\n{path}: {len(head)} tensors, {offset + end} bytes by its header, dtypes {dtypes}")
    print("  metadata:", {k: (v if len(str(v)) <= 60 else str(v)[:60] + "...") for k, v in meta.items()})
    print("  table:", head.get(TABLE, {}).get("shape"), head.get(TABLE, {}).get("dtype"),
          "| dropped keys present:", {k: head[k]["shape"] for k in DROPPED if k in head})
    by_dtype = {}
    mapped = {}
    for key, row in head.items():
        if key in DROPPED or key == TABLE:
            continue
        new = rename(key)
        by_dtype.setdefault(row["dtype"], set()).add(new.split(".")[0] if not new.startswith("transformer_blocks.")
                                                     else "transformer_blocks.N." + ".".join(new.split(".")[2:]))
        if new.endswith("qkv_proj.weight"):
            stem = new[: -len("qkv_proj.weight")]
            for p in "qkv":
                mapped[f"{stem}to_{p}.weight"] = [row["shape"][0] // 3, *row["shape"][1:]]
        else:
            mapped[new] = row["shape"]
    unexpected = sorted(set(mapped) - set(diffusers))
    missing = sorted(set(diffusers) - set(mapped))
    matched = sorted(set(mapped) & set(diffusers))
    adaln = [k for k in matched if is_adaln(k)]
    widths = sorted({(mapped[k][1], diffusers[k][1]) for k in adaln})
    bad = []
    for k in matched:
        a, b = mapped[k], diffusers[k]
        if a == b or (is_adaln(k) and a[0] == b[0] and len(a) == len(b) == 2):
            continue
        bad.append((k, a, b))
    print(f"  after the rename: {len(mapped)} names; matched {len(matched)}, unexpected {len(unexpected)}, "
          f"missing {len(missing)}")
    print("  unexpected:", unexpected[:12])
    print("  missing:", missing[:12])
    print(f"  AdaLN linears: {len(adaln)}, (file, authors') input widths {widths}")
    print(f"  shape mismatches other than the AdaLN input width: {len(bad)}", bad[:8])
    for dtype, names in sorted(by_dtype.items()):
        print(f"  stored {dtype}: {sorted(names)}")
