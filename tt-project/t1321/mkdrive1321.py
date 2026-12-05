"""mkdrive1321.py: writes drive_t1321.py beside it, task 1321's driver for the adapter v1.2 arm (label lxh12).
It is task 1205's drive_t1205.py with exact replacements (each must match once), so the request, the noise and the
kept files stay that driver's:
  1. the weights digest the load must report comes from T1205_DIGEST (v1.2: c3d4a2cf618e, the file's sha256; unset: v1.3's);
  2. the Sol preset the pipeline reports may be None (T1205_PRESET=none): the tree's LIGHTX2V_SOL_PRESETS names v1.3 only,
     and the arm runs with H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0, where the preset is not read;
  3. with T1205_CONVERT=1 a transformer leaf that is missing under TT_DIT_CACHE_DIR is converted and written there (our
     own folder; about 63 G), instead of the refusal. Without it nothing changes: a miss still raises.
  4. with T1321_MERGED=<folder> the transformer is converted from the state premerge1321.py merged on the CPU (base H3 +
     adapter, the tree's own reader) and no leaf is written: converting and writing the 63 G leaf does not fit one 600 s
     job (blx04 job 739). _merged_state() reads it; run1321.sh's T1205_COLLECT=2 runs that reader on the CPU.
Run: python3 -I -B mkdrive1321.py   (CPU only)"""
import pathlib

here = pathlib.Path(__file__).resolve().parent
text = (here.parent / "t1205" / "drive_t1205.py").read_text()
EDITS = [
    ('"lx": (6.0, 3.0, 4, "97b775707bb5")', '"lx": (6.0, 3.0, 4, os.environ.get("T1205_DIGEST", "97b775707bb5"))'),
    (
        'assert preset == {"hf": "hyperflow", "lx": "lightx2v"}[MODEL], preset',
        'assert preset == (None if os.environ.get("T1205_PRESET") == "none" else {"hf": "hyperflow", "lx": "lightx2v"}[MODEL]), preset',
    ),
    (
        '        entry = {"subfolder": sub, "cache": "read"}\n',
        '        entry = {"subfolder": sub, "cache": "read"}\n'
        '        merged = os.environ.get("T1321_MERGED")\n'
        "        if merged:  # task 1321: base + adapter merged on the CPU beforehand; converted from it, no leaf written\n"
        "            def get_merged():\n"
        "                state, meta = _merged_state(merged)\n"
        '                own = getattr(get0, "__self__", None)\n'
        "                if own is not None:\n"
        '                    own.merged_targets, own.merged_dense, own.merged_sets = meta["merged"], meta["dense"], meta["sets"]\n'
        "                return state\n"
        "\n"
        '            kw["get_torch_state_dict"], kw["create_cache"] = get_merged, False\n'
        "            t1 = time.time()\n"
        "            out = load0(tt_model, **kw)\n"
        '            entry.update(cache="converted from the CPU-merged state, no leaf written", load_s=round(time.time() - t1, 1))\n'
        "            cached.append(entry)\n"
        '            _append("setup.jsonl", {"kind": "transformer converted from merged state", **entry})\n'
        '            logger.info("T1205 transformer weights " + json.dumps(entry))\n'
        "            return out\n"
        '        if os.environ.get("T1205_CONVERT") == "1":  # task 1321: our own leaf, converted and written when it is missing\n'
        "            t1 = time.time()\n"
        "            out = load0(tt_model, **kw)\n"
        '            entry.update(cache="read or converted", load_s=round(time.time() - t1, 1))\n'
        "            cached.append(entry)\n"
        '            _append("setup.jsonl", {"kind": "transformer read or converted", **entry})\n'
        '            logger.info("T1205 transformer weights " + json.dumps(entry))\n'
        "            return out\n",
    ),
    (
        "def _term(signum, frame):\n",
        "def _merged_state(folder):\n"
        '    """Task 1321: the transformer state premerge1321.py merged on the CPU (base H3 + adapter), in the reader\'s key order."""\n'
        "    from safetensors.torch import load_file\n"
        "\n"
        '    meta = json.loads((Path(folder) / "merged.json").read_text())\n'
        '    assert meta["adapter_sha256"].startswith(os.environ["T1205_DIGEST"]) and meta["strength"] == 1.0, meta["adapter_sha256"]\n'
        "    t1, read = time.time(), {}\n"
        '    for name in sorted(f["name"] for f in meta["files"]):\n'
        "        read.update(load_file(str(Path(folder) / name)))\n"
        '    assert len(read) == meta["keys"] == len(meta["order"]), (len(read), meta["keys"])\n'
        '    state = {key: read[key] for key in meta["order"]}\n'
        "    dtypes = {}\n"
        "    for tensor in state.values():\n"
        "        dtypes[str(tensor.dtype)] = dtypes.get(str(tensor.dtype), 0) + 1\n"
        '    assert dtypes == meta["dtypes"], (dtypes, meta["dtypes"])\n'
        "    logger.info(\n"
        "        f\"T1321 merged state: {len(state)} tensors from {len(meta['files'])} files in {time.time() - t1:.1f} s, \"\n"
        "        f\"{meta['merged']} adapter targets, adapter {meta['adapter_sha256'][:12]}\"\n"
        "    )\n"
        "    return state, meta\n"
        "\n"
        "\n"
        "def _term(signum, frame):\n",
    ),
]
for old, new in EDITS:
    assert text.count(old) == 1, (text.count(old), old)
    text = text.replace(old, new)
out = here / "drive_t1321.py"
tmp = out.with_suffix(".py.tmp")
tmp.write_text("# made by mkdrive1321.py from t1205/drive_t1205.py: edit that script, not this file\n" + text)
tmp.replace(out)
print("wrote", out)
