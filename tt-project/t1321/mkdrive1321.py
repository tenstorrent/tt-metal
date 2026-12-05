"""mkdrive1321.py: writes drive_t1321.py beside it, task 1321's driver for the adapter v1.2 arm (labels lxhv12c, lxhv12).
It is task 1205's drive_t1205.py with three exact replacements (each must match once), so the request, the noise and the
kept files stay that driver's:
  1. the weights digest the load must report comes from T1205_DIGEST (v1.2: c3d4a2cf618e, the file's sha256; unset: v1.3's);
  2. the Sol preset the pipeline reports may be None (T1205_PRESET=none): the tree's LIGHTX2V_SOL_PRESETS names v1.3 only,
     and the arm runs with H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0, where the preset is not read;
  3. with T1205_CONVERT=1 a transformer leaf that is missing under TT_DIT_CACHE_DIR is converted and written there (our
     own folder; about 63 G), instead of the refusal. Without it nothing changes: a miss still raises.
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
        '        if os.environ.get("T1205_CONVERT") == "1":  # task 1321: our own leaf, converted and written when it is missing\n'
        "            t1 = time.time()\n"
        "            out = load0(tt_model, **kw)\n"
        '            entry.update(cache="read or converted", load_s=round(time.time() - t1, 1))\n'
        "            cached.append(entry)\n"
        '            _append("setup.jsonl", {"kind": "transformer read or converted", **entry})\n'
        '            logger.info("T1205 transformer weights " + json.dumps(entry))\n'
        "            return out\n",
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
