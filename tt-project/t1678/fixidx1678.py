# task 1678: rebuild ref/idx-*.npy from meta.json's row ranges. ref1678.py saved them (line 567), then its own
# clean-up of a fresh launch unlinked them with the other outputs (lines 592-593), so forward 1 ended whole (50
# blocks, VCHECK pcc 1, maxabs 0) but with "files absent". The ranges were checked contiguous and rising when written.
import json, sys, numpy as np, pathlib
ref = pathlib.Path(sys.argv[1]); meta = json.loads((ref / "meta.json").read_text())
rows = meta["rows"]
assert all(isinstance(rows[k], list) and len(rows[k]) == 2 for k in ("text", "pictures", "video", "audio")), rows
idx = {"text": np.arange(*rows["text"]), "audio": np.arange(*rows["audio"]),
       "video": np.concatenate([np.arange(*rows["pictures"]), np.arange(*rows["video"])])}
assert len(idx["video"]) == meta["x_shape"][1] and len(idx["audio"]) == meta["xa_shape"][1], (meta["x_shape"], meta["xa_shape"])
assert len(idx["text"]) + len(idx["video"]) + len(idx["audio"]) == meta["logical_n"], meta["logical_n"]
assert meta.get("absent") == ["idx-text", "idx-video", "idx-audio"], meta.get("absent")
assert meta["vcheck"]["pcc"] > 0.999999 and meta["vcheck"]["maxabs"] == 0, meta["vcheck"]
for k, v in idx.items():
    np.save(ref / f"idx-{k}.npy", v.astype(np.int64), allow_pickle=False)
    meta["files"][f"idx-{k}"] = [len(v)]
meta.update(absent=[], done=True, idx_rebuilt="idx-*.npy rebuilt from meta.json's row ranges by fixidx1678.py: "
            "ref1678.py unlinked its own copies (lines 567, 592-593); forward 1 itself ended whole (50 blocks, VCHECK)")
tmp = ref / ".meta.tmp"; tmp.write_text(json.dumps(meta, indent=1)); tmp.replace(ref / "meta.json")
print("FIXIDX ok", {k: [int(v[0]), int(v[-1]), len(v)] for k, v in idx.items()}, "vcheck", meta["vcheck"], "bcheck", meta["bcheck"])
