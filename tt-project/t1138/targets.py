"""t1138: do each adapter's targets exist, with the same shape, in a pruned-layout file's header?

Headers only. The file's names are mapped with the tree's own map_comfy_shapes (converter at the ltx-rt tip).
Usage: targets.py CONVERTER.py S3HDR_DIR OUT.json
"""
import importlib.util
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wcheck  # noqa: E402  (constants and the local header reader)


def group(target):
    if "time_embedder" in target:
        return "time embedders"
    if ".attn." in target:
        return "attention"
    if ".ff." in target:
        return "feed-forward"
    return "other"


def adapter_targets(name):
    path, prefix, sa, sb = wcheck.ADAPTERS[name]
    h, _meta, _off = wcheck.header(path)
    out = {}
    for key, e in h.items():
        if key.endswith(sa) and key.startswith(prefix):
            target = key[len(prefix): -len(sa)]
            b = h[prefix + target + sb]
            out[target] = [b["shape"][0], e["shape"][1]]
    return out


def main():
    spec = importlib.util.spec_from_file_location("conv", sys.argv[1])
    conv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conv)
    hdr_dir = sys.argv[2]
    models = {}
    for label, fname in (("sulphur3 s3", "s3.safetensors"), ("sulphur3 s3_raw", "s3_raw.safetensors"),
                         ("sulphur3 experimental/s3k8", "experimental__s3k8.safetensors")):
        h = json.load(open(os.path.join(hdr_dir, fname + ".header.json")))["header"]
        models[label] = {k: v["shape"] for k, v in h.items() if k != "__metadata__"}
    for label, path in (("erosmax non-low-step v1n", wcheck.V1N), ("erosmax low-step v1t", wcheck.V1T)):
        h, _meta, _off = wcheck.header(path)
        models[label] = {k: v["shape"] for k, v in h.items()}
    mapped = {label: conv.map_comfy_shapes(m) for label, m in models.items()}
    out = {"layout": {}, "adapters": {}}
    ref = mapped["erosmax non-low-step v1n"]
    for label, m in mapped.items():
        out["layout"][label] = {
            "tensors_in_file": len(models[label]), "mapped_names": len(m),
            "pruned_layout": conv.is_pruned_layout(models[label]), "comfy_layout": conv.is_comfy_layout(models[label]),
            "names_not_in_v1n": sorted(set(m) - set(ref))[:8], "v1n_names_missing": len(set(ref) - set(m)),
            "shape_differs_from_v1n": sorted(k for k in set(m) & set(ref) if m[k] != ref[k])[:8],
            "in_file_only_dropped_by_loader": sorted(k for k in models[label] if k in conv._DROPPED),
        }
    for name in wcheck.ADAPTERS:
        targets = adapter_targets(name)
        row = {"targets": len(targets), "by_group": dict(Counter(group(t) for t in targets))}
        for label, m in mapped.items():
            c = Counter()
            missing = []
            for t, shape in targets.items():
                have = m.get(t + ".weight")
                state = "same shape" if have == shape else ("other shape" if have is not None else "missing")
                c[f"{group(t)}: {state}"] += 1
                if state != "same shape":
                    missing.append(t)
            row[label] = {"counts": dict(c), "not_same_examples": missing[:6], "not_same": len(missing)}
        out["adapters"][name] = row
    json.dump(out, open(sys.argv[3], "w"), indent=1)
    for label, v in out["layout"].items():
        print(label, v)
    for name, row in out["adapters"].items():
        print(name, row["targets"], row["by_group"])
        for label in mapped:
            print("   ", label, row[label]["counts"], row[label]["not_same_examples"][:4])


if __name__ == "__main__":
    main()
