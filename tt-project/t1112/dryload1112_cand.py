#!/usr/bin/env python3
"""dryload1112_cand.py DRIVER TREE TTNN TOOLS KEYSET.json OUT.json: the candidate driver's whole pick path on the host CPU.

Imports drive_t1112_cand.py as the device job does (same tree copy and build; no device is opened) and calls its
_load_picked on the Turbo file: the full read, the fuse of every target of the LoRA file, the checksums against
fuseproof1112.py's record, the stop rule. Beside that it checks that the three attention tensors the driver hashes are
still Turbo's (keyset.json). Reads only; pick.json goes to the scratch folder T1112_ROOT names, the summary to OUT.json.
Run with `python -I` through tt-project/harness/bin/fasth3-cpu (dryload1112_cand.sh)."""
import importlib.util
import json
import sys
import time


def main(driver, tree, ttnn_dir, tools, keyset, out):
    sys.path[:0] = [tree, ttnn_dir, tools]
    spec = importlib.util.spec_from_file_location("drive_t1112_cand_dry", driver)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    import torch

    t0 = time.perf_counter()
    state = m._load_picked(str(m.TURBO))
    rec = dict(m.PICK)
    sha = json.load(open(keyset))["sha"]
    rec["other_kind_is_turbo"] = all(v == sha[k]["turbo"] for k, v in rec["handed_other_kind"].items())
    rec["before_is_turbo"] = all(v == sha[k]["turbo"] for k, v in rec["before_fuse"].items())
    rec.update(load_and_fuse_s=round(time.perf_counter() - t0, 1), tensors=len(state), threads=torch.get_num_threads(),
               pst=time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600)))
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    keys = ("fused", "fused_differ_from_base", "proof_match", "other_kind_is_turbo", "before_is_turbo", "fuse_s",
            "load_and_fuse_s", "tensors", "threads")
    print("DRYLOAD1112 " + json.dumps({k: rec[k] for k in keys}))
    return 0 if rec["proof_match"] and rec["other_kind_is_turbo"] and rec["before_is_turbo"] else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:7]))
