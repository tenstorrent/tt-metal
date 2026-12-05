"""premerge1321.py <adapter.safetensors> <out dir>: task 1321, CPU only (start it with premerge1321.sh).
Base H3 + a step adapter merged on the host by the tree's own reader (MiniMaxH3TurboPipeline._read_transformer_state,
the call a device job makes on a weight-cache miss; blx04 job 739 spent 201 s in it), kept as safetensors shards of
about 4 G with merged.json beside them. A device job then converts from these files (drive_t1321.py, T1321_MERGED)
and writes no leaf. Every shard is read back and compared bit for bit with the state in memory before merged.json
is written, with the same calls the driver makes; the read-back time is the job's read time."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

torch.set_num_threads(min(4, int(os.environ.get("OMP_NUM_THREADS", "4"))))
from safetensors.torch import load_file, save_file

from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline as Turbo

adapter, out = Path(sys.argv[1]), Path(sys.argv[2])
assert adapter.is_file() and adapter.suffix == ".safetensors", adapter
out.mkdir(parents=True, exist_ok=True)
assert not (out / "merged.json").exists(), f"{out}/merged.json is already there"
for old in out.glob("merged-*.safetensors*"):  # shards of a stopped run of this script
    old.unlink()


def say(text):
    print(f"PREMERGE {time.strftime('%H:%M:%S')} {text}", flush=True)


digest = hashlib.sha256()
with open(adapter, "rb") as f:
    while chunk := f.read(1 << 24):
        digest.update(chunk)
digest = digest.hexdigest()
say(f"adapter {adapter.name} sha256 {digest[:12]}, {adapter.stat().st_size} bytes")

p = object.__new__(Turbo)  # the reader only: no device, no pipeline built
p.weights_dir = Path(os.environ["MINIMAX_H3_MODEL_PATH"])
p.transformer_subfolder, p.transformer_file = "transformer", None
p.hyperflow, p.vsa_config, p.lora_path, p.lora_strength = None, None, adapter, 1.0
times = {}
read0 = Turbo._read_safetensors


def read(subfolder):
    t = time.time()
    state = read0(p, subfolder)
    times["read_s"] = round(time.time() - t, 1)
    say(f"base {p.weights_dir / subfolder}: {len(state)} tensors read in {times['read_s']} s")
    return state


p._read_safetensors = read
t0 = time.time()
state = p._read_transformer_state()
times["merge_s"] = round(time.time() - t0 - times["read_s"], 1)
say(f"merged {p.merged_targets} targets, {p.merged_dense} dense adds, {p.merged_sets} sets in {times['merge_s']} s")

order, files, group, size = list(state), [], {}, 0
t0 = time.time()


def flush():
    global group, size
    if not group:
        return
    name = f"merged-{len(files):03d}.safetensors"
    save_file(group, str(out / (name + ".tmp")))
    (out / (name + ".tmp")).rename(out / name)
    files.append({"name": name, "bytes": (out / name).stat().st_size, "tensors": len(group)})
    group, size = {}, 0


for key in order:
    tensor = state[key].contiguous()
    state[key] = tensor
    group[key] = tensor
    size += tensor.numel() * tensor.element_size()
    if size >= 4 << 30:
        flush()
flush()
times["save_s"] = round(time.time() - t0, 1)
say(f"{len(files)} shards, {sum(f['bytes'] for f in files) / 2**30:.1f} G written in {times['save_s']} s")

t0, seen = time.time(), 0
for name in sorted(f["name"] for f in files):  # the driver's read: sorted shards, load_file, update
    back = load_file(str(out / name))
    times.setdefault("reload_only_s", 0.0)
    for key, tensor in back.items():
        want = state[key]
        assert tensor.dtype == want.dtype and tensor.shape == want.shape, key
        if tensor.dtype == torch.bfloat16:
            assert torch.equal(tensor.view(torch.int16), want.view(torch.int16)), key
        else:
            assert torch.equal(tensor, want), key
        seen += 1
    del back
assert seen == len(order), (seen, len(order))
times["reload_and_compare_s"] = round(time.time() - t0, 1)
t0 = time.time()
for name in sorted(f["name"] for f in files):
    back = load_file(str(out / name))
    del back
times["reload_only_s"] = round(time.time() - t0, 1)
say(f"read back and compared {seen} tensors in {times['reload_and_compare_s']} s; a plain read back takes {times['reload_only_s']} s")
dtypes = {}
for tensor in state.values():
    dtypes[str(tensor.dtype)] = dtypes.get(str(tensor.dtype), 0) + 1
meta = {
    "adapter": str(adapter), "adapter_sha256": digest, "strength": 1.0, "base": str(p.weights_dir / "transformer"),
    "tree": os.environ.get("T1321_TREE"), "keys": len(order), "merged": p.merged_targets, "dense": p.merged_dense,
    "sets": p.merged_sets, "dtypes": dtypes, "files": files, "times": times, "threads": torch.get_num_threads(),
    "order": order,
}
tmp = out / "merged.json.tmp"
tmp.write_text(json.dumps(meta))
tmp.rename(out / "merged.json")
say(f"done: {out}/merged.json")
