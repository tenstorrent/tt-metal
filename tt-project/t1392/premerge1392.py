"""Task #1393 (part B of task #1392): the merged weights of arm AU, made once on CPU before the device job.

blx04 job 212 read the bf16 base H3, merged LightX2V v1.3 at 0.75 and Mystic V5 at 1.0 inside the job, with the
device held: 408 s of host work, and the 600 s cap cut the job at 80% of the conversion, before any clip. This
script does the same read and the same two merges off the device: the tree's own
MiniMaxH3TurboPipeline._read_transformer_state (generator seed 0) and then mystic1392.mystic_deltas through
_add_delta (generator seed 1), the calls and the order of the driver's hook. The state is written as shards that
follow the base folder's index, each read back and compared, with index.json written last. The driver's hook
then loads the folder (mystic1392.load_premerged) instead of merging; the leaf name of the weight cache does not
change.

usage: premerge1392.py <out folder>     env: PYTHONPATH with the tree copy, T1392_COMMIT (the tree's commit)
CPU only: no device is opened. Run through fasth3-cpu.
"""
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("T1393_BASE", "/home/smarton/models/minimax-h3"))
ADAPTER = Path("/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors")
STRENGTH, MYSTIC_STRENGTH = 0.75, 1.0
# Part D of task #1393 (arm l75): T1393_BASE names the full-file folder (ErosMax with Mystic at 0.25 in it, v1nm025) and
# T1393_MYSTIC=0 leaves the Mystic deltas out, so only the adapter is merged, at 0.75.
MYSTIC_ON = os.environ.get("T1393_MYSTIC", "1") == "1"
EXPECT = {"targets": 312, "dense": 0, "sets": 0, "mystic_keys": 302 if MYSTIC_ON else 0, "tensors": 638}  # blx04 job 212's log


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def main(out):
    from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as turbo

    spec = importlib.util.spec_from_file_location("mystic1392", HERE / "mystic1392.py")
    my = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(my)
    out = Path(out)
    assert not (out / "index.json").exists(), f"{out}/index.json exists: the folder is already made"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    def say(text):
        print(f"T1393 premerge {time.perf_counter() - t0:7.1f} s  {text}", flush=True)

    mystic_sha = sha256_file(my.MYSTIC) if MYSTIC_ON else None
    assert mystic_sha == my.MYSTIC_SHA256 or not MYSTIC_ON, mystic_sha
    with safe_open(str(ADAPTER), "pt") as f:
        metadata = f.metadata()
    p = object.__new__(turbo.MiniMaxH3TurboPipeline)  # only what the two read functions use; no device, no model
    p.weights_dir, p.transformer_file, p.transformer_subfolder = BASE, None, "transformer"
    p.lora_path, p.lora_strength, p.vsa_config = ADAPTER, STRENGTH, None
    p._lora_digest = turbo._file_digest(ADAPTER)
    p.hyperflow = turbo.MiniMaxH3HyperFlow.from_adapter_metadata(metadata, video_shift=12.0, audio_shift=3.0)
    assert p.hyperflow is None, "LightX2V v1.3 is no HyperFlow adapter"
    say(f"adapter {ADAPTER.name} digest {p._lora_digest[:12]}, Mystic sha256 ok; reading the base and merging the adapter")
    state = turbo.MiniMaxH3TurboPipeline._read_transformer_state(p)
    say(f"adapter merged: {p.merged_targets} targets, {p.merged_dense} dense adds, {p.merged_sets} sets")
    generator, merged = torch.Generator().manual_seed(1), 0
    for key, delta in my.mystic_deltas(my.MYSTIC, MYSTIC_STRENGTH) if MYSTIC_ON else ():
        p._add_delta(state, key, delta, generator)
        merged += 1
    say(f"Mystic V5 merged: {merged} keys; {len(state)} tensors (base {BASE})")
    got = {"targets": p.merged_targets, "dense": p.merged_dense, "sets": p.merged_sets, "mystic_keys": merged, "tensors": len(state)}  # fmt: skip
    assert got == EXPECT, (got, EXPECT)

    weight_map = json.loads((BASE / "transformer" / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    assert set(weight_map) == set(state), (len(weight_map), len(state))
    shards = []
    for name in sorted(set(weight_map.values())):
        part = {k: state[k] for k in sorted(state) if weight_map[k] == name}
        tmp = out / f".{name}.tmp"
        save_file(part, str(tmp))
        back = load_file(str(tmp))
        assert set(back) == set(part), name
        for k, v in part.items():
            assert back[k].dtype == v.dtype and torch.equal(back[k], v), (name, k)
        del back
        os.replace(tmp, out / name)
        shards.append({"file": name, "bytes": (out / name).stat().st_size, "tensors": len(part), "sha256": sha256_file(out / name)})
        say(f"shard {name}: {len(part)} tensors, {shards[-1]['bytes']} bytes, read back equal")
    index = {
        "built_from": {
            "base": str(BASE / "transformer"), "adapter": str(ADAPTER), "adapter_digest": p._lora_digest,
            "adapter_strength": STRENGTH, "mystic": my.MYSTIC if MYSTIC_ON else None, "mystic_sha256": mystic_sha,
            "mystic_strength": MYSTIC_STRENGTH if MYSTIC_ON else None, "commit": os.environ["T1392_COMMIT"]},  # fmt: skip
        "merged": got, "tensors": len(state), "shards": shards, "build_s": round(time.perf_counter() - t0, 1),
        "torch": torch.__version__, "threads": torch.get_num_threads()}  # fmt: skip
    tmp = out / ".index.json.tmp"
    tmp.write_text(json.dumps(index, indent=1))
    os.replace(tmp, out / "index.json")
    say(f"done: {len(shards)} shards, {sum(s['bytes'] for s in shards)} bytes, index.json written")


if __name__ == "__main__":
    main(sys.argv[1])
