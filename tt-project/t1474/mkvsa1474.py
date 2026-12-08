"""Task 1474: the '_vsa' transformer leaf of HyperFlow Flash, made on CPU (no device opened).

The VSA build caches apart from the plain one only by one extra weight per transformer block, the zero
`to_gate_compress.weight` (attention_minimax_h3.py: the Flash checkpoint carries no gate). So the leaf is a reflink
copy of the plain Flash leaf plus that zero tensor under each block's name.

Proof that the device-free mesh mapper writes what a device job writes: block 0's `to_qkv.weight` (the same layer
kind, ColParallelLinear, the same placements) is read back, mapped again without a device and dumped; the bytes must
equal the cached file, else nothing is written.

usage: mkvsa1474.py <plain leaf dir> <vsa leaf dir>
"""
import filecmp
import json
import subprocess
import sys
from pathlib import Path

import torch
import ttnn

SRC, DST = Path(sys.argv[1]), Path(sys.argv[2])
IN, OUT, TP, SP = 5376, 7168, 4, 8  # hidden size, inner dim, mesh 4x8: TP on mesh axis 0
mapper = ttnn.create_mesh_mapper(
    ttnn.MeshShape(TP, SP), ttnn.MeshMapperConfig([ttnn.PlacementShard(1), ttnn.PlacementReplicate()])
)


def mapped(x):
    return ttnn.from_torch(x, layout=ttnn.Layout.TILE, dtype=ttnn.bfloat16, mesh_mapper=mapper)


tmp = DST.parent / (DST.name + ".tmp")
subprocess.run(["rm", "-rf", str(tmp)], check=True)
tmp.mkdir(parents=True)

# ---- the proof ----
ref = SRC / "transformer_blocks.0.attn.to_qkv.weight.tensorbin"
host = ttnn.load_tensor(str(ref), device=None)
shards = ttnn.get_device_tensors(host)
print("ref shards", len(shards), "shard shape", tuple(shards[0].shape), "dtype", host.dtype, "layout", host.layout, flush=True)
step = len(shards) // TP
assert len(shards) in (TP, TP * SP), len(shards)
whole = torch.cat([ttnn.to_torch(shards[i * step]) for i in range(TP)], dim=1)
again = tmp / "proof.tensorbin"
ttnn.dump_tensor(str(again), mapped(whole), mode=ttnn.DumpTensorMode.LOCAL)
same = filecmp.cmp(str(ref), str(again), shallow=False)
print("whole dtype", whole.dtype, flush=True)
print("proof: device-free dump of block 0 to_qkv equals the cached file:", same, flush=True)
again.unlink()
if not same:
    sys.exit("proof failed: the device-free mapper writes other bytes; no leaf written")

# ---- the gate ----
gate = tmp / "gate.tensorbin"
ttnn.dump_tensor(str(gate), mapped(torch.zeros(IN, OUT, dtype=whole.dtype)), mode=ttnn.DumpTensorMode.LOCAL)
back = ttnn.get_device_tensors(ttnn.load_tensor(str(gate), device=None))
assert tuple(back[0].shape) == (IN, OUT // TP), tuple(back[0].shape)
assert all(float(ttnn.to_torch(t).abs().max()) == 0.0 for t in back[:: max(1, len(back) // TP)])

names = sorted(p.name for p in SRC.glob("transformer_blocks.*.attn.to_qkv.weight.tensorbin"))
assert len(names) == 47, len(names)
for p in SRC.iterdir():
    if p.name != "cache_dict.json":
        subprocess.run(["cp", "--reflink=always", str(p), str(tmp / p.name)], check=True)
for n in names:
    subprocess.run(
        ["cp", "--reflink=always", str(gate), str(tmp / n.replace("to_qkv.weight", "to_gate_compress.weight"))], check=True
    )
gate.unlink()
(tmp / "cache_dict.json").write_text(
    json.dumps({"format": 1, "source": f"task 1474: reflink copy of {SRC} plus 47 zero to_gate_compress weights (mkvsa1474.py, CPU)"})
)
DST.parent.mkdir(parents=True, exist_ok=True)
tmp.rename(DST)
print("leaf written:", DST, "files", len(list(DST.iterdir())), flush=True)
