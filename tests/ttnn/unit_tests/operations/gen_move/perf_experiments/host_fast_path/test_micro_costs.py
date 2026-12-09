"""Micro host costs of the pieces a gen_move fast path could use (host_fast_path idea)."""
import importlib, statistics, time
import pytest, torch, ttnn
from eval.golden_tests.gen_move import helpers as H

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
PD = importlib.import_module("ttnn.operations.gen_move.gen_move_program_descriptor")


def t(f, n=300):
    for _ in range(20):
        f()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        ts.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(ts)


def test_micro(device):
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    x, keep = H.build_setup("none", tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    spec = x.spec
    mc = x.memory_config()
    print(
        "\nINFO spec hashable:",
        type(spec).__hash__ is object.__hash__,
        "mc hash",
        hash(mc) == hash(x.memory_config()),
        "spec eq",
        spec == x.spec,
        "device same obj",
        x.device() is x.device(),
        "device is fixture",
        x.device() is device,
    )
    try:
        print("INFO shape hash", hash(x.shape) == hash(x.shape), "tile hash", hash(x.tile) == hash(x.tile))
    except Exception as e:
        print("INFO hash err", e)
    try:
        print("INFO dtype hash", hash(x.dtype), hash(x.layout))
    except Exception as e:
        print("INFO hash err2", e)
    prog = PD.build_l1_program(x)
    desc = prog.descriptor(1, 2)
    k0 = prog.kernels[0]
    print("INFO crta type", type(k0.common_runtime_args), "kernels copy?", desc.kernels[0] is desc.kernels[0])
    kl = desc.kernels
    kl[0].common_runtime_args[0] = 777
    print("INFO patch via desc.kernels sticks:", list(desc.kernels[0].common_runtime_args))
    knob = lambda: (
        PD.MAX_CHUNK_BYTES,
        PD.INFLIGHT_DEPTH,
        PD.NUM_MOVERS,
        PD.dram_knobs(),
        PD.relayout_knobs(),
        PD.pull_knobs(),
    )
    steps = {
        "isinstance2": lambda: (isinstance(x, ttnn.Tensor), isinstance(None, ttnn.MemoryConfig)),
        "storage_type": lambda: x.storage_type() != ttnn.StorageType.DEVICE,
        "is_allocated": lambda: x.is_allocated(),
        "spec": lambda: x.spec,
        "memory_config": lambda: x.memory_config(),
        "hash_mc": lambda: hash(mc),
        "mc_eq": lambda: mc == mc,
        "spec_eq": lambda: spec == spec,
        "shape": lambda: x.shape,
        "tuple_shape": lambda: tuple(x.shape),
        "padded_shape": lambda: x.padded_shape,
        "dtype": lambda: x.dtype,
        "layout": lambda: x.layout,
        "tile": lambda: x.tile,
        "str_tile": lambda: str(x.tile),
        "str_mc": lambda: str(mc),
        "page_size": lambda: x.buffer_page_size(),
        "num_pages": lambda: x.buffer_num_pages(),
        "buffer_address": lambda: x.buffer_address(),
        "device": lambda: x.device(),
        "topology": lambda: x.tensor_topology(),
        "knob_tuple": knob,
        "cache_key": lambda: G._cache_key(x, "l1_self"),
        "region_bytes": lambda: PD.region_bytes(spec, device),
        "validate": lambda: G.validate(x, None),
        "key_mc_shape": lambda: (mc, x.shape),
        "desc_build": lambda: prog.descriptor(1, 2),
        "desc_kernels_set": lambda: setattr(desc, "kernels", prog.kernels),
        "crta_patch_list": lambda: setattr(k0, "common_runtime_args", [3, 4]),
        "crta_patch_inplace": lambda: k0.common_runtime_args.__setitem__(0, 5),
        "hash_desc": lambda: ttnn.compute_program_descriptor_hash(desc),
        "dict_get_tuple": lambda: {}.get((1, 2)),
    }
    for name, f in steps.items():
        try:
            print(f"MICRO {name} {t(f):.2f} us", flush=True)
        except Exception as e:
            print(f"MICRO {name} ERR {e!r}", flush=True)
    ttnn.deallocate(x)
    try:
        print(
            "INFO after dealloc: topology",
            x.tensor_topology() is not None,
            "spec",
            x.spec == spec,
            "mc",
            x.memory_config() == mc,
        )
    except Exception as e:
        print("INFO after dealloc err", e)
    for k in keep:
        ttnn.deallocate(k)
