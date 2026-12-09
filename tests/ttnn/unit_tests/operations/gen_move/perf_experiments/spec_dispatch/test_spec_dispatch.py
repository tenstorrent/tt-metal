"""Perf 2 / spec_dispatch: host cost of dispatching gen_move's cached l1_self program three ways.

  desc : current op — ProgramDescriptor (custom hash, common RT args patched in place) through the
         ProgramDescriptor overload (C++ wraps it in a fresh MeshProgramDescriptor every call).
  mesh : the same descriptor prebuilt ONCE inside a MeshProgramDescriptor, patched in place through a
         reference into it, dispatched through the MeshProgramDescriptor overload.
  spec : Metal 2.0 ProgramSpec built once; per call a ProgramRunArgs with the two common RT args.

Every variant runs the op's own fast path (G._entry, release, allocate, topology) and differs only in
the dispatch. c1 (1,1,2048,256) bfloat8_b, L1 block-sharded 8x8, holes above_half (d=+4352) and
above_full (d=+8704).

Run (one variant order per run; alternate fwd/rev across runs):
  scripts/run_safe_pytest.sh tests/ttnn/unit_tests/operations/gen_move/perf_experiments/spec_dispatch/test_spec_dispatch.py -k "host and fwd"
"""
import importlib
import statistics
import time
from pathlib import Path

import pytest
import torch
import ttnn
from eval.golden_tests.gen_move import helpers as H

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
PD = G._pd
X = ttnn.experimental
N = 60
pc = time.perf_counter_ns
KDIR = Path(__file__).parent / "kernels"
_EMPTY = {}


# ---------------------------------------------------------------------------------------------
# candidate builders (one per cache entry; keyed by the CachedProgram object)
# ---------------------------------------------------------------------------------------------
class MeshDispatch:
    """Prebuilt MeshProgramDescriptor; common RT args patched through references into it."""

    def __init__(self, program, device):
        pd = program.descriptor(0, 0)  # ProgramDescriptor with custom_program_hash set
        self.mpd = ttnn.MeshProgramDescriptor()
        self.mpd[ttnn.MeshCoordinateRange(device.shape)] = pd  # copied into the mesh descriptor
        _, inner = next(iter(self.mpd))  # reference_internal: the copy inside mpd
        self.handles = [k.common_runtime_args for k in inner.kernels]

    def __call__(self, out, src, dst):
        for h in self.handles:
            h[0] = src
            h[1] = dst
        return G._raw_generic_op([out], self.mpd)


class SpecDispatch:
    """ProgramSpec built once; per call only a ProgramRunArgs with src/dst."""

    def __init__(self, program, device):
        B = program.shard_bytes
        r = PD.effective_num_movers()
        ct = {
            "shard_bytes": B,
            "max_chunk_bytes": PD.effective_max_chunk_bytes(B),
            "num_movers": r,
        }
        cfgs = [X.create_reader_datamovement_config(), X.create_writer_datamovement_config()]
        self.names = [f"mover{i}" for i in range(r)]
        kernels = [
            X.KernelSpec(
                unique_id=self.names[i],
                source=str(KDIR / "l1_self_named.cpp"),
                hw_config=cfgs[i],
                compile_time_args=dict(ct, mover_id=i),
                runtime_arg_schema=X.KernelSpec.RuntimeArgSchema(common_runtime_arg_names=["src_addr", "dst_addr"]),
            )
            for i in range(r)
        ]
        self.spec = X.ProgramSpec(
            name="gen_move_l1_self",
            kernels=kernels,
            work_units=[X.WorkUnitSpec(name="main", kernels=self.names, target_nodes=program.grid)],
        )
        self.KRA = X.ProgramRunArgs.KernelRunArgs
        self.PRA = X.ProgramRunArgs

    def __call__(self, out, src, dst):
        KRA = self.KRA
        v = {"src_addr": src, "dst_addr": dst}
        ra = self.PRA(kernel_run_args=[KRA(kernel=n, common_runtime_arg_values=v) for n in self.names])
        return G._raw_generic_op([out], self.spec, ra, _EMPTY)


_DISPATCH = {}


def dispatcher(variant, program, device):
    if variant == "desc":
        return lambda out, src, dst: G._raw_generic_op([out], program.descriptor(src, dst))
    key = (variant, id(program))
    f = _DISPATCH.get(key)
    if f is None:
        f = (MeshDispatch if variant == "mesh" else SpecDispatch)(program, device)
        _DISPATCH[key] = f
    return f


def call(x, variant, T=None):
    """gen_move's l1 same-spec fast path, dispatch swapped. T: [t_before_dispatch, t_after]."""
    e = G._entry(x, None)
    device = x.device()
    src = x.buffer_address()
    G._raw_deallocate(x, True)
    if x.is_allocated():
        raise RuntimeError("release failed")
    out = G._raw_allocate(e.out_spec, device)
    assert not e.no_program and e.is_l1 and not e.relayout
    dst = out.buffer_address()
    d = dst - src
    if d == 0:
        return out
    assert not (PD.l1_stage_wins(e.region, d))  # c1 holes stay on l1_self
    f = dispatcher(variant, e.main, device)
    out.update_tensor_topology(x.tensor_topology())
    if T is not None:
        T.append(pc())
    r = f(out, src, dst)
    if T is not None:
        T.append(pc())
    return r


def _input():
    torch.manual_seed(0)
    return torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)


HOLES = ["above_half", "above_full"]
VARIANTS = ["desc", "mesh", "spec"]


@pytest.mark.parametrize("hole", HOLES)
def test_correct(hole, device):
    tin = _input()
    outs = {}
    for v in ["mesh", "spec", "gen", "desc"]:  # mesh first: its first call is a program-cache miss
        for rep in range(2):  # miss then hit (patched args must take effect on the hit)
            x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
            out = G.gen_move(x) if v == "gen" else call(x, v)
            outs[(v, rep)] = ttnn.to_torch(out)
            ttnn.deallocate(out)
            for k in keep:
                ttnn.deallocate(k)
    ref = outs[("gen", 0)]
    for k, t in outs.items():
        assert torch.equal(t.view(torch.int16), ref.view(torch.int16)), f"{k} differs from gen_move"
    print(f"\nCORRECT hole={hole}: {sorted(outs)} bit-exact vs gen_move", flush=True)


@pytest.mark.parametrize("order", ["fwd", "rev"])
@pytest.mark.parametrize("hole", HOLES)
def test_host(hole, order, device):
    tin = _input()
    impls = ["gen"] + VARIANTS
    if order == "rev":
        impls = impls[::-1]
    for impl in impls:
        tot, disp = [], []
        for i in range(N + 3):
            x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
            ttnn.synchronize_device(device)
            T = []
            t0 = pc()
            out = G.gen_move(x) if impl == "gen" else call(x, impl, T)
            t1 = pc()
            ttnn.synchronize_device(device)
            if i >= 3:
                tot.append((t1 - t0) / 1e3)
                if T:
                    disp.append((T[1] - T[0]) / 1e3)
            ttnn.deallocate(out)
            for k in keep:
                ttnn.deallocate(k)
        line = f"HOST hole={hole} order={order} impl={impl} total_us={statistics.median(tot):.1f}"
        if disp:
            line += f" generic_op_us={statistics.median(disp):.1f}"
        print("\n" + line, flush=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_profile(variant, device):
    """One profiled call per variant (use --profile); device ns read from the ops CSV."""
    tin = _input()
    for _ in range(2):
        x, keep = H.build_setup("above_half", tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
        out = call(x, variant)
        ttnn.synchronize_device(device)
        ttnn.deallocate(out)
        for k in keep:
            ttnn.deallocate(k)


def test_spec_split(device):
    """Attribution only: spec path = ProgramRunArgs build (Python) + generic_op (C++)."""
    tin = _input()
    build, gop = [], []
    for i in range(N + 3):
        x, keep = H.build_setup("above_half", tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
        ttnn.synchronize_device(device)
        e = G._entry(x, None)
        s = dispatcher("spec", e.main, device)
        src = x.buffer_address()
        G._raw_deallocate(x, True)
        out = G._raw_allocate(e.out_spec, device)
        dst = out.buffer_address()
        out.update_tensor_topology(x.tensor_topology())
        t0 = pc()
        v = {"src_addr": src, "dst_addr": dst}
        ra = s.PRA(kernel_run_args=[s.KRA(kernel=n, common_runtime_arg_values=v) for n in s.names])
        t1 = pc()
        G._raw_generic_op([out], s.spec, ra, _EMPTY)
        t2 = pc()
        ttnn.synchronize_device(device)
        if i >= 3:
            build.append((t1 - t0) / 1e3)
            gop.append((t2 - t1) / 1e3)
        ttnn.deallocate(out)
        for k in keep:
            ttnn.deallocate(k)
    print(
        f"\nSPLIT run_args_build_us={statistics.median(build):.1f} generic_op_us={statistics.median(gop):.1f}",
        flush=True,
    )
