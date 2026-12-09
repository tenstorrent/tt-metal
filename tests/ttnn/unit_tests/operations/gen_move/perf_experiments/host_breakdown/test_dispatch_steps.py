"""Per-step host timing of gen_move's dispatch half at d != 0 (perf tournament 1)."""
import importlib, time, statistics
import pytest, torch, ttnn
from eval.golden_tests.gen_move import helpers as H

G = importlib.import_module("ttnn.operations.gen_move.gen_move")
PD = importlib.import_module("ttnn.operations.gen_move.gen_move_program_descriptor")
N = 40


def test_dispatch_steps(device):
    tin = torch.randn((1, 1, 2048, 256)).to(torch.bfloat16)
    hole = "above_half"
    x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
    prog = PD.build_l1_program(x)
    src = x.buffer_address()
    for t in keep + [x]:
        ttnn.deallocate(t)

    def t(f, n=200):
        ts = []
        for _ in range(n):
            t0 = time.perf_counter()
            f()
            ts.append((time.perf_counter() - t0) * 1e6)
        return statistics.median(ts)

    print(f"\nDSTEP descriptor_build {t(lambda: prog.descriptor(src, src + 4352)):.2f} us")
    desc = prog.descriptor(src, src + 4352)
    print(f"\nDSTEP hash {t(lambda: ttnn.compute_program_descriptor_hash(desc)):.2f} us")
    print(f"\nDSTEP ProgramDescriptor_empty {t(lambda: ttnn.ProgramDescriptor()):.2f} us")
    kd = desc.kernels
    print(f"\nDSTEP read_kernels_attr {t(lambda: desc.kernels):.2f} us")

    def run(mode):
        ts = []
        for i in range(N + 3):
            x, keep = H.build_setup(hole, tin, device, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT)
            ttnn.synchronize_device(device)
            s = x.buffer_address()
            spec = x.spec
            topo = x.tensor_topology()
            ttnn.deallocate(x, force=True)
            out = ttnn.allocate_tensor_on_device(spec, device)
            dd = out.buffer_address()
            t0 = time.perf_counter()
            if mode == "plain":
                dsc = prog.descriptor(s, dd)
                out.update_tensor_topology(topo)
                ttnn.generic_op([out], dsc)
            elif mode == "custom_hash":
                dsc = prog.descriptor(s, dd)
                dsc.custom_program_hash = 0x6E4D0F1
                out.update_tensor_topology(topo)
                ttnn.generic_op([out], dsc)
            elif mode == "raw_generic":
                dsc = prog.descriptor(s, dd)
                dsc.custom_program_hash = 0x6E4D0F1
                ttnn._ttnn.operations.generic.generic_op([out], dsc)
            elif mode == "topology_only":
                out.update_tensor_topology(topo)
            elif mode == "desc_only":
                prog.descriptor(s, dd)
            ts.append((time.perf_counter() - t0) * 1e6)
            ttnn.synchronize_device(device)
            ttnn.deallocate(out)
            for k in keep:
                ttnn.deallocate(k)
        return statistics.median(ts[3:])

    for mode in ("plain", "custom_hash", "raw_generic", "topology_only", "desc_only", "plain"):
        print(f"\nDSTEP mode={mode} {run(mode):.2f} us", flush=True)
