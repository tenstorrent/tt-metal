"""Mock-cluster compile of sparse_ring_sdpa (no hardware). main's mock path segfaults in load_sub_device_manager,
so the runtime helper is re-exec'd without loading the sub-device manager, then the repro runs as usual."""
import inspect
import sys
import textwrap

import tests.nightly.blackhole.sdpa.test_ring_joint_sdpa as trj

src = textwrap.dedent(inspect.getsource(trj.open_ring_joint_sdpa_runtime))
src = src.replace("mesh_device.load_sub_device_manager(sub_device_manager)", "pass").replace(
    "mesh_device.set_sub_device_stall_group([worker_sub_device_id])", "pass"
)
exec(compile(src, trj.__file__, "exec"), trj.__dict__)
sys.argv = [sys.argv[1]]
exec(compile(open(sys.argv[0]).read(), sys.argv[0], "exec"), {"__name__": "__main__"})
