# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
# Run with teardown_rank_probe --mesh on the default two-rank mock topology.
set pagination off
set confirm off
set print thread-events off
set disable-randomization off
set debuginfod enabled off
handle SIGTERM nostop noprint pass
start
python
import gdb

# Observe the actual library. Recording a return distinguishes a completed close from a call
# that entered a barrier and hung. A function can run more than once during normal shutdown.
required = [
    "tt::tt_metal::distributed::MeshDeviceImpl::close_impl",
    "tt::tt_metal::distributed::MeshDevice::~MeshDevice",
    "tt::tt_metal::DeviceManager::close_devices",
    "tt::tt_metal::Device::close",
    "tt::tt_metal::DeviceManager::~DeviceManager",
    "tt::tt_metal::MetalContext::teardown_dispatch_state",
    "tt::tt_metal::MetalContext::teardown",
    "tt::tt_metal::MetalContext::~MetalContext",
    "tt::tt_metal::MetalEnvImpl::teardown_fabric_objects",
    "tt::tt_metal::distributed::SystemMesh::~SystemMesh",
    "tt::tt_fabric::ControlPlane::~ControlPlane",
    "tt::Cluster::~Cluster",
    "tt::tt_metal::MetalEnvImpl::~MetalEnvImpl",
    "tt::tt_metal::MetalEnv::~MetalEnv",
    "MPI_Finalize",
]
# These can be inlined or absent in other builds and fabric configurations.
optional = [
    "tt::tt_metal::BuildEnvManager::~BuildEnvManager",
    "tt::tt_metal::Hal::~Hal",
    "tt::llrt::RunTimeOptions::~RunTimeOptions",
    "tt::tt_metal::DispatchKernelInitializer::teardown",
    "tt::tt_metal::FabricFirmwareInitializer::teardown",
    "tt::tt_metal::ProfilerInitializer::teardown",
    "tt::tt_metal::CommandQueueInitializer::teardown",
    "tt::tt_fabric::FabricContext::~FabricContext",
]
entries = {}
returns = {}
completed = set()
hits = []

def on_stop(event):
    # Temporary return breakpoints are deleted by the time 'continue' returns.
    hits[:] = [bp.number for bp in getattr(event, "breakpoints", [])]

gdb.events.stop.connect(on_stop)
for name in required + optional:
    try:
        entries[gdb.Breakpoint(name, internal=True).number] = name
    except gdb.error:
        if name in required:
            raise
while gdb.selected_inferior().pid:
    hits.clear()
    gdb.execute("continue", to_string=True)
    for number in hits:
        if number in entries:
            ret = gdb.FinishBreakpoint(gdb.newest_frame(), internal=True)
            returns[ret.number] = entries[number]
        elif number in returns:
            completed.add(returns.pop(number))
for name in required + optional:
    print("close audit: {} {}".format("returned" if name in completed else "unobserved", name))
exit_code = int(gdb.parse_and_eval("$_exitcode"))
if exit_code == 143:
    required.remove("MPI_Finalize")
    if "MPI_Finalize" in returns.values() or "MPI_Finalize" in completed:
        raise gdb.GdbError("Stopped rank entered MPI_Finalize")
elif exit_code != 0:
    raise gdb.GdbError("Unexpected rank exit {}".format(exit_code))
missing = set(required) - completed
if missing:
    raise gdb.GdbError("Missing teardown returns: " + ", ".join(sorted(missing)))
end
