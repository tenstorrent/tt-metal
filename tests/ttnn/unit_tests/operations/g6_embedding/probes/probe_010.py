import ttnn

k = ttnn.KernelDescriptor(
    kernel_source="x.cpp",
    core_ranges=ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))]),
    compile_time_args=[],
    runtime_args=ttnn.RuntimeArgs(),
    config=ttnn.ReaderConfigDescriptor(),
)
rt = ttnn.RuntimeArgs()
rt[0][0] = [1, 2]
rt[1][0] = [3, 4]
k.runtime_args = rt
d = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[])
print("PROBE type kernels", type(d.kernels))
kk = d.kernels[0]
print("PROBE before", list(kk.runtime_args[0][0]))
kk.runtime_args[0][0][0] = 99
print("PROBE after elem set via kk", list(d.kernels[0].runtime_args[0][0]))
d.kernels[0].runtime_args[1][0] = [7, 8]
print("PROBE after row set", list(d.kernels[0].runtime_args[1][0]))
print("PROBE dir RuntimeArgs", [a for a in dir(rt) if not a.startswith("__")])
