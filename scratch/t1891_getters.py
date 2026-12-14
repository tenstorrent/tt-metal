# t1891: host-only check that every Inspector getter the triage scripts use loads from a serialized folder
# (argv[1]); prints seconds and sizes. Opens no device.
import sys, time

sys.path.insert(0, "/mnt/raid/smarton/fasth3-d30u08/t1891/triage/triage")
import inspector_data

d = inspector_data.run(
    {
        "--inspector-log-path": sys.argv[1],
        "--inspector-rpc-port": "1",
        "--inspector-rpc-host": "localhost",
        "--inspector-disable-rank": True,
    },
    None,
)
for name, field in [
    ("getPrograms", "programs"),
    ("getMeshWorkloadRuntimeEntries", None),
    ("getAllBuildEnvs", None),
    ("getAllDispatchCoreInfos", None),
    ("getDevicesInUse", None),
    ("getGlobalSemaphores", None),
    ("getMeshDevices", None),
    ("getMetalDeviceIdMappings", None),
    ("getSystemMesh", None),
    ("getSockets", None),
]:
    t = time.time()
    try:
        r = getattr(d, name)()
        n = len(getattr(r, field)) if field else str(r)[:60].replace("\n", " ")
        print(f"{name}: ok {time.time() - t:.1f} s {n}", flush=True)
    except Exception as e:
        print(f"{name}: FAIL {type(e).__name__} {str(e)[:160]}", flush=True)
