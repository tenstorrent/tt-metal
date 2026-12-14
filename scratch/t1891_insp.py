# t1891: host-only read of a serialized Inspector folder (no device): the last runtime entries (op names).
import sys, time

Q = "/mnt/raid/smarton/fasth3-d30u08/t1891"
sys.path.insert(0, Q + "/triage/triage")
import triage  # noqa: F401
import inspector_data

t = time.time()
d = inspector_data.run(
    {
        "--inspector-log-path": sys.argv[1],
        "--inspector-rpc-port": "1",
        "--inspector-rpc-host": "localhost",
        "--inspector-disable-rank": True,
    },
    None,
)
print("loaded", type(d).__name__, "in %.1f s" % (time.time() - t))
e = d.getMeshWorkloadRuntimeEntries().runtimeEntries
print("runtime entries", len(e))
for x in sorted(e, key=lambda x: x.runtimeId)[-int(sys.argv[2]) :]:
    print(x.runtimeId, x.workloadId, x.traceId, x.operationName, str(x.operationParameters)[:110].replace("\n", " "))
