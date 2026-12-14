# t1891: host-only check of the tt-triage options of triage1891.sh: stops before the device is opened.
import sys

Q = "/mnt/raid/smarton/fasth3-d30u08/t1891"
sys.path.insert(0, Q + "/triage/triage")
import triage


def stop(args):
    print(
        "ARGS OK run=%s rpc-port=%s log-path=%s"
        % (args["--run"], args["--inspector-rpc-port"], args["--inspector-log-path"])
    )
    raise SystemExit(0)


triage._init_ttexalens = stop
sys.argv = ["tt-triage.py"] + sys.argv[1:]
triage.main()
