# t1891: host-only look at what the tt-triage option parser sees (no device).
import sys

Q = "/mnt/raid/smarton/fasth3-d30u08/t1891"
sys.path.insert(0, Q + "/triage/triage")
import triage

orig = triage.parse_arguments


def wrapped(scripts={}, script_path=None, argv=None, only_triage_script_args=False):
    names = [s.name for s in scripts.values()]
    print(
        "PARSE scripts=%d only=%s has_cs=%s has_insp=%s"
        % (len(names), only_triage_script_args, "dump_callstacks_tensix" in names, "inspector_data" in names)
    )
    for s in scripts.values():
        if s.name in ("inspector_data", "dump_callstacks_tensix"):
            print("DOC", s.name, repr((s.documentation or "")[:160]))
    return orig(scripts, script_path, argv, only_triage_script_args)


triage.parse_arguments = wrapped
triage._init_ttexalens = lambda a: (_ for _ in ()).throw(SystemExit("ARGS OK"))
sys.argv = ["tt-triage.py"] + sys.argv[1:]
triage.main()
