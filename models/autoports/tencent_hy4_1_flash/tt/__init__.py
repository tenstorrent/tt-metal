# Bring-up only: importing the real ttnn opens the boards, and two processes on them hang both. While the bring-up's job queue exists
# (work/jobs/device.lock beside the checkout), ttnn can be imported only by processes that tools/djob.sh started. No effect elsewhere.
def _guard():
    import importlib.machinery, os, sys

    if "ttnn" in sys.modules or not os.path.exists("/home/ttuser/bringup-hy41-opus56/work/jobs/device.lock"):
        return
    pid = os.getpid()
    while pid > 1:
        try:
            argv = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
            if any(a.endswith(b"tools/djob.sh") for a in argv[:2]):
                return
            pid = int(open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[1])
        except OSError:
            break

    class Guard:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if name == "ttnn":
                spec = importlib.machinery.PathFinder.find_spec(name, path)
                if spec and "host_ttnn" not in (spec.origin or ""):
                    raise ImportError("ttnn opens the boards: run this through tools/djob.sh (bringup RULES.md)")

    sys.meta_path.insert(0, Guard)


_guard()
