"""task 1548: the edits of bin/fasth3-score-bean (the withdrawn-box list), written beside the file and renamed over it"""
import os
import sys

path = sys.argv[1]
src = open(path).read()


def sub(old, new, count=1):
    global src
    assert src.count(old) == count, (old, src.count(old))
    src = src.replace(old, new)


sub("""The hosts, in order (the first usable one wins): yyz2-d26u02, then yyz2-d35u08, their host CPUs only
(FASTH3_SCORE_BEAN_HOSTS, a comma list, names others; FASTH3_SCORE_BEAN_HOST names one). Everything of ours on a host is under
""", """The hosts, in order (the first usable one wins): yyz2-d30u08, then yyz2-c31u02, their host CPUs only
(FASTH3_SCORE_BEAN_HOSTS, a comma list, names others; FASTH3_SCORE_BEAN_HOST names one). A box on the list of
those their owner asked back (bin/fasth3-boxes-withdrawn.txt, message id 4245) is never a host, whoever names it:
it is dropped from the list, and stage and status answer 75 for it. Everything of ours on a host is under
""")
sub("""HOSTS = [h for h in (os.environ.get("FASTH3_SCORE_BEAN_HOST") or os.environ.get("FASTH3_SCORE_BEAN_HOSTS")
                     or "yyz2-d26u02,yyz2-d35u08").replace(" ", "").split(",") if h]
if os.environ.get("FASTH3_SCORE_BEAN_PARITY_RUN"):
    HOSTS = HOSTS[:1]  # the parity run of one host
HOST = HOSTS[0]  # the host in hand: usable() sets it
""", """sys.path.insert(0, HERE)
import fasth3_withdrawn  # noqa: E402  the boxes their owner asked back (task 1548)

NAMED = [h for h in (os.environ.get("FASTH3_SCORE_BEAN_HOST") or os.environ.get("FASTH3_SCORE_BEAN_HOSTS")
                     or "yyz2-d30u08,yyz2-c31u02").replace(" ", "").split(",") if h]
HOSTS = [h for h in NAMED if not fasth3_withdrawn.why(h)]  # a box its owner asked back is never a host
if os.environ.get("FASTH3_SCORE_BEAN_PARITY_RUN"):
    HOSTS = HOSTS[:1]  # the parity run of one host
HOST = HOSTS[0] if HOSTS else ""  # the host in hand: usable() sets it
""")
sub("""def remote(script, timeout=60):
    cmd = lk()""", """def gone():
    \"\"\"why nothing goes to the host in hand: no host, or a box its owner asked back; '' for any other\"\"\"
    return fasth3_withdrawn.why(HOST) if HOST else "no host of the list is left"


def remote(script, timeout=60):
    if gone():
        return 75, gone() + "\\n"
    cmd = lk()""")
sub("""def rsync(args, timeout=280):
    cmd = lk()""", """def rsync(args, timeout=280):
    if gone():
        return 75, gone() + "\\n"
    cmd = lk()""")
sub("""    hosts = dict(old.get("hosts") or {})
    for h in HOSTS:""", """    hosts = {h: v for h, v in (old.get("hosts") or {}).items() if not fasth3_withdrawn.why(h)}
    for h in HOSTS:""")
sub("""    why = "" if pick else "no host of the list is left" if not whys else""", """    left = len(NAMED) - len(HOSTS)
    none = "no host of the list is left" + (" (%d of them: the owner asked the box back, bin/fasth3-boxes-withdrawn.txt)" % left if left else "")
    why = "" if pick else none if not whys else""")
sub("""    HOST = pick or (whys[0][0] if whys else HOSTS[0])""", """    HOST = pick or (whys[0][0] if whys else HOSTS[0] if HOSTS else "")""")
sub("""    if cmd in ("stage", "status") and len(argv) > 2:
        HOST = argv[2]
""", """    if cmd in ("stage", "status") and len(argv) > 2:
        HOST = argv[2]
    if cmd in ("stage", "status") and gone():
        print("%s %s: %s" % ("STAGE_FAILED" if cmd == "stage" else "STATUS_FAILED", HOST or "no host", gone()))
        return 75
""")
tmp = path + ".t1548"
with open(tmp, "w") as fh:
    fh.write(src)
os.chmod(tmp, os.stat(path).st_mode)
os.replace(tmp, path)
print("patched", path)
