#!/usr/bin/env python3
"""Task 1675: make drive_ours1675.py / drive_his1675.py from task 1672's drivers by adding the profile hooks.

The hooks are dormant unless T1675_PROF names prof1675.py: then every clip is stopped at the audio
SectionStart (second door: the video decode), the op-id records are written per clip to
prof.<job>.c<n>.json, and a timer leaves T1675_PROF_CLOSE seconds for the profiler's close.
Each anchor must occur exactly once. Usage: patch1675.py (run in tt-project/t1675).
"""
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE.parent / "t1672"

IMPORT_AT = 'ROOT = Path(os.environ["T1205_ROOT"])\n'
IMPORT = '''PROF = None
if os.environ.get("T1675_PROF"):
    import importlib.util

    _ps = importlib.util.spec_from_file_location("prof1675", os.environ["T1675_PROF"])
    PROF = importlib.util.module_from_spec(_ps)
    _ps.loader.exec_module(PROF)
    PROF.install()
PROF_STOP = os.environ.get("T1675_PROF_STOP", "audio")
PROF_CLOSE = float(os.environ.get("T1675_PROF_CLOSE", "190"))
'''
EVENT_AT = '''        with open(ROOT / "progress.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\\n")
'''
EVENT = '''        if PROF:
            PROF.mark(name, rec)
''' + EVENT_AT + '''        if PROF and kind == "SectionStart" and rec.get("name") == PROF_STOP:
            raise PROF.Stop
'''
DECODE_AT = "        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)\n"
DECODE = "        if PROF:\n            raise PROF.Stop\n" + DECODE_AT
LOOP_AT = '''            clip_s = _render(pipeline, c, req, image, rendered == 0, last)
            rendered += 1
            if not (c["warm"] or c["first_of_kind"]):
                _set_time(key, clip_s)
'''
LOOP = '''            if PROF and rendered and _left() < PROF_CLOSE + 25:
                raise OutOfTime(f"{name}: {_left():.0f} s left, the profiler's close needs {PROF_CLOSE:.0f} s")
            watch = None
            if PROF:
                watch = threading.Timer(
                    max(1.0, _left() - PROF_CLOSE),
                    lambda: signal.pthread_kill(threading.main_thread().ident, signal.SIGTERM),
                )
                watch.daemon = True
                watch.start()
            try:
                clip_s = _render(pipeline, c, req, image, rendered == 0, last)
                ended = "whole clip"
            except BaseException as e:
                if not PROF:
                    raise
                clip_s, ended = None, type(e).__name__
                if not isinstance(e, PROF.Stop):
                    PROF.dump(ROOT / f"prof.{os.environ.get('T1205_JOB', 'x')}.c{rendered + 1}.json", clip=name, n=rendered + 1, ended=ended)
                    raise
            finally:
                if watch is not None:
                    watch.cancel()
            if PROF:
                kept = PROF.dump(ROOT / f"prof.{os.environ.get('T1205_JOB', 'x')}.c{rendered + 1}.json", clip=name, n=rendered + 1, ended=ended)
                logger.info(f"T1675 prof: {name} ended with {ended}, {kept} records, op id {PROF.ops()}, {_left():.0f} s left")
            rendered += 1
            if clip_s is not None and not (c["warm"] or c["first_of_kind"]):
                _set_time(key, clip_s)
'''

for who in ("ours", "his"):
    s = (SRC / f"drive_{who}1672.py").read_text()
    for at, new in ((IMPORT_AT, IMPORT_AT + IMPORT), (EVENT_AT, EVENT), (DECODE_AT, DECODE), (LOOP_AT, LOOP)):
        assert s.count(at) == 1, (who, at[:60], s.count(at))
        s = s.replace(at, new)
    (HERE / f"drive_{who}1675.py").write_text(s)
    print(who, len(s.splitlines()), "lines")
