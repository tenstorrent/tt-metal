"""task 1548: the edits of bin/fasth3-checks-spill-pre and of the two test files (the withdrawn-box list)"""
import os
import sys

BIN = sys.argv[1]


def patch(path, subs):
    src = open(path).read()
    for old, new in subs:
        assert src.count(old) == 1, (path, old, src.count(old))
        src = src.replace(old, new)
    tmp = path + ".t1548"
    with open(tmp, "w") as fh:
        fh.write(src)
    os.chmod(tmp, os.stat(path).st_mode)
    os.replace(tmp, path)
    print("patched", path)


patch(BIN + "/fasth3-checks-spill-pre", [
    ("""It says no when
- Quad's box-status row""", """It says no when
- the box is on the list of those their owner asked back (bin/fasth3-boxes-withdrawn.txt, message id 4245): in every
  mode, so no staging, record or mirror base goes there either;
- Quad's box-status row"""),
    ("""FASTH3_CHECKS_HARNESS, FASTH3_CHECKS_LIVE (the fresh-read command, instead of the ssh).
\"\"\"""", """FASTH3_CHECKS_HARNESS, FASTH3_CHECKS_LIVE (the fresh-read command, instead of the ssh), FASTH3_BOXES_WITHDRAWN.
\"\"\""""),
    ("""HARNESS = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
""", """HARNESS = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import fasth3_withdrawn  # noqa: E402  the boxes their owner asked back (task 1548)

"""),
    ("""        sys.stderr.write(__doc__)
        return 2
    if mode == "--mirror":""", """        sys.stderr.write(__doc__)
        return 2
    gone = fasth3_withdrawn.why(alias)
    if gone:
        print("fasth3-checks-spill-pre: no checks run on %s now: %s" % (alias, gone))
        return 75
    if mode == "--mirror":"""),
])
patch(BIN + "/tests/test_fasth3_score_bean.py", [
    ("""    (tmp_path / "proc").mkdir()
    env = dict(os.environ, FASTH3_SCORE_STATE=str(tmp_path / "state"),""", """    (tmp_path / "proc").mkdir()
    (tmp_path / "withdrawn.txt").write_text("")  # the stand-in hosts carry the names of two boxes the real list has
    env = dict(os.environ, FASTH3_BOXES_WITHDRAWN=str(tmp_path / "withdrawn.txt"), FASTH3_SCORE_STATE=str(tmp_path / "state"),"""),
    ("""    for v in ("TTP_RUN_DIR", "FASTH3_SCORE_BEAN_PARITY_RUN", "FASTH3_SCORE_BEAN_HOST", "FASTH3_SCORE_BEAN_HOSTS", "SLOW"):
        env.pop(v, None)
    return root, env
""", """    for v in ("TTP_RUN_DIR", "FASTH3_SCORE_BEAN_PARITY_RUN", "FASTH3_SCORE_BEAN_HOST", "FASTH3_SCORE_BEAN_HOSTS", "SLOW"):
        env.pop(v, None)
    env["FASTH3_SCORE_BEAN_HOSTS"] = "yyz2-d26u02,yyz2-d35u08"
    return root, env
"""),
    ("""def test_the_next_host_of_the_list_takes_it_when_the_first_is_busy(tmp_path):""", """def test_a_box_its_owner_asked_back_is_never_a_host(tmp_path):
    \"\"\"task 1548: with the real list no call names or reaches one of the ten boxes, whoever names it\"\"\"
    root, env = _host(tmp_path)
    for h in ("yyz2-d26u02", "yyz2-d35u08", "yyz2-d30u08"):
        (tmp_path / "state").mkdir(exist_ok=True)
        (tmp_path / "state" / ("bean-parity." + h)).write_text("row\\n")
    assert _run(env, "up", "--fresh").returncode == 0  # the stand-in list is empty: the host is usable
    ssh = tmp_path / "ssh"
    ssh.write_text('#!/bin/bash\\necho "$@" >> %s\\nexit 1\\n' % (tmp_path / "reached"))
    real = (BIN / "fasth3-boxes-withdrawn.txt").read_text()
    boxes = [line for line in real.splitlines() if line.startswith("yyz2-")]
    assert len(boxes) == 10 and "message id 4245" in real
    for listed in (BIN / "fasth3-boxes-withdrawn.txt", tmp_path / "missing.txt"):  # a list that cannot be read lists every box
        env["FASTH3_BOXES_WITHDRAWN"] = str(listed)
        for named in ({}, {"FASTH3_SCORE_BEAN_HOST": "yyz2-d26u02"}, {"FASTH3_SCORE_BEAN_HOSTS": ",".join(boxes)}):
            r = _run(dict(env, **named), "up", "--fresh")
            assert r.returncode == 75 and "the owner asked the box back" in r.stdout, r.stdout
            assert not any(b in r.stdout + _run(dict(env, **named), "why").stdout for b in boxes), r.stdout
        for cmd, word in (("stage", "STAGE_FAILED"), ("status", "STATUS_FAILED")):
            r = _run(env, cmd, "yyz2-d35u08")
            assert r.returncode == 75 and word in r.stdout and "asked back" in r.stdout, r.stdout
            assert _run(env, cmd).returncode == 75  # no host of the list is left
        listing = tmp_path / "list"
        listing.write_text("%s x - %s\\n" % (tmp_path / "x.mp4", tmp_path / "x.log"))
        (tmp_path / "x.mp4").write_text("clip")
        assert _run(env, "--list", str(listing)).returncode == 75
    assert not (tmp_path / "reached").exists()
    env["FASTH3_BOXES_WITHDRAWN"] = str(BIN / "fasth3-boxes-withdrawn.txt")
    (tmp_path / "quad.tsv").write_text(HEAD + FREE.replace("d26u02", "d30u08"))
    r = _run(dict(env, FASTH3_SCORE_BEAN_HOSTS="yyz2-d26u02,yyz2-d30u08"), "up", "--fresh")  # a box off the list is asked as before
    assert json.loads(r.stdout.splitlines()[-1])["host"] == "yyz2-d30u08" and "d30u08" in (tmp_path / "reached").read_text(), r.stdout


def test_the_next_host_of_the_list_takes_it_when_the_first_is_busy(tmp_path):"""),
])
patch(BIN + "/tests/test_fasth3_checks_spill.py", [
    ("""    monkeypatch.setenv("FASTH3_CHECKS_LIVE", "false")  # tests never ssh to the box
""", """    monkeypatch.setenv("FASTH3_CHECKS_LIVE", "false")  # tests never ssh to the box
    (tmp_path / "withdrawn.txt").write_text("")  # the stand-in box carries the name of one the real list has
    monkeypatch.setenv("FASTH3_BOXES_WITHDRAWN", str(tmp_path / "withdrawn.txt"))
"""),
    ("""def test_check_scripts_take_their_python_from_the_wrapper():""", """def test_pre_hook_refuses_a_box_its_owner_asked_back(box, tmp_path, capsys, monkeypatch):
    \"\"\"task 1548: the ten boxes of message id 4245 get no checks run, staging, record or mirror base, free or not\"\"\"
    assert pre.main(["--record", "yyz2-d26u02"]) == 0 and pre.main(["--mirror", "abc123", "yyz2-d26u02"]) == 0
    assert pre.main(["yyz2-d26u02"]) == 0  # free, staged and with a base: the stand-in list is empty
    real = os.path.join(BIN, "fasth3-boxes-withdrawn.txt")
    boxes = [line.strip() for line in open(real) if line.startswith("yyz2-")]
    assert len(boxes) == 10 and "yyz2-d30u08" not in boxes and "yyz2-c31u02" not in boxes
    for listed in (real, str(tmp_path / "missing.txt")):  # a list that cannot be read lists every box
        monkeypatch.setenv("FASTH3_BOXES_WITHDRAWN", listed)
        for alias in boxes + ["bh-glx-803-d26u02"]:
            for mode in ([], ["--box"], ["--record"], ["--mirror", "abc123"]):
                assert pre.main(mode + [alias]) == 75, (mode, alias)
                out = capsys.readouterr().out
                assert "no checks run on %s now" % alias in out and "asked back" in out, out
    monkeypatch.setenv("FASTH3_BOXES_WITHDRAWN", real)
    assert "the owner asked the box back (message id 4245" in pre.fasth3_withdrawn.why("yyz2-b20u20")
    assert pre.main(["--box", "yyz2-d30u08"]) == 75 and "no row for d30u08" in capsys.readouterr().out  # off the list: the old checks decide
    for script in ("fasth3-checks-stage", "fasth3-checks-seed-mirror"):  # they ask the pre command before they send anything
        r = subprocess.run([os.path.join(BIN, script), "yyz2-d26u02"], capture_output=True, text=True, timeout=60)
        assert r.returncode == 75 and "the owner asked the box back" in r.stdout, r.stdout + r.stderr


def test_check_scripts_take_their_python_from_the_wrapper():"""),
])
