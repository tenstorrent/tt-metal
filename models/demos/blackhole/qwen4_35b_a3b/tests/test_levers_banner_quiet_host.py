"""D-772: levers.expected_levers must not print the scratch 'levers on' banner (it showed OUTLINE=2/TAILFUSE=1/VA=2 next to a server whose env is 1/0/0)."""
import types

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import levers


def test_expected_levers_is_silent_and_leaves_env(monkeypatch, capsys):
    def fake(B, v2=False, ring=False):
        import os

        os.environ["QWEN4_GDN_OUTLINE"] = "2"
        print("levers on (scratch)")

    monkeypatch.setattr(levers, "_model", lambda: types.SimpleNamespace(apply_lever_defaults=fake))
    monkeypatch.setenv("QWEN4_GDN_OUTLINE", "1")
    assert levers.expected_levers(4)["QWEN4_GDN_OUTLINE"] == "2"
    assert capsys.readouterr().out == ""
    import os

    assert os.environ["QWEN4_GDN_OUTLINE"] == "1"
