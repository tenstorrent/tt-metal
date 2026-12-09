"""pytest plugin: run any gen_move suite with the entry_memo candidate swapped into the real op.
Usage: PYTHONPATH=<this dir>:$PYTHONPATH scripts/run_safe_pytest.sh <tests> -p memo_plugin"""
import memo_patch


def pytest_configure(config):
    memo_patch.apply()
    print(f"\nMEMO_PLUGIN applied: gen_move code = {memo_patch.G.gen_move.__code__.co_name}", flush=True)


def pytest_sessionfinish(session, exitstatus):
    print(f"\nMEMO_PLUGIN at finish: gen_move code = {memo_patch.G.gen_move.__code__.co_name}", flush=True)
