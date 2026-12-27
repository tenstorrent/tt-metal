#!/bin/bash
# host_tests.sh [pytest args]: the serving tests that need no board. The fake ttnn comes first on the path and
# tt-metal's conftest (which imports the real one) is left out, so this never opens the boards.
set -eu
M=$(cd "$(dirname "$0")/.." && pwd); CK=$(cd "$M/../../.." && pwd)
export PYTHONPATH="$M/serve/fake_ttnn:$CK:$M/serve:$M/tests${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME=${HF_HOME:-$(dirname "$CK")/hf}
cd "$M"
[ $# -gt 0 ] || set -- tests/test_chat_serving.py tests/test_adapter_host.py tests/test_sampler_ref.py tests/test_sampler_core.py tests/test_reply_property.py tests/test_constraint_grammar.py tests/test_reply_log.py  # tests/test_constrained_serving.py starts stand-in servers: 9 min, by name
exec "$CK/python_env/bin/python" -m pytest --noconftest -p no:cacheprovider -q "$@"
