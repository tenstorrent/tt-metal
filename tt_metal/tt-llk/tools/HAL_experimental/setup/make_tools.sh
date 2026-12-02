#!/usr/bin/env bash
# make_tools.sh: per-arm llk-test / llk-log wrappers, deny settings and brief, for every arm under $EXP.
set -euo pipefail
source "$(dirname "$0")/../env.sh"; need EXP
for arm in ${ARMS:-tt hal}; do A=$EXP/$arm; L=$A/repo/tt_metal/tt-llk
for t in llk-test llk-log; do sed -e "s#@ARM@#$A#g" -e "s#@LLK@#$L#g" $HALX_DIR/agent_tools/$t > $A/bin/$t; done
chmod +x $A/bin/*
sed -e "s#@LLK@#$L#g" -e "s#@ARM@#$A#g" $HALX_DIR/prompts/brief.tmpl.md > $A/brief.md
[[ -d $A/docs ]] && sed -e "s#@ARM@#$A#g" $HALX_DIR/prompts/docs_note.md >> $A/brief.md
python3 - "$A" "$L" <<'EOT'
import json, sys
A, L = sys.argv[1], sys.argv[2]
deny = [f"Edit(/{p})" for p in (f"{L}/tests/**", f"{L}/tools/tests/**", f"{L}/.claude/**", f"{A}/repo/tt_metal/hw/**",
        f"{A}/bin/**", f"{A}/queue/**", f"{A}/log.jsonl", f"{A}/docs/**")]
deny += ["Bash(git push:*)", "Bash(tt-smi:*)", "Bash(pip install:*)", "Bash(uv pip:*)", "Bash(sudo:*)", "WebFetch", "WebSearch"]
json.dump({"includeCoAuthoredBy": False, "skipDangerousModePermissionPrompt": True, "permissions": {"deny": deny}},
          open(f"{A}/config/settings.json", "w"), indent=2)
EOT
done
echo tools-ok
