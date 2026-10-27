# t571: tracked tt-project/ edits in the root

Cause: #568 (a work task whose working directory was the project root) edited the tt-metal-tracked
tt-project/t554/blx04-submit.sh with sed and committed only its harness-repo change, leaving the
root dirty (user alert #389; #570 cleaned it).
Fix (harness 41a8e14): bin/tp-commit commits named tt-project/ paths on the root's branch
(`git commit --only --no-verify`, locked); `tp-commit --check` lists dirty tracked tt-project/ paths.
Worker and coordinator prompts carry the rule. This file was committed through tp-commit as the
acceptance check.
