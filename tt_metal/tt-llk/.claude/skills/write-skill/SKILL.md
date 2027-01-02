---
name: write-skill
description: Write, extend, clean up, or review the AI skills, agents, references and rules in tt-llk's .claude and .cursor directories, so they stay correct, short and in one place. Use when adding a skill, changing a SKILL.md or reference file, documenting a script for agents, reviewing a PR that touches .claude or .cursor, or checking skills for stale, wrong or repeated content.
user_invocable: true
---

# /write-skill — Write and Maintain LLK Skills

A wrong skill is worse than none: agents follow it without doubting it. Check each
statement, and write it in one place.

Paths and commands here are relative to the tt-llk root, `tt_metal/tt-llk/`.

## 1. Choose the place

Search `.claude/` for the topic first. If a file already covers it, extend that file, even
when the request was for a new skill, and tell the developer why. If several files mention
the topic, extend the one an agent already reads while doing that task. Otherwise:

| Content | Place |
|---|---|
| A workflow for one kind of task | `.claude/skills/<name>/SKILL.md` |
| Detail needed only in some runs of one skill | `.claude/skills/<name>/references/` |
| Facts several skills or agents need | `.claude/references/` |
| A rule for every LLK task | `.claude/CLAUDE.md`; keep it short, because every tt-llk session loads it |
| What the on-demand PR review (`/llk-review`) checks | `.claude/review-knowledge/`; once merged, it affects the reviews of all LLK PRs |
| Script options and exit codes | the script's `--help`; if it has none, the skill that runs it |
| An agent that has to work apart from the main session | `.claude/agents/`; only if a subagent told to read a skill is not enough, because a hand-off loses context |
| A script or tool a skill runs | the skill's `scripts/`, or `.claude/scripts/` and `.claude/tools/` when shared |
| Explanations for people | `docs/`, or a `README.md` next to the skill for using its script by hand |

Write only what an agent would get wrong, or have to search for, without the text.

## 2. Write it

- **Frontmatter:** `name` (the same as the directory) and `description`. Developers can call
  any skill as `/<name>`; the `user_invocable: true` line in most skills is not needed for it.
- **Description:** an agent sees only this when it decides whether to load the skill. Say what the skill does, then
  "Use when ..." with the words a developer would type. If a neighbouring skill could be
  confused with it, say which cases belong there.
- **Body:** the steps in order, the commands, and what to do when a step fails. Give the
  reason for a rule that looks arbitrary.
- **One owner per fact.** Everywhere else, point to the owner. Repeat only a one-line warning
  whose absence could do damage.
- **References:** link a Markdown file in this repository as `[text](relative/path.md)`,
  relative to the file you are writing, and name the section in the text: see
  "Reconfig Escape" in [common-errors.md](../../references/common-errors.md). Write source
  files, scripts and directories in backticks, with the path from the tt-llk or repository
  root. The checker in step 5 finds both when they are dead; a bare file name it cannot check.
- **Name the architectures** a statement holds for, unless you checked it on Wormhole,
  Blackhole and Quasar. Constants, file names and test layout often differ.
- **Scripts are the truth.** Do not describe what a script prints, returns or resets
  without reading its code.

Avoid what goes stale without anyone noticing:

| Instead of | Write |
|---|---|
| Line numbers | the function or section name |
| Counts ("766 variants", "three modules") | the command that counts them |
| Full parametrized test IDs | a shortened form, `test_x.py::test_x[...-dest_sync:Full-...]` |
| "Not supported on Quasar yet" | the command or file that shows whether it is supported |
| History ("was renamed from", "we first tried") | the current state only |
| A measured number alone | the number, architecture, build mode and PR it came from |

## 3. Check every statement

Check against the current code, not memory or another skill:

- Files, functions, macros, constants: search for each one, per architecture named. Use
  `git grep <name> -- :/` to search the whole repository: a plain `git grep` here covers only
  tt-llk, and most SFPU kernels are in `tt_metal/hw/ckernels/`.
- Commands and options: read the script's argument handling first, because some scripts
  have no `--help` and start their work on any argument. Then run the command if it needs no
  card or simulator.
- CI behaviour: read the workflow file.
- Hardware behaviour: use `arch-lookup`.

If you cannot check a statement (no hardware, no access, no environment), leave it out. If
the skill does not work without it, mark it as unconfirmed in the text. Tell the developer
either way.

When a doc and the code disagree and it is not clear which is intended, or two rules
contradict each other, ask. If nobody can answer, leave the text and report the conflict.

## 4. Wire it up (new, renamed or deleted files)

1. Add a row to the skill table in `.claude/CLAUDE.md`. The exception is a new race or
   hazard audit that `race-audit-all` runs: list it in that skill instead.
2. For Cursor, add a short adapter in `.cursor/rules/` only if it needs its own
   triggers. It holds the frontmatter, the triggers and "Read
   `.claude/...` and follow it". Never copy content or scripts into `.cursor/`.
3. When you rename or delete a file, search for its name with `git grep <name> -- :/`.
   Workflows and `docs/` refer to some of these files.

## 5. Verify

```bash
python3 .claude/skills/write-skill/scripts/check_skills.py
```

The pre-commit hook `llk-skills-check` runs it when a file in `.claude/` or `.cursor/` changes.
Deleting or renaming a file elsewhere does not trigger the hook, so run it yourself then.

It finds dead links, unlisted skills, and dead file paths in `backticks` that start with a
known directory such as `tests/` or `tt_metal/`. It does not check code blocks, section names
or whether a statement is true: that is step 3.

For a new skill or a changed workflow, also give a fresh subagent a realistic request and
only the skill. Where it guesses or takes a wrong turn, fix the skill. Keep it off hardware
unless the user agreed.

## Changing an existing skill

- When someone reports an error, find the code that produces the behaviour, and look for
  other code paths that bypass it: the statement may be right for one and wrong for another.
  Then confirm, narrow or reject the report.
- Search for other copies of the statement you are correcting, and fix or remove them all.
- Delete obsolete text. Do not add a correction next to it.
- `.claude/review-knowledge/learnings.md` is the exception: add a new entry at the end and
  mark the old one as superseded.
- When a script's behaviour changes, update the text that describes it in the same PR.
  Keep unrelated text cleanups out of that PR.
