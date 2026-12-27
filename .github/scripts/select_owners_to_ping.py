#!/usr/bin/env python3
"""Select which CodeOwners to ping for a pending PR review.

Extracted from the inline `Select owners for notification` step of
`.github/workflows/codeowners-group-analysis.yaml`. Which rules are pending, and
which owners are eligible for them, is unchanged from the original bash. Only the
final pick within a rule differs: the two slots used to be filled at random and
are now filled by availability, so a review request lands on someone who can act
on it today.

Inputs (environment variables):
  TEAM_MEMBERS        Contents of ${RUNNER_TEMP}/team_members.txt, i.e. a
                      '|'-separated list of "@org/team:member1,member2,..."
                      entries. A team's members value may instead be one of the
                      sentinel error strings (insufficient-permissions,
                      team-not-found, unauthorized, api-error, no-members), in
                      which case that team contributes no members.
  TEAMS               '§'-separated list of "@org/team:file1,file2,..." entries
                      (from the analyze-codeowners job).
  INDIVIDUALS         '§'-separated list of
                      "pattern:owner1|team1,owner2|team2,...:file1,file2,..."
                      entries (from the analyze-codeowners job).
  APPROVED_REVIEWERS  Newline- or comma-separated logins that already approved.
  MOREH_TEAM_MEMBERS  thirdparty-moreh team members (excluded from pinging).
  PR_AUTHOR_LOGIN     PR author login (excluded from pinging).
  GITHUB_OUTPUT       Path to the step output file (GitHub Actions).

Optional inputs, used to rank candidates by availability. Each one is a pure
improvement: with none of them set the selection still works, it just treats
every candidate as equally reachable and the pick is random, as it was
before.

  SLACK_USERS_FILE    Path to the `users.list` dump the notify job already
                      writes (${RUNNER_TEMP}/slack_users.json). Supplies each
                      member's timezone offset and status, i.e. working hours
                      and out-of-office.
  SLACK_BOT_TOKEN     Slack bot token, used only for `users.getPresence` to
                      break ties within an availability tier.
  GITHUB_TOKEN        Used to resolve a login's full name when it does not match
                      a Slack handle directly, mirroring the workflow's own
                      lookup so the tier is computed for the person who will
                      actually be mentioned.

  ADMIN_REPORT_FILE   Where to write the CODEOWNERS-admin report (see below).
                      Without it the report is only logged.

Outputs (appended to $GITHUB_OUTPUT):
  selected-owners        comma-separated, sorted+deduped individual logins
  selected-slack-groups  comma-separated Slack group IDs
  no-owners-available    "true" iff both of the above are empty
  admin-report           "true" iff ADMIN_REPORT_FILE holds a report

The admin report is Slack mrkdwn for the CODEOWNERS maintainers, posted as a
thread reply to the ping. It lists every file in the PR whose CODEOWNERS entry
names someone whose Slack account is deactivated (they have usually left, so the
entry needs updating), and every pending file nobody could be pinged for.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

# --- team -> Slack group mapping (ID + handle) --------------------------------
# Kept identical to the original workflow's get_slack_group_id / _handle.
SLACK_GROUPS: dict[str, tuple[str, str]] = {
    "@tenstorrent/metalium-developers-infra": (
        "S0985AN7TC5",
        "metalium-developers-infra",
    ),
    "@tenstorrent/metalium-developers-ttnn-core": (
        "S0988UJEW8K",
        "metalium-developers-ttnn-core",
    ),
    "@tenstorrent/metalium-ttnn-core-team": (
        "S0988UJEW8K",
        "metalium-developers-ttnn-core",
    ),
    "@tenstorrent/metalium-developers-convolutions": (
        "S09DNR6NAG4",
        "metalium-developers-convolutions",
    ),
    "@tenstorrent/metalium-developers-ops-data-movement": (
        "S09QQRK1CF8",
        "metalium-developers-ops-data-movement",
    ),
    "@tenstorrent/metalium-developers-eltwise": (
        "S0ABKSS1D3R",
        "metalium-developers-eltwise",
    ),
}

TEAM_MEMBER_ERROR_SENTINELS = {
    "insufficient-permissions",
    "team-not-found",
    "unauthorized",
    "api-error",
    "no-members",
}

BYPASS_TEAM = "@tenstorrent/codeowner-bypass"
API_OWNERS_TEAM = "@tenstorrent/metalium-api-owners"
API_REQUIRED_REVIEWER = "akerteszTT"

# --- availability ladder ------------------------------------------------------
# Owners of a pending rule are ranked before the two ping slots are filled, so a
# review request lands on someone who can act on it today. Out-of-office is the
# only tier that is skipped rather than deprioritised, and even that is undone
# when skipping would leave the rule with nobody: an unanswered ping still beats
# no ping. A deactivated account is different: nobody reads that ping, so it is
# never picked, and the rule is reported as having no live owner instead.
TIER_WORKING = 0  # inside local working hours, no out-of-office status
TIER_REACHABLE = 1  # no out-of-office status, but outside working hours
TIER_OOO = 2  # marked out of office
TIER_DEACTIVATED = 3  # Slack account deactivated; never pinged

WORK_START_HOUR = 9
WORK_END_HOUR = 18  # exclusive, so 09:00-17:59 local

OOO_EMOJI = {
    ":palm_tree:",
    ":ooo:",
    ":airplane:",
    ":no_entry:",
    ":face_with_thermometer:",
    ":hospital:",
}
OOO_TEXT = re.compile(
    r"\b(ooo|out of office|off today|pto|vacation|holiday|on leave|annual leave|sick|parental)\b",
    re.IGNORECASE,
)

# Logins whose Slack profile the workflow's fuzzy matcher cannot find. Kept in
# sync with the `find_slack_user_id` case list in
# `.github/workflows/codeowners-group-analysis.yaml` so that the tier is computed
# for the same person the ping step goes on to mention.
SLACK_ID_OVERRIDES: dict[str, str] = {
    "mradosavljevicTT": "U0837MYG788",
    "nsextonTT": "U08TVGQGGAE",
    "ncvetkovicTT": "U07AUABTEP6",
    "jvegaTT": "U07M7QZ0BQA",
    "jyuanTT": "U0A1JMYFVNV",
    "blozano-tt": "U07J3K6KS1K",
}

# users.getPresence is rate limited and only ever breaks a tie, so cap the calls
# and treat anyone past the cap as away rather than slowing the job down.
PRESENCE_LOOKUP_LIMIT = 40


def log(msg: str) -> None:
    print(msg, flush=True)


def slack_group_id(team: str) -> str:
    entry = SLACK_GROUPS.get(team)
    return entry[0] if entry else ""


def split_nonempty(value: str, sep: str) -> list[str]:
    return [p for p in value.split(sep) if p != ""]


def sorted_files_key(files_csv: str) -> str:
    """Reproduce: tr ',' '\\n' | sort | tr '\\n' ',' | sed 's/,$//'."""
    parts = [f for f in files_csv.split(",") if f != ""]
    return ",".join(sorted(parts))


def approved(login: str, approved_reviewers: str) -> bool:
    """Substring match, matching the original `grep -q "$member"`."""
    return login != "" and login in approved_reviewers


def approved_exact(login: str, approved_reviewers: str) -> bool:
    """Exact match, matching the original per-file `... | tr ',' '\\n' | grep -qx`."""
    if login == "":
        return False
    return login in approved_reviewers.replace(",", "\n").split("\n")


# --------------------------------------------------------------------------- #
# Availability
# --------------------------------------------------------------------------- #
def is_ooo(user: dict, now_utc: int) -> bool:
    """Whether a Slack profile is flagged out of office right now."""
    profile = user.get("profile") or {}
    expiry = profile.get("status_expiration") or 0
    if expiry and expiry <= now_utc:
        return False  # an expired status Slack has not cleared yet
    if (profile.get("status_emoji") or "") in OOO_EMOJI:
        return True
    return bool(OOO_TEXT.search(profile.get("status_text") or ""))


def local_time(user: dict, now_utc: int) -> tuple[int, int]:
    """(hour, weekday) where the member is, Monday = 0.

    Slack reports `tz_offset` as the member's *current* offset from UTC, DST
    already applied, so this needs no timezone database.
    """
    moment = datetime.fromtimestamp(now_utc + int(user.get("tz_offset") or 0), tz=timezone.utc)
    return moment.hour, moment.weekday()


def availability_tier(user: dict | None, now_utc: int) -> int:
    """Rank a candidate for pinging. Lower is better."""
    if user is None:
        # No Slack match. We cannot tell what their day looks like, so treat them
        # as reachable rather than penalising them into the out-of-office tier.
        return TIER_REACHABLE
    if user.get("deleted"):
        return TIER_DEACTIVATED
    if is_ooo(user, now_utc):
        return TIER_OOO
    hour, weekday = local_time(user, now_utc)
    if weekday < 5 and WORK_START_HOUR <= hour < WORK_END_HOUR:
        return TIER_WORKING
    return TIER_REACHABLE


def _name_fields(user: dict) -> list[str]:
    profile = user.get("profile") or {}
    return [
        user.get("real_name") or "",
        profile.get("real_name") or "",
        profile.get("display_name") or "",
    ]


class SlackDirectory:
    """Resolve a GitHub login to the Slack profile the ping step will mention.

    The match order mirrors `find_slack_user_id` in
    `.github/workflows/codeowners-group-analysis.yaml`: hardcoded overrides, then
    the GitHub full name, then the login, then a word-by-word match accepted only
    when exactly one user matches. Matching the workflow matters — ranking a
    candidate by someone else's timezone would be worse than not ranking at all.

    Every failure path returns None, which `availability_tier` treats as merely
    reachable, so a missing token or an unreachable API degrades the ordering
    instead of breaking the selection.
    """

    def __init__(self, users: list[dict], github_token: str = "", slack_token: str = "") -> None:
        self.users = users
        self.github_token = github_token
        self.slack_token = slack_token
        self.by_id = {u.get("id"): u for u in users if u.get("id")}
        self._user_cache: dict[str, dict | None] = {}
        self._full_names: dict[str, str] = {}
        self._presence: dict[str, bool] = {}
        self._presence_calls = 0

    @classmethod
    def from_env(cls) -> "SlackDirectory":
        users: list[dict] = []
        path = os.environ.get("SLACK_USERS_FILE", "")
        if path and os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    loaded = json.load(fh)
                if isinstance(loaded, list):
                    users = [u for u in loaded if isinstance(u, dict)]
                log(f"DEBUG select-owners: loaded {len(users)} Slack users for availability ranking")
            except (OSError, ValueError) as exc:
                log(f"WARNING select-owners: could not read {path} ({exc}); picking at random")
        else:
            log("DEBUG select-owners: no Slack user list; picking at random")
        return cls(
            users,
            github_token=os.environ.get("GITHUB_TOKEN", ""),
            slack_token=os.environ.get("SLACK_BOT_TOKEN", ""),
        )

    def seed_full_name(self, login: str, name: str) -> None:
        self._full_names.setdefault(login, name)

    # -- GitHub full name (the workflow's first matching key) ------------------
    def full_name(self, login: str) -> str:
        if login in self._full_names:
            return self._full_names[login]
        name = ""
        if self.github_token:
            request = urllib.request.Request(f"https://api.github.com/users/{login}")
            request.add_header("Authorization", f"Bearer {self.github_token}")
            request.add_header("Accept", "application/vnd.github+json")
            request.add_header("User-Agent", "tt-metal-codeowners-ping")
            try:
                with urllib.request.urlopen(request, timeout=15) as response:
                    name = (json.load(response).get("name") or "").strip()
            except (urllib.error.URLError, ValueError, TimeoutError) as exc:
                log(f"DEBUG select-owners: no GitHub profile for {login} ({exc})")
        self._full_names[login] = name
        return name

    def _match(self, login: str) -> dict | None:
        """Match against live accounts first, deactivated ones only as a fallback.

        `users.list` keeps deactivated accounts, and a leaver can share a name
        with a current colleague. Searching live accounts first stops the
        leaver shadowing the colleague; searching deactivated ones afterwards
        still lets a CODEOWNERS entry for someone who left be recognised as
        such instead of looking like a login with no Slack match.
        """
        override = SLACK_ID_OVERRIDES.get(login)
        if override:
            return self.by_id.get(override)
        live = [u for u in self.users if not u.get("deleted")]
        gone = [u for u in self.users if u.get("deleted")]
        # Exact matches in both pools come before any word-by-word guess: a leaver with an exact deactivated
        # profile must not resolve to a live colleague who merely shares a first name. A deactivated account is
        # only ever matched exactly, so a shared first name never marks a current owner as a leaver.
        return (
            self._match_in(login, live, fuzzy=False)
            or self._match_in(login, gone, fuzzy=False)
            or self._match_in(login, live, fuzzy=True)
        )

    def _match_in(self, login: str, users: list[dict], fuzzy: bool) -> dict | None:
        # Step order and exact-case comparisons are copied from the workflow. It
        # is tempting to try the login first and skip the GitHub call, but a
        # display_name that happens to equal someone else's login would then
        # resolve to a different person here than in the ping itself.
        if not users:
            return None
        # As in the workflow, a GitHub account with no full name is matched by its login instead.
        full_name = self.full_name(login) or login
        if fuzzy:
            return self._match_words(full_name, users)
        if full_name:
            for user in users:
                profile = user.get("profile") or {}
                if full_name in (user.get("real_name") or "", profile.get("real_name") or ""):
                    return user
            for user in users:
                if ((user.get("profile") or {}).get("display_name") or "") == full_name:
                    return user

        for user in users:
            profile = user.get("profile") or {}
            if login in (user.get("name") or "", profile.get("display_name") or ""):
                return user
        return None

    @staticmethod
    def _match_words(full_name: str, users: list[dict]) -> dict | None:
        # Word-by-word, and only when a word identifies exactly one person. A
        # surname shared by two colleagues has to fall through rather than guess.
        for word in full_name.split():
            if len(word) < 3:
                continue
            needle = word.lower()
            hits = [u for u in users if any(needle in field.lower() for field in _name_fields(u))]
            if len(hits) == 1:
                return hits[0]
        return None

    def user(self, login: str) -> dict | None:
        if login not in self._user_cache:
            self._user_cache[login] = self._match(login)
        return self._user_cache[login]

    def tier(self, login: str, now_utc: int) -> int:
        return availability_tier(self.user(login), now_utc)

    def deactivated(self, login: str) -> bool:
        return bool((self.user(login) or {}).get("deleted"))

    def active(self, login: str) -> bool:
        """Slack presence, used only to order people within a tier.

        Never a filter: `away` means no recent keyboard input, so letting it
        exclude anyone would risk a PR that pings nobody because a screensaver
        came on.
        """
        if login in self._presence:
            return self._presence[login]
        result = False
        user = self.user(login)
        if user and self.slack_token and self._presence_calls < PRESENCE_LOOKUP_LIMIT:
            self._presence_calls += 1
            request = urllib.request.Request(f"https://slack.com/api/users.getPresence?user={user.get('id')}")
            request.add_header("Authorization", f"Bearer {self.slack_token}")
            try:
                with urllib.request.urlopen(request, timeout=15) as response:
                    payload = json.load(response)
                result = bool(payload.get("ok")) and payload.get("presence") == "active"
            except (urllib.error.URLError, ValueError, TimeoutError) as exc:
                log(f"DEBUG select-owners: presence lookup failed for {login} ({exc})")
        self._presence[login] = result
        return result


class Selector:
    def __init__(self) -> None:
        # TEAM_MEMBERS may be passed inline or via a file path (the original
        # step read ${RUNNER_TEMP}/team_members.txt). Prefer the file when set.
        members_file = os.environ.get("TEAM_MEMBERS_FILE", "")
        if members_file and os.path.isfile(members_file):
            with open(members_file, encoding="utf-8") as fh:
                self.team_members_raw = fh.read().strip()
        else:
            self.team_members_raw = os.environ.get("TEAM_MEMBERS", "")
        self.teams = os.environ.get("TEAMS", "")
        self.individuals = os.environ.get("INDIVIDUALS", "")
        self.approved_reviewers = os.environ.get("APPROVED_REVIEWERS", "")
        self.moreh_members = os.environ.get("MOREH_TEAM_MEMBERS", "")
        self.pr_author = os.environ.get("PR_AUTHOR_LOGIN", "")

        # Availability data is optional: without it every candidate ranks the
        # same and the pick stays random.
        self.now_utc = int(datetime.now(tz=timezone.utc).timestamp())
        self.directory = SlackDirectory.from_env()

        # For the admin report: file -> deactivated logins named on its
        # CODEOWNERS entry, and (owners label, files) for pending rules that
        # ended up with nobody to ping.
        self.stale: dict[str, set[str]] = {}
        self.orphans: list[tuple[str, list[str]]] = []

        # Parse "team:members" file once into a lookup (first entry wins, as the
        # original `grep "^$team:" | head -1` did).
        self._team_to_members: dict[str, str] = {}
        for entry in split_nonempty(self.team_members_raw, "|"):
            team, _, members = entry.partition(":")
            if team and team not in self._team_to_members:
                self._team_to_members[team] = members
        self.seed_full_names()

    def seed_full_names(self) -> None:
        """Take the owners' GitHub names from INDIVIDUALS, which has them as login|name, to save the lookups.

        find-teams falls back to the login when it has no name; those are still looked up.
        """
        for pattern_group in split_nonempty(self.individuals, "§"):
            head = pattern_group.rpartition(":")[0]
            for pair in head.partition(":")[2].split(","):
                login, _, name = pair.partition("|")
                name = name.strip()
                if login and name and name != login:
                    self.directory.seed_full_name(login, name)

    # -- exclusion predicates (identical semantics to the bash helpers) --------
    def is_moreh_member(self, username: str) -> bool:
        return bool(self.moreh_members) and username in self.moreh_members

    def is_pr_author(self, username: str) -> bool:
        return username == self.pr_author

    def team_owners(self, team: str) -> list[str]:
        """Return usable members for a team, or [] for missing/sentinel."""
        members = self._team_to_members.get(team)
        if members is None or members in TEAM_MEMBER_ERROR_SENTINELS:
            return []
        return [m for m in members.split(",") if m != ""]

    # -- STEP 1: file-set -> combined members / teams --------------------------
    def build_file_maps(self):
        files_to_members: dict[str, str] = {}
        files_to_teams: dict[str, str] = {}

        for team_entry in split_nonempty(self.teams, "§"):
            team = team_entry.split(":", 1)[0]
            if not team or team == BYPASS_TEAM:
                continue
            team_files = team_entry.split(":", 1)[1] if ":" in team_entry else ""
            key = sorted_files_key(team_files)

            if files_to_teams.get(key):
                files_to_teams[key] += f"|{team}"
            else:
                files_to_teams[key] = team

            owners = self.team_owners(team)
            if owners:
                joined = ",".join(owners)
                if files_to_members.get(key):
                    files_to_members[key] += f",{joined}"
                else:
                    files_to_members[key] = joined

        for pattern_group in split_nonempty(self.individuals, "§"):
            # Format: pattern:owner1|team1,owner2|team2,...:files
            # `files` is the last colon field; `owners` is everything between
            # the first and last colon (matching the rev/cut logic).
            head, _, files = pattern_group.rpartition(":")
            owners = head.split(":", 1)[1] if ":" in head else ""
            key = sorted_files_key(files)

            usernames = [pair.split("|", 1)[0] for pair in owners.split(",") if pair != ""]
            joined = ",".join(usernames)
            if joined:
                if files_to_members.get(key):
                    files_to_members[key] += f",{joined}"
                else:
                    files_to_members[key] = joined

        return files_to_members, files_to_teams

    # -- STEP 2: combined approval per file set --------------------------------
    def compute_approval(self, files_to_members: dict[str, str]) -> dict[str, bool]:
        def has_overlap(a: str, b: str) -> bool:
            if not a or not b:
                return False
            return bool(set(a.split(",")) & set(b.split(",")))

        result: dict[str, bool] = {}
        for key, combined in files_to_members.items():
            has_approval = any(approved(m, self.approved_reviewers) for m in combined.split(",") if m)
            if has_approval:
                log(f"DEBUG select-owners: Files [{key}] approved (combined)")
            else:
                for other_key, other_members in files_to_members.items():
                    if other_key == key or not has_overlap(key, other_key):
                        continue
                    if any(approved(m, self.approved_reviewers) for m in other_members.split(",") if m):
                        has_approval = True
                        log(f"DEBUG select-owners: Files [{key}] approved via " f"overlapping set [{other_key}]")
                        break
            result[key] = has_approval
        return result

    # -- pick up to 2 owners, most available first ------------------------------
    def pick_two(self, candidates: list[str]) -> list[str]:
        """Pick the two owners most likely to act on the request.

        Deactivated accounts are never picked. Out-of-office candidates are
        dropped next, but only if that leaves someone: a rule where everyone is
        away still gets pinged. The two slots
        are then filled in tier order rather than stopping after one in-hours
        reviewer, because asking a single person halves the chance of a reply.
        Within a tier the pick stays random, so re-running `/codeowners ping`
        reaches a fresh pair instead of nagging the two people who already did
        not reply. Slack presence only sorts a tier that has more candidates
        than remaining slots, which keeps the presence calls to the one group
        where they change the answer.
        """
        live = [c for c in candidates if self.directory.tier(c, self.now_utc) < TIER_DEACTIVATED]
        for login in candidates:
            if login not in live:
                log(f"Excluding {login} (Slack account deactivated)")
        if not live:
            return []
        pool = [c for c in live if self.directory.tier(c, self.now_utc) < TIER_OOO]
        if not pool:
            log("All candidates are marked out of office; pinging them anyway")
            pool = live

        chosen: list[str] = []
        for tier in sorted({self.directory.tier(c, self.now_utc) for c in pool}):
            need = 2 - len(chosen)
            if need <= 0:
                break
            group = [c for c in pool if self.directory.tier(c, self.now_utc) == tier]
            random.shuffle(group)
            if len(group) > need:
                # Stable sort, so the shuffle above still orders equal presence.
                group.sort(key=lambda c: 0 if self.directory.active(c) else 1)
            chosen.extend(group[:need])

        for login in chosen:
            log(f"DEBUG select-owners: {login} tier={self.directory.tier(login, self.now_utc)}")
        return chosen

    def unapproved_filtered(self, candidates: list[str]) -> list[str]:
        """Drop approved reviewers, moreh members, and the PR author."""
        out: list[str] = []
        for username in candidates:
            if username == "" or approved(username, self.approved_reviewers):
                continue
            if self.is_moreh_member(username):
                log(f"Excluding {username} (thirdparty-moreh team member)")
            elif self.is_pr_author(username):
                log(f"Excluding {username} (PR author)")
            else:
                out.append(username)
        return out

    def record_orphans(
        self,
        candidates: list[tuple[str, list[str]]],
        covered_files: set[str],
        selected: set[str],
        files_to_members: dict[str, str],
    ) -> None:
        """Report each rule that picked nobody, for the files that no pinged group, picked owner or approval covers."""

        def members_of(fname: str) -> set[str]:
            return {
                m
                for fset, members in files_to_members.items()
                if fname in fset.split(",")
                for m in members.split(",")
                if m
            }

        for label, files in candidates:
            remaining = []
            for fname in files:
                members = members_of(fname)
                if fname in covered_files or members & selected:
                    continue
                if any(approved_exact(m, self.approved_reviewers) for m in members):
                    continue
                remaining.append(fname)
            if remaining:
                self.orphans.append((label, remaining))

    # -- STEP 3: selection -----------------------------------------------------
    def select(self):
        files_to_members, _ = self.build_file_maps()
        files_has_approval = self.compute_approval(files_to_members)

        selected_owners: list[str] = []
        selected_slack_groups: list[str] = []
        # Files someone pinged here already covers (a Slack group or a picked owner), and the rules that picked
        # nobody. A rule is reported as an orphan only for files nothing else covers, decided after both loops.
        covered_files: set[str] = set()
        orphan_candidates: list[tuple[str, list[str]]] = []

        # Teams
        for team_entry in split_nonempty(self.teams, "§"):
            team = team_entry.split(":", 1)[0]
            if not team or team == BYPASS_TEAM:
                continue
            team_files = team_entry.split(":", 1)[1] if ":" in team_entry else ""

            # Skip team only if every file it owns is covered by an approval.
            all_files_approved = True
            for tfile in (f for f in team_files.split(",") if f):
                file_approved = False
                for fset, members in files_to_members.items():
                    if tfile in fset.split(","):
                        if any(approved_exact(m, self.approved_reviewers) for m in members.split(",") if m):
                            file_approved = True
                            break
                if not file_approved:
                    all_files_approved = False
                    break
            if team_files and all_files_approved:
                log(f"Team {team}: all files have an approved owner, skipping")
                continue

            gid = slack_group_id(team)
            if gid:
                selected_slack_groups.append(gid)
                covered_files.update(f for f in team_files.split(",") if f)
                log(f"Added pending Slack group: {team} -> {gid}")
                continue

            # No Slack group -> individual selection from team members.
            log(f"Team {team} has no Slack group, using individual selection")
            unapproved = self.unapproved_filtered(self.team_owners(team))
            picked_before = len(selected_owners)

            # metalium-api-owners: always include akerteszTT for tt_metal/api/ files.
            if team == API_OWNERS_TEAM:
                files_under_api = any(f.lstrip("./").startswith("tt_metal/api/") for f in team_files.split(",") if f)
                if files_under_api and API_REQUIRED_REVIEWER in unapproved:
                    unapproved = [u for u in unapproved if u != API_REQUIRED_REVIEWER]
                    # pick_two skips deactivated accounts; the required reviewer must not bypass that.
                    if self.directory.deactivated(API_REQUIRED_REVIEWER):
                        log(f"Not adding {API_REQUIRED_REVIEWER} as required reviewer (Slack account deactivated)")
                    else:
                        selected_owners.append(API_REQUIRED_REVIEWER)
                        log(f"Added {API_REQUIRED_REVIEWER} as required reviewer (tt_metal/api/)")

            selected_owners.extend(self.pick_two(unapproved))
            if len(selected_owners) == picked_before:
                orphan_candidates.append((f"`{team}`", [f for f in team_files.split(",") if f]))
            else:
                covered_files.update(f for f in team_files.split(",") if f)

        # Individual patterns
        for pattern_group in split_nonempty(self.individuals, "§"):
            head, _, files = pattern_group.rpartition(":")
            pattern = head.split(":", 1)[0] if ":" in head else head
            owners = head.split(":", 1)[1] if ":" in head else ""
            key = sorted_files_key(files)

            # Checked before the approval skip: a CODEOWNERS entry naming a
            # leaver is worth fixing even when someone else already approved.
            for login in dict.fromkeys(pair.split("|", 1)[0] for pair in owners.split(",")):
                if login and self.directory.deactivated(login):
                    for fname in (f for f in files.split(",") if f):
                        self.stale.setdefault(fname, set()).add(login)

            usernames = [pair.split("|", 1)[0] for pair in owners.split(",") if pair != ""]
            file_list = [f for f in files.split(",") if f]
            label = ", ".join(f"`{u}`" for u in dict.fromkeys(usernames) if u) or "none"
            if files_has_approval.get(key):
                log(f"Pattern {pattern} already approved (combined), skipping")
                # An approval of an overlapping rule may cover only some of these files; record_orphans keeps the rest.
                orphan_candidates.append((label, file_list))
                continue

            picked = self.pick_two(self.unapproved_filtered(usernames))
            selected_owners.extend(picked)
            if picked:
                covered_files.update(file_list)
            else:
                orphan_candidates.append((label, file_list))

        # Sort + dedupe individual owners (parity with sort | uniq).
        final_owners = sorted(set(o for o in selected_owners if o))
        self.record_orphans(orphan_candidates, covered_files, set(final_owners), files_to_members)
        final_groups = [g for g in selected_slack_groups if g]
        no_owners = not final_owners and not final_groups

        return final_owners, final_groups, no_owners


def render_admin_report(stale: dict[str, set[str]], orphans: list[tuple[str, list[str]]]) -> str:
    """Slack mrkdwn listing what the ping could not fix, or "" when nothing.

    Every affected file is listed in full, so the whole thing can be handled
    from one message.
    """
    lines: list[str] = []
    if stale:
        handles = sorted({login for logins in stale.values() for login in logins})
        named = ", ".join(f"`{h}`" for h in handles)
        who = (
            f"Deactivated Slack account {named} is a codeowner"
            if len(handles) == 1
            else f"Deactivated Slack accounts {named} are codeowners"
        )
        lines.append(f"{who} for these files, please update CODEOWNERS:")
        for path in sorted(stale):
            suffix = "" if len(handles) == 1 else " (" + ", ".join(f"`{h}`" for h in sorted(stale[path])) + ")"
            lines.append(f"• `{path}`{suffix}")
    if orphans:
        if lines:
            lines.append("")
        lines.append("Nobody could be pinged for these pending files, please find them a reviewer:")
        seen: set[str] = set()
        for label, files in orphans:
            for path in files:
                if path not in seen:
                    seen.add(path)
                    lines.append(f"• `{path}` (owners: {label})")
    return "\n".join(lines)


def write_admin_report(report: str) -> bool:
    if report:
        log("Admin report:\n" + report)
    path = os.environ.get("ADMIN_REPORT_FILE", "")
    if not path:
        return False
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(report)
    return bool(report)


def write_output(owners: list[str], groups: list[str], no_owners: bool, admin_report: bool = False) -> None:
    selected_owners = ",".join(owners)
    selected_groups = ",".join(groups)
    log(f"DEBUG: Final SELECTED_OWNERS='{selected_owners}'")
    log(f"DEBUG: Final SELECTED_SLACK_GROUPS='{selected_groups}'")
    log(f"DEBUG: NO_OWNERS_AVAILABLE='{'true' if no_owners else ''}'")

    out_path = os.environ.get("GITHUB_OUTPUT")
    if not out_path:
        log("GITHUB_OUTPUT not set; printing outputs to stdout")
        out = sys.stdout
        close = False
    else:
        out = open(out_path, "a", encoding="utf-8")
        close = True
    try:
        out.write(f"selected-owners={selected_owners}\n")
        out.write(f"selected-slack-groups={selected_groups}\n")
        out.write(f"no-owners-available={'true' if no_owners else ''}\n")
        out.write(f"admin-report={'true' if admin_report else ''}\n")
    finally:
        if close:
            out.close()


def main() -> int:
    selector = Selector()
    owners, groups, no_owners = selector.select()
    has_report = write_admin_report(render_admin_report(selector.stale, selector.orphans))
    write_output(owners, groups, no_owners, has_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
