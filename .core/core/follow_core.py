#!/usr/bin/env python3.10
"""core.follow_core: what a newer core main gives a project in flight, and the person's standing
decision to follow it.

A project carries a frozen copy of the core (.core/ and core.lock). A core fix reaches a project in
flight only through a re-pin, which is the person's. This module tells the agent at a SAFE POINT
(session start, level start; never inside a gate or a GPU series) that the core moved on:

  check  --project P   fetch the core's main, compare it with the pin, print ONE line: what main
                       gives this project, by the tags of contracts/core_changes.jsonl. Silent,
                       exit 0, when the pin is main. Exit 1: main is ahead, with what to do next;
                       exit 2: the remote cannot be read, or the pin is not on its main.
  stage  --project P   a project that is NOT frozen: the agent stages main as the project's new pin
                       (core.init_project repin, run from main), then prints the person's approve-repin.
                       A frozen project it refuses (the owner's decision (a), r346): there a staged pin
                       stops every gate until the re-freeze, so without the standing decision the agent
                       goes on with the gates on its current pin, and check prints the person's one
                       command, repin-and-refreeze --stage, which stages main from their own checkout.
  decide --project P (--follow URL | --stop) --decided-by NAME --rationale TEXT
                       the person's standing decision follow_core_main (reserved): under it the
                       agent re-pins the project itself, to the core's main from URL only.
  repin  --project P   the agent, under that decision: fetch main from the decision's remote,
                       check that the re-freeze needs no review, then run main's own
                       core.init_project repin and repin-and-refreeze (no GPU series: that stays
                       the person's), recorded "under standing decision <at>".

The owner's rule (c): the standing decision is honoured only on a host with no trust root where
the agent runs as the person's uid. There the agent could append an unsigned decision itself
(core.trusted_core BY_HOST), so a re-pin it makes under the person's recorded word costs nothing a
signature would have protected. On a trust-root host, or with the agent as its own OS user, the
person's command stays as before: decide and repin refuse there.

The remote: the standing decision's (bound in its answer), else core.lock's `remote` (written at
the pin from the core checkout's origin, without any user or token), else DEFAULT_REMOTE. Only the
decision's remote is ever re-pinned to; no ref, commit or remote is taken from the agent.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

CORE_ROOT = Path(__file__).resolve().parents[1]
PROG = "core.follow_core"
QUESTION = "follow_core_main"
# The rationale prefix of every decision line a re-pin under the standing decision writes
# (change_pinned_core and refreeze_reference): the attention budget counts those lines 0, and the
# follow_core_main line that allowed them once.
STANDING_MARK = "under standing decision"
CHANGELOG = "contracts/core_changes.jsonl"
TAGS = ("removes-person-stops", "changes-judgement", "security", "contract")
ENTRY_KEYS = frozenset({"commit", "tags", "line", "marker"})
DEFAULT_REMOTE = "https://github.dxc.com/mkashirnyy/amd-enablement-core.git"
MAIN = "refs/heads/main"
FETCHED = "refs/remotes/origin/main"
FETCH_TIMEOUT = 180
GIT_TIMEOUT = 120
LINE_MAX = 240
_COMMIT = re.compile(r"[0-9a-f]{40}")
# What a remote may be: an https, ssh or git URL, an scp-like user@host:path, or a local path
# (a mirror, or the tests' bare repository). Never a transport helper ("ext::", "fd::"): git runs
# those as commands.
_URL = re.compile(r"(?P<scheme>https|ssh|git|file)://(?:(?P<userinfo>[^@/]*)@)?(?P<rest>[^@]+)")
_SCP = re.compile(r"[A-Za-z0-9._-]+@[A-Za-z0-9.-]+:[^:]+")
ALLOWED_PROTOCOLS = "file:git:https:ssh"

EXIT_OK, EXIT_BEHIND, EXIT_REFUSED = 0, 1, 2


class FollowError(RuntimeError):
    """The check or the re-pin cannot go on; the message says why (exit 2)."""


# -- remotes ------------------------------------------------------------------------------------

def public_remote(url: str | None) -> str | None:
    """`url` with any user:token@ taken out of a URL's authority (core.lock and the decision log
    are committed), whatever its scheme; an scp-like user@host:path keeps its user, which is no
    secret. None for an empty or unprintable one, and for one that still holds an '@' past its
    authority, so a token that holds '/' is never recorded."""
    if not isinstance(url, str):
        return None
    url = url.strip()
    if not url or not url.isprintable() or any(c.isspace() for c in url):
        return None
    if "://" not in url:
        return url
    # Any scheme, in any case: the authority ends at the first '/', a user or token ends at its
    # last '@'. Whatever still holds an '@' after that (a token holding '/' or '@') is not
    # recorded at all.
    scheme, rest = url.split("://", 1)
    authority, sep, path = rest.partition("/")
    host = authority.rpartition("@")[2]
    if not scheme or "@" in path or (authority and not host):
        return None
    return f"{scheme}://{host}{sep}{path}"


def remote_problem(url: str) -> str | None:
    """Why `url` may not be the remote a standing decision names (None: it may)."""
    if not isinstance(url, str) or not url or url != url.strip() or not url.isprintable() \
            or any(c.isspace() for c in url):
        return f"{url!r} is empty or holds a space or a control character"
    if url.startswith("-"):
        return f"{url!r} starts with '-': git would read it as an option"
    if "::" in url.split("/", 1)[0] or url.split(":", 1)[0] in ("ext", "fd"):
        return f"{url!r} names a git transport helper, which runs a command: name the core's repository URL"
    m = _URL.fullmatch(url)
    if m:
        if m.group("userinfo") is not None:
            return (f"{url!r} holds a user or a token before '@': the decision log is committed, so the URL is "
                    f"written without it (your git credential helper or ssh key authenticates)")
        return None
    if _SCP.fullmatch(url) or Path(url).is_absolute():
        return None
    return f"{url!r} is neither an https, ssh, git or file URL, a user@host:path, nor an absolute path"


# -- the changelog ------------------------------------------------------------------------------

def parse_changelog(text: str) -> tuple[list[dict], list[str]]:
    """(entries, problems) of a changelog's text: one JSON object a line, with `commit` (40 hex
    digits), `tags` (a non-empty list from TAGS, each once), `line` (one printable line) and, for a
    change of the agent's contract, `marker` (a file of the pinned set the change added)."""
    from core.init_project import pinned
    entries, problems = [], []
    for n, raw in enumerate(text.splitlines(), 1):
        if not raw.strip():
            continue
        where = f"{CHANGELOG}:{n}"
        try:
            e = json.loads(raw)
        except ValueError:
            problems.append(f"{where}: not JSON")
            continue
        if not isinstance(e, dict):
            problems.append(f"{where}: not a JSON object")
            continue
        bad = []
        if set(e) - ENTRY_KEYS:
            bad.append(f"unknown keys {sorted(set(e) - ENTRY_KEYS)}")
        if not isinstance(e.get("commit"), str) or not _COMMIT.fullmatch(e["commit"]):
            bad.append("commit is not 40 lowercase hex digits")
        tags = e.get("tags")
        if not isinstance(tags, list) or not tags or any(t not in TAGS for t in tags) or len(set(tags)) != len(tags):
            bad.append(f"tags must be a non-empty list of distinct tags from {', '.join(TAGS)}")
        line = e.get("line")
        if not isinstance(line, str) or not line.strip() or not line.isprintable() or len(line) > LINE_MAX:
            bad.append(f"line must be one printable line of at most {LINE_MAX} characters")
        marker = e.get("marker")
        if "marker" in e and (not isinstance(marker, str) or not marker or marker.startswith("/")
                              or ".." in Path(marker).parts or not pinned(marker)):
            bad.append("marker must be a relative path of the pinned set")
        if bad:
            problems.append(f"{where}: {'; '.join(bad)}")
        else:
            entries.append(e)
    return entries, problems


def read_changelog(core_root: Path) -> tuple[list[dict], list[str]]:
    """The changelog of the core at `core_root` (a checkout or a pinned .core/)."""
    try:
        text = (Path(core_root) / CHANGELOG).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [], [f"{CHANGELOG} cannot be read ({type(exc).__name__})"]
    return parse_changelog(text)


# -- git in the fetched checkout ----------------------------------------------------------------

def _git(cwd: Path, *args: str, timeout: float = GIT_TIMEOUT) -> subprocess.CompletedProcess:
    from core import gitenv
    env = {**gitenv.env(), "GIT_TERMINAL_PROMPT": "0", "GIT_ALLOW_PROTOCOL": ALLOWED_PROTOCOLS}
    try:
        return subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", *args],
                              cwd=cwd, capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise FollowError(f"git {args[0]} did not answer within {timeout:.0f}s") from None
    except OSError as exc:
        raise FollowError(f"git cannot be run: {exc.strerror}") from None


def _tail(proc: subprocess.CompletedProcess) -> str:
    """git's own reason: its first fatal: or error: line, else its last line."""
    lines = [l.strip() for l in (proc.stderr or "").splitlines() if l.strip()]
    said = [l for l in lines if l.startswith(("fatal:", "error:"))]
    return (said or lines[-1:] or [f"exit {proc.returncode}"])[0]


@contextmanager
def fetched(remote: str, project: Path) -> Iterator[tuple[Path, str]]:
    """(a fresh git checkout of the core's main from `remote`, main's commit), removed afterwards.
    A new private directory every time (mkdtemp, outside the project): a mirror kept between runs
    would be a repository the agent can plant config in. Its origin is `remote`, so a core that
    re-pins from it records the remote in core.lock."""
    if remote_problem(remote):
        raise FollowError(f"the remote is refused: {remote_problem(remote)}")
    dest = Path(tempfile.mkdtemp(prefix="aec-follow-core-")).resolve()
    try:
        if dest.is_relative_to(Path(project).resolve()):
            raise FollowError(f"the temporary directory {dest} is inside the project: set TMPDIR outside it")
        for args in (("init", "-q", "--template=", "."), ("remote", "add", "origin", remote)):
            proc = _git(dest, *args)
            if proc.returncode:
                raise FollowError(f"git {args[0]} failed: {_tail(proc)}")
        proc = _git(dest, "fetch", "-q", "--no-tags", "origin", f"+{MAIN}:{FETCHED}", timeout=FETCH_TIMEOUT)
        if proc.returncode:
            raise FollowError(f"cannot fetch {MAIN} from {remote}: {_tail(proc)}")
        main = _git(dest, "rev-parse", "--verify", "-q", f"{FETCHED}^{{commit}}").stdout.strip()
        if not _COMMIT.fullmatch(main):
            raise FollowError(f"{remote} has no {MAIN}")
        proc = _git(dest, "checkout", "-q", "--detach", main)
        if proc.returncode:
            raise FollowError(f"cannot check out main {main[:12]}: {_tail(proc)}")
        yield dest, main
    finally:
        shutil.rmtree(dest, ignore_errors=True)


def _has(repo: Path, commit: str) -> bool:
    return _git(repo, "cat-file", "-e", f"{commit}^{{commit}}").returncode == 0


def _ancestor(repo: Path, older: str, newer: str) -> bool:
    proc = _git(repo, "merge-base", "--is-ancestor", older, newer)
    if proc.returncode not in (0, 1):
        raise FollowError(f"git merge-base failed: {_tail(proc)}")
    return proc.returncode == 0


def relation(repo: Path, pin: str, main: str) -> str:
    """'same', 'behind' (main descends from the pin) or 'off' (the pin is not on main)."""
    if pin == main:
        return "same"
    return "behind" if _has(repo, pin) and _ancestor(repo, pin, main) else "off"


def behind_entries(repo: Path, pin: str, main: str) -> tuple[list[dict], list[str]]:
    """The changelog entries of main whose commit the pin does not hold, in the changelog's order."""
    entries, problems = read_changelog(repo)
    out = []
    for e in entries:
        if not _has(repo, e["commit"]) or not _ancestor(repo, e["commit"], main):
            problems.append(f"{CHANGELOG}: {e['commit'][:12]} is not on main")
        elif not _ancestor(repo, e["commit"], pin):
            out.append(e)
    return out, problems


def summary(remote: str, pin: str, main: str, ahead: int, behind: list[dict]) -> str:
    """The one line."""
    head = (f"{PROG}: core main {main[:12]} from {remote} is {ahead} commit(s) ahead of this project's pin "
            f"{pin[:12]}")
    if not behind:
        return f"{head}, with no change its changelog marks for a project in flight"
    count = Counter(t for e in behind for t in e["tags"])
    tags = ", ".join(f"{t} x{count[t]}" for t in TAGS if count[t])
    items = "; ".join(f"{e['line']} [{', '.join(e['tags'])}]" for e in behind)
    return f"{head}; it gives {tags}: {items}"


# -- the project, the decision and the host -----------------------------------------------------

def pin_of(project: Path) -> str:
    from core.init_project import LOCK_FILE
    try:
        commit = json.loads((Path(project) / LOCK_FILE).read_text(encoding="utf-8"))["commit"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise FollowError(f"{LOCK_FILE} cannot be read ({type(exc).__name__})") from None
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        raise FollowError(f"{LOCK_FILE} names no commit")
    return commit


def lock_remote(project: Path) -> str | None:
    """core.lock's `remote`, only when the working file names the one HEAD's committed core.lock
    names (the pin wrote it; the agent can edit the working file): None otherwise, and for one
    that remote_problem refuses. HEAD is the agent's to commit too: a remote it commits steers
    only the fetch of check's report and of stage in a project not frozen, whose re-pin the person
    approves from their own checkout, which re-derives .core; it never reaches a command the person
    pastes (person_remote)."""
    from core import gitenv
    from core.init_project import LOCK_FILE

    def remote_of(data) -> str | None:
        try:
            got = json.loads(data).get("remote")
        except (ValueError, AttributeError, TypeError):
            return None
        return got if isinstance(got, str) and remote_problem(got) is None else None
    try:
        working = remote_of((Path(project) / LOCK_FILE).read_text(encoding="utf-8"))
        committed = gitenv.read_blob(Path(project), "HEAD", LOCK_FILE)
    except (OSError, UnicodeDecodeError, gitenv.GitError, gitenv.ObjectError):
        return None
    if working is None or committed is None:
        return None
    try:
        text = committed.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return working if remote_of(text) == working else None


def person_remote() -> str:
    """The remote the person's standing-decision command names: the origin of this core's own
    checkout (CORE_ROOT a repository of its own), else DEFAULT_REMOTE. A project's pinned core
    (.core, extracted from an archive: never a repository) always names DEFAULT_REMOTE, so a .git
    planted in it names nothing. Never the decision log's or core.lock's: both are the agent's to
    write, and the person pastes this command (security review of trunk 0ee491e, r409)."""
    from core import gitenv
    from core.init_project import LOCK_FILE
    if CORE_ROOT.name == ".core" or (CORE_ROOT.parent / LOCK_FILE).exists():
        return DEFAULT_REMOTE
    try:
        if gitenv._own_git_dir(CORE_ROOT) is not None:   # noqa: SLF001 - CORE_ROOT is its own repository
            proc = gitenv.run(CORE_ROOT, "config", "--local", "--get", "remote.origin.url")
            url = public_remote(proc.stdout) if proc.returncode == 0 else None
            if url is not None and remote_problem(url) is None:
                return url
    except (gitenv.GitError, OSError):
        pass
    return DEFAULT_REMOTE


def parse_answer(answer) -> tuple[str, str | None] | None:
    """("follow", URL), ("stop", None), or None for an answer that is neither."""
    if answer == "stop":
        return "stop", None
    if isinstance(answer, str) and answer.startswith("follow "):
        url = answer[len("follow "):]
        return ("follow", url) if remote_problem(url) is None else None
    return None


def standing_line(project: Path, e) -> bool:
    """Whether the log line `e` is a follow_core_main line that counts as the person's: the person
    decided it (never the agent's name, never a printed placeholder), its signature verifies where one
    is required, and its answer is "follow URL" or "stop". core.attention reads the log with it too."""
    from core import decisions, frozen
    from core.loop import autonomy
    if not isinstance(e, dict) or e.get("question") != QUESTION or parse_answer(e.get("answer")) is None:
        return False
    who = e.get("decided_by")
    if not frozen._is_person(who) or autonomy.placeholder_name(who) or not str(who).isprintable():
        return False
    if not isinstance(e.get("at"), str) or not e["at"].isprintable():
        return False
    return decisions.refusal(Path(project), e) is None


def under(entry: dict) -> str:
    """The rationale prefix of a re-pin the agent makes under the standing line `entry` (repin).
    core.attention counts a re-pin carrying it, by the line's own person, while that line is in force,
    as no action of the person's: the person's command was the standing decision."""
    return f"{STANDING_MARK} {entry['at']}: "


def standing(project: Path) -> tuple[dict | None, list[str]]:
    """(the latest follow_core_main line that counts as the person's (standing_line), problems of the
    log); the latest such line wins."""
    from core import decisions
    from core.loop import autonomy
    entries, problems = decisions.read_log(Path(project), autonomy.DECISION_LOG)
    latest = None
    for e in entries:
        if standing_line(project, e):
            latest = e
    return latest, problems


def in_force(project: Path) -> tuple[dict | None, str | None, str | None]:
    """(the standing line, its remote, why it is not in force) -- remote None when it is not."""
    entry, problems = standing(project)
    if problems:
        return entry, None, f"the decision log does not read clean ({problems[0]})"
    if entry is None:
        return None, None, "the person has recorded no standing decision to follow core main"
    kind, url = parse_answer(entry["answer"])
    if kind == "stop":
        return entry, None, f"the person's latest standing decision ({entry['at']}) is stop"
    return entry, url, None


def host_refusal(project: Path) -> str | None:
    """The owner's rule (c): why a standing decision is not honoured on this host (None: it is).
    Only where the host has no trust root and the agent runs as the person's uid."""
    from core import gitenv, trusted_core
    if trusted_core.signature_required(Path(project)):
        return "this host's trust root requires the person's decisions signed"
    try:
        tree_mine, git_mine = gitenv.ownership(Path(project))
    except Exception as exc:  # noqa: BLE001 - who owns the project unknown is a refusal
        return f"who owns the project cannot be read ({type(exc).__name__})"
    if not (tree_mine and git_mine):
        return "the agent runs as its own OS user here: the project or its .git is another user's"
    login, me = trusted_core.login(), os.geteuid()
    if login is not None and login != me:
        return f"this session logged in as uid {login} and runs as uid {me}: the agent runs as its own OS user"
    return None


# -- printed commands ---------------------------------------------------------------------------

def _q(path) -> str:
    return shlex.quote(str(path))


def _agent_aec() -> str:
    return f"python3.10 -I {_q(CORE_ROOT / 'bin' / 'aec')}"


NAME_PLACEHOLDER, WHY_PLACEHOLDER = "YOUR-NAME", "WHY YOU DECIDE IT"


def frozen_at_head(project: Path) -> bool:
    """The project holds a committed freeze at HEAD -- or its freeze history cannot be read, which
    counts as frozen: a staged pin stops every gate of a frozen project until the re-freeze, so no
    pin is staged on a guess. A project with no commit is not frozen."""
    from core import frozen, gitenv
    head = _git(Path(project), "rev-parse", "-q", "--verify", "HEAD^{commit}")
    if head.returncode != 0:
        return False
    try:
        links, problems = frozen.freeze_links(Path(project), "HEAD")
    except (gitenv.GitError, frozen.FrozenError):
        return True
    return bool(links or problems)


def person_repin(project: Path, main: str) -> str:
    """The person's one command for a frozen project behind core main (core.trusted_core.person_line,
    VERB_REPIN): typed, from their own core checkout pulled to main, which --stage stages as the
    pin before it re-pins and re-freezes. Nothing is staged before the person runs it. A project path
    holding a sign the paste rule bars gives arguments that fail it (closed, as for every stop)."""
    from core import trusted_core
    args = (f"--project {_q(project)} --stage --decided-by {NAME_PLACEHOLDER} "
            f"--rationale {_q(f'follow core main {main[:12]}')}")
    return trusted_core.person_line(project, None, trusted_core.VERB_REPIN, args, main=main)


def person_decide(project: Path, remote: str | None = None) -> str:
    """The person's standing decision follow_core_main (core.trusted_core.person_line, VERB_FOLLOW),
    run by this core. The remote is person_remote()'s unless a caller names one (the tests)."""
    from core import trusted_core
    remote = person_remote() if remote is None else remote
    args = (f"--project {_q(project)} --follow {_q(remote)} --decided-by {NAME_PLACEHOLDER} "
            f"--rationale {_q(WHY_PLACEHOLDER)}")
    return trusted_core.person_line(project, CORE_ROOT / "bin" / "aec", trusted_core.VERB_FOLLOW, args)


def _indent(text: str) -> str:
    return "\n".join(f"    {line}" for line in text.split("\n"))


def _ask_person(project: Path, main: str, remote: str, *, out) -> None:
    if not frozen_at_head(project):
        # Not frozen: a staged pin stops no gate, and the person approves the re-pin alone.
        from core.init_project import APPROVE_REPIN
        print("  the re-pin is the person's. At this safe point stage main yourself:", file=out)
        print(f"    {_agent_aec()} {PROG} stage --project {_q(project)}", file=out)
        print("  then the person approves it, from their own core checkout pulled to main "
              "(playbooks/upgrade.md step 1):", file=out)
        print(f"    {APPROVE_REPIN.format(project=_q(project))}", file=out)
    else:
        # The owner's decision (a), r346: frozen and no standing decision honoured -- the agent never
        # stages. A staged pin would stop every gate until the person's re-freeze.
        print("  the re-pin is the person's. Do NOT stage it: in a frozen project a staged pin stops every gate "
              "until the re-freeze. Tell the person once, and go on with the gates on the current pin. "
              "The person types, from their own core checkout pulled to main "
              "(playbooks/upgrade.md step 1; add --renew-series where a GPU series is live):", file=out)
        print(_indent(person_repin(project, main)), file=out)
    if host_refusal(project) is None:
        print("  or the person decides once that the agent follows core main itself (reserved, "
              "follow_core_main), from the core's remote named below: this core's default, never one "
              "the project names; the person puts the remote they trust in its place:", file=out)
        # Not `remote`: the standing decision's or core.lock's, both the agent's to write.
        print(_indent(person_decide(project)), file=out)


# -- the subcommands ----------------------------------------------------------------------------

def check(project: Path, *, out=sys.stdout) -> int:
    project = Path(project).resolve()
    pin = pin_of(project)
    entry, follow, _ = in_force(project)
    remote = follow or lock_remote(project) or DEFAULT_REMOTE
    with fetched(remote, project) as (repo, main):
        rel = relation(repo, pin, main)
        if rel == "same":
            return EXIT_OK
        if rel == "off":
            print(f"{PROG}: this project's pin {pin[:12]} is not on core main {main[:12]} from {remote} (a fork, "
                  f"or a rewritten main): no re-pin follows from here; ask the person which core it follows",
                  file=out)
            return EXIT_REFUSED
        behind, problems = behind_entries(repo, pin, main)
        ahead = _git(repo, "rev-list", "--count", f"{pin}..{main}").stdout.strip() or "?"
    print(summary(remote, pin, main, int(ahead) if ahead.isdigit() else -1, behind), file=out)
    for p in problems[:3]:
        print(f"  changelog: {p}", file=out)
    if follow is not None:
        why = host_refusal(project)
        if why is None:
            print(f"  under the person's standing decision {entry['at']} (follow core main), re-pin it yourself "
                  f"at this safe point:", file=out)
            print(f"    {_agent_aec()} {PROG} repin --project {_q(project)}", file=out)
            return EXIT_BEHIND
        print(f"  the standing decision {entry['at']} is not honoured on this host: {why}", file=out)
    elif not behind:
        return EXIT_OK
    _ask_person(project, main, remote, out=out)
    return EXIT_BEHIND


def _run_core(checkout: Path, project: Path, *args: str) -> int:
    """`args` run by the core at `checkout` (main's own code: the old and the new core never mix in
    one process), output passed through."""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-I", str(checkout / "bin" / "aec"), *args], cwd=project,
                          env=env).returncode


def stage(project: Path, *, out=sys.stdout) -> int:
    project = Path(project).resolve()
    if frozen_at_head(project):
        # The owner's decision (a), r346: never in a frozen project. There a staged pin stops every gate
        # until the re-freeze; the person's repin-and-refreeze --stage stages it, or the agent's repin
        # under the standing decision.
        print(f"{PROG}: REFUSED -- this project is frozen: a staged pin would stop every gate until the "
              f"re-freeze, so the agent never stages it. Go on with the gates on the current pin; {PROG} check "
              f"prints the person's one command", file=out)
        return EXIT_REFUSED
    pin = pin_of(project)
    entry, follow, _ = in_force(project)
    remote = follow or lock_remote(project) or DEFAULT_REMOTE
    with fetched(remote, project) as (repo, main):
        rel = relation(repo, pin, main)
        if rel == "same":
            print(f"{PROG}: this project's pin is core main {main[:12]}: nothing to stage", file=out)
            return EXIT_OK
        if rel == "off":
            print(f"{PROG}: REFUSED -- the pin {pin[:12]} is not on core main {main[:12]} from {remote}", file=out)
            return EXIT_REFUSED
        code = _run_core(repo, project, "core.init_project", "repin", "--project", str(project))
    if code != 0:
        print(f"{PROG}: REFUSED -- core main's core.init_project repin exited {code}", file=out)
        return EXIT_REFUSED
    from core.init_project import APPROVE_REPIN
    print(f"{PROG}: core main {main[:12]} is staged as this project's pin; the commit of it waits for the "
          f"person's approval. Their one command, from their own core checkout pulled to main:", file=out)
    print(f"    {APPROVE_REPIN.format(project=_q(project))}", file=out)
    print(f"  if the person declines, put the old pin back: git checkout HEAD -- .core core.lock && "
          f"git clean -fdq -- .core", file=out)
    return EXIT_BEHIND


def decide(project: Path, *, follow: str | None, decided_by: str, rationale: str, out=sys.stdout) -> int:
    from core import frozen, trusted_core
    from core.loop import autonomy
    project = Path(project).resolve()
    why = host_refusal(project)
    if why:
        print(f"{PROG}: REFUSED -- a standing decision is not honoured on this host: {why}. Each re-pin stays "
              f"your own command (playbooks/upgrade.md step 1); nothing recorded", file=out)
        return EXIT_REFUSED
    why = trusted_core.refusal(project)
    if why:
        print(f"{PROG}: REFUSED -- {why}; nothing recorded", file=out)
        return EXIT_REFUSED
    if follow is not None and remote_problem(follow):
        print(f"{PROG}: REFUSED -- --follow {remote_problem(follow)}; nothing recorded", file=out)
        return EXIT_REFUSED
    if not rationale.strip() or frozen._unprintable(rationale) or frozen._unprintable(decided_by):
        print(f"{PROG}: REFUSED -- --rationale is empty, or a field holds a control character; nothing recorded",
              file=out)
        return EXIT_REFUSED
    answer = "stop" if follow is None else f"follow {follow}"
    try:
        entry = autonomy.record(QUESTION, answer, rationale.strip(), decided_by,
                                log_path=project / "evidence" / autonomy.DECISION_LOG)
    except (autonomy.ReservedDecisionError, ValueError, OSError) as exc:
        print(f"{PROG}: REFUSED -- {exc}", file=out)
        return EXIT_REFUSED
    print(f"{PROG}: recorded {QUESTION} = {answer!r} by {decided_by} at {entry['at']}; the agent commits "
          f"evidence/{autonomy.DECISION_LOG}", file=out)
    return EXIT_OK


def _precheck(project: Path) -> list[str]:
    """Why the re-freeze after a re-pin needs the person (empty: it does not), checked with the
    RUNNING core BEFORE anything is staged: refs/ and the protected files as the current freeze
    holds them, and nothing that would make freeze --refreeze refuse."""
    from core import frozen, gitenv, repin_refreeze
    try:
        links, problems = frozen.freeze_links(project, "HEAD")
    except (gitenv.GitError, frozen.FrozenError) as exc:
        links, problems = [], [str(exc)]
    if problems:
        return ["the freeze history does not hold", *problems]
    if not links:
        return ["HEAD holds no committed freeze: a project that is not frozen is re-pinned by the person "
                "(approve-repin)"]
    prev = links[-1][1]
    tdir, why = repin_refreeze._targets_dir(project, prev.get("targets_dir"))
    if tdir is None:
        return [str(why)]
    review, refuse = repin_refreeze.refreeze_blockers(project, prev, tdir)
    return [*review, *refuse]


def repin(project: Path, *, out=sys.stdout) -> int:
    project = Path(project).resolve()
    why = host_refusal(project)
    if why:
        print(f"{PROG}: REFUSED -- the standing decision is not honoured on this host: {why}. The re-pin is the "
              f"person's own command; ask with {PROG} check", file=out)
        return EXIT_REFUSED
    entry, remote, why = in_force(project)
    if remote is None:
        print(f"{PROG}: REFUSED -- {why}: the re-pin is the person's; ask with {PROG} check", file=out)
        return EXIT_REFUSED
    pin = pin_of(project)
    with fetched(remote, project) as (repo, main):
        rel = relation(repo, pin, main)
        if rel == "same":
            print(f"{PROG}: this project's pin is core main {main[:12]} from {remote}: nothing to re-pin", file=out)
            return EXIT_OK
        if rel == "off":
            print(f"{PROG}: REFUSED -- the pin {pin[:12]} is not on core main {main[:12]} from {remote} (a fork, "
                  f"or a rewritten main): the standing decision follows main only; ask the person", file=out)
            return EXIT_REFUSED
        blockers = _precheck(project)
        if blockers:
            print(f"{PROG}: STOPPED before anything changed -- the re-freeze after a re-pin to core main "
                  f"{main[:12]} needs the person:", file=out)
            for b in blockers[:20]:
                print(f"  {b}", file=out)
            _ask_person(project, main, remote, out=out)
            return EXIT_BEHIND
        code = _run_core(repo, project, "core.init_project", "repin", "--project", str(project))
        if code != 0:
            print(f"{PROG}: REFUSED -- core main's core.init_project repin exited {code}; restore the old pin with "
                  f"git checkout HEAD -- .core core.lock && git clean -fdq -- .core", file=out)
            return EXIT_REFUSED
        rationale = f"{under(entry)}follow core main from {remote}, main at {main}"
        code = _run_core(repo, project, "core.init_project", "repin-and-refreeze", "--project", str(project),
                         "--decided-by", entry["decided_by"], "--rationale", rationale)
    if code == 0:
        print(f"{PROG}: re-pinned to core main {main[:12]} and re-frozen {STANDING_MARK} {entry['at']}; commit the "
              f"decision lines it left in evidence/ and push. A GPU series for the new freeze is the person's",
              file=out)
    else:
        print(f"{PROG}: repin-and-refreeze exited {code}: do what its report names (playbooks/upgrade.md step 1)",
              file=out)
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog=PROG, description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in (("check", "what core main gives this project (run at a safe point)"),
                       ("stage", "stage core main as the new pin, for the person's one command"),
                       ("repin", "under the person's standing decision: re-pin and re-freeze to core main")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--project", type=Path, default=Path("."))
    p = sub.add_parser("decide", help="the person's standing decision follow_core_main (reserved)")
    p.add_argument("--project", type=Path, default=Path("."))
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--follow", metavar="URL", help="the core repository whose main the agent follows")
    which.add_argument("--stop", action="store_true", help="end the standing decision")
    p.add_argument("--decided-by", required=True)
    p.add_argument("--rationale", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "check":
            return check(args.project)
        if args.cmd == "stage":
            return stage(args.project)
        if args.cmd == "repin":
            return repin(args.project)
        return decide(args.project, follow=args.follow, decided_by=args.decided_by, rationale=args.rationale)
    except FollowError as exc:
        print(f"{PROG}: {exc}", file=sys.stderr if args.cmd != "check" else sys.stdout)
        return EXIT_REFUSED
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
