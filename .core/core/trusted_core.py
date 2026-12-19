"""Which core a person's one-command decision runs from: one rule, by host, for every stop.

A stop that ends in a decision only the person may make (core.weakening approve, core.frozen
decide-reference; core.follow_core prints core.init_project repin-and-refreeze and core.follow_core
decide) prints what the person runs (person_line). Which core that runs, and which core the command
accepts, is decided here. A re-pin to core main runs from the person's checkout at main, which no
path the printer knows names: it is always the command to type (person_line's `at`).

- the host has a trust root (core.decisions: the decision must be signed), or the core that would
  run is owned by, or writable by, a uid other than the one running the command (the separate agent
  user core.decisions names): the stop prints no command to paste, but three lines, apart: the
  command to type, TYPED and the verb, python3.10 -I "${AEC_TRUSTED_CORE:?}"/bin/aec core.weakening
  approve or ... core.frozen decide-reference; the arguments to paste after it; and where a trusted
  core comes from (hint). The person's shell fills in their own checkout of the core, set once in
  their profile; unset, the shell refuses the command (exit not 0) and runs nothing. The process
  that printed the lines - often the agent's - never chooses the core, and they are judged for the
  uid that will paste, not the printer's (paster(): the session's login uid, which sudo and su
  keep), so a core the agent owns does not look safe to the agent. The command itself, run from an
  honest core, refuses to record from a core another uid can change, and, where a signature is
  required, from one that is no git checkout of its own outside the project.
- the agent and the person share one uid and the host has no trust root: one line that runs the
  core that would run (the project's .core/), ready to paste (BY_HOST says why).

Another uid "can change" a path when it owns it, or when the path or a directory above it is
writable by every user (a sticky directory above the core excepted) or by a group holding a uid
other than root and this one, or carries an access ACL. In the core root and under it a sticky
directory excuses nothing, since another uid may still add an entry there (a .pyc Python reads
before any check runs), and a directory's default ACL counts too, since what is written there later
inherits it. Root is trusted. Every entry under the core counts; a
symlink in it is refused, since where it points is not checked. What cannot be read counts as
changeable (fail closed). What runs is checked: the core root, every directory above it, and every
entry under its bin/, core/ and amd/ (RUNS); the rest of a checkout (.git, work/) is not read. Not
covered: group members only a directory service knows (the passwd and group databases are read).
A process inside a user namespace sees unmapped owners as the overflow uid, and is refused too.
An agent user started with no login uid of the person's (a system service rather than sudo or su
from the person's session) prints the line judged for its own uid; an honest core still refuses
there, and says why: such a line carries AEC_JUDGED_FOR=<uid> (person_line), which only refusal() reads,
for its words, never for its decision.

Every refusal here is the running core's, so it holds only when that core is honest. Where the agent
runs as a uid of its own, the printer is code that uid controls (the gate runs from .core/, the commit
hook from a HEAD the agent commits), so the protection is a rule for the person, not a check
(contracts/README.md, the weakening gate). Never paste a command: type it as the docs give it, TYPED
and one of VERBS. After it, on the same line, paste only the arguments, copied from the terminal that
shows the stop (a terminal acts on a control character and does not show it, so a copy of what it
shows holds none), into a shell with bracketed paste on (bash 5.1 and later by default), where
nothing pasted runs before Enter; then, before Enter, read the line: the arguments hold none of
BARRED - no $, backtick, backslash, ! or ^ (as which bash shows a pasted control character), none of
; & | < > ( ) - and no second line. A rule read by eye cannot check a pasted command, since a sign can
look like the one the person expects and be another (a full-width } for }), while every sign the
shell acts on in the arguments is ASCII and looks like itself, and a look-alike of one, or a sign
that shows nothing, is only a letter of an argument, which the command checks (pastable() is the
rule as code). The approve and decide arguments quote their paths with shlex, so honest arguments
fail the rule only where the project's own path holds a barred sign: the person then types them
instead, and is never misled.
"""
from __future__ import annotations

import errno
import grp
import json
import os
import pwd
import re
import shlex
import stat
import unicodedata
from pathlib import Path

# The person's shell variable naming their own checkout of the core.
TRUSTED_ENV = "AEC_TRUSTED_CORE"
# Set by a pinned line printed with no login uid: the uid it was judged for (person_line, refusal).
JUDGED_ENV = "AEC_JUDGED_FOR"
_UID = re.compile(r"[0-9]{1,10}")
# Why the line stays paste-ready where the agent and the person share one uid (the printed help).
BY_HOST = ("where the agent and the person share one uid and the host has no trust root, the line runs the "
           "project's .core as printed: the agent could append an unsigned decision itself there, so a trusted "
           "core would protect nothing and only cost the person a setup. The line still runs code the agent can "
           "edit in the person's shell, with what that shell holds and the agent may not: an ssh-agent socket or a "
           "signing key behind a passphrase or hardware, a sudo ticket, a shell outside the agent's sandbox. Paste "
           "it in a shell that holds none of them (sudo -k, SSH_AUTH_SOCK and AEC_SIGNING_KEY unset), or with "
           "your own checkout's bin/aec in place of the path")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_ACL = "system.posix_acl_access"
# A directory's ACL for what is created in it later (a .pyc Python writes under __pycache__).
_DEFAULT_ACL = "system.posix_acl_default"
# What runs from a core root: the launcher and the only two packages it imports (bin/aec refuses a
# root holding anything else importable; the root directory itself is checked with its parents).
RUNS = ("bin", "core", "amd")
# The kernel's login uid of this session: set at login, kept by sudo and su, so an agent user started
# from the person's session (core.agent_user's sudo -u line) still names the person.
LOGINUID = Path("/proc/self/loginuid")
_NO_LOGIN = 4294967295
# Where a trusted core protects something, the person types the command, never pastes it: a pasted
# command could hold a sign that looks like the one the person expects and is another (a full-width
# }), so no rule read by eye could check it. contracts/README.md and README.md give it verbatim.
TYPED = 'python3.10 -I "${' + TRUSTED_ENV + ':?}"/bin/aec'
VERB_APPROVE = "core.weakening approve"
VERB_DECIDE = "core.frozen decide-reference"
# r346: the person's re-pin of a project in flight to core main, and their standing decision to let
# the agent follow core main (core.follow_core prints both).
VERB_REPIN = "core.init_project repin-and-refreeze"
VERB_FOLLOW = "core.follow_core decide"
VERBS = (VERB_APPROVE, VERB_DECIDE, VERB_REPIN, VERB_FOLLOW)
TYPE_IT = "type this command yourself, as contracts/README.md gives it: "
PASTE_IT = "then paste after it, on the same line, only these arguments: "
# What the pasted arguments never hold, besides a control character (a second line among them): the
# signs by which the shell runs, substitutes or redirects anything, a backslash, and ^, as which bash
# shows a pasted control character. Each is ASCII and looks like itself; a look-alike of one is only a
# letter of an argument, which the command checks.
BARRED = frozenset("$`\\!^;&|<>()")


def running() -> Path:
    """The root of the core this module runs from."""
    return Path(__file__).resolve().parents[1]


def hint(root: Path, main: str | None = None) -> str:
    """One line: where a trusted core comes from. The commit is core.lock's, which the agent can
    write, so only 40 hex digits are printed: the line holds no $, backtick, quote, brace, backslash
    or !, and is safe inside a shell's ${...:?word} too. With `main` (a re-pin to core main), the
    checkout is the person's, pulled to that commit of main, which is printed under the same rule."""
    if main is not None:
        at = f"commit {main}" if isinstance(main, str) and _COMMIT.fullmatch(main) else "the commit of core main"
        return (f"set {TRUSTED_ENV} in your shell to your own git checkout of the core, outside the project, "
                f"pulled to its main at {at}")
    from core.init_project import LOCK_FILE
    try:
        commit = json.loads((Path(root) / LOCK_FILE).read_text(encoding="utf-8")).get("commit")
    except (OSError, ValueError, AttributeError):
        commit = None
    at = f"commit {commit}" if isinstance(commit, str) and _COMMIT.fullmatch(commit) else "the commit core.lock names"
    return (f"set {TRUSTED_ENV} in your shell to your own git checkout of the core, outside the project, at {at}: "
            f"the checkout you created the project from, or a git clone of the core repository at that commit")


def login() -> int | None:
    """The session's login uid; None when the kernel holds none (a system service, cron, many a
    container) or it cannot be read."""
    try:
        n = int(LOGINUID.read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return None
    return None if n == _NO_LOGIN else n


def paster(uid: int | None = None) -> int:
    """The uid that will paste a printed line: `uid`, else the session's login uid when the kernel holds
    one, else this process's. The printer is often the agent: judged by its own uid, a core the agent
    owns would look safe to it."""
    if uid is not None:
        return uid
    n = login()
    return os.geteuid() if n is None else n


def signature_required(root: Path) -> bool:
    """The host's trust root requires this project's decisions signed. A trust root that cannot be
    read counts as one that does (fail closed)."""
    from core import decisions
    try:
        return bool(decisions.enforced(Path(root))[0])
    except Exception:  # noqa: BLE001 - unreadable is treated as required
        return True


def _group_other(gid: int, me: int, seen: dict[int, str | None]) -> str | None:
    """A uid other than root and `me` in group `gid`, named; None when it holds none."""
    if gid not in seen:
        try:
            g = grp.getgrgid(gid)
            uids = {pwd.getpwnam(name).pw_uid for name in g.gr_mem}
            uids |= {p.pw_uid for p in pwd.getpwall() if p.pw_gid == gid}
            others = sorted(uids - {0, me})
            seen[gid] = f"group {g.gr_name} (gid {gid}) holds uid {others[0]}" if others else None
        except KeyError:
            seen[gid] = f"the members of gid {gid} cannot be read"
    return seen[gid]


def _changer(p: Path, s: os.stat_result, me: int, seen: dict[int, str | None],
             inside: bool = False) -> str | None:
    """Why a uid other than root and `me` can change `p` (None: none can). `inside`: `p` is the core
    root or an entry under it, where a sticky directory excuses nothing and a default ACL counts."""
    mode = stat.S_IMODE(s.st_mode)
    if s.st_uid not in (0, me):
        return f"{p} is owned by uid {s.st_uid}"
    sticky = stat.S_ISDIR(s.st_mode) and mode & stat.S_ISVTX and not inside
    if mode & stat.S_IWOTH and not sticky:
        return f"{p} is writable by every user (mode {mode:o})"
    if mode & stat.S_IWGRP and not sticky:
        other = _group_other(s.st_gid, me, seen)
        if other:
            return f"{p} is writable by its group (mode {mode:o}): {other}"
    try:
        names = os.listxattr(p, follow_symlinks=False)
    except OSError as exc:
        if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
            raise
        names = []
    if _ACL in names:
        return f"{p} carries an access ACL, which may let another uid write it"
    if inside and _DEFAULT_ACL in names:
        return f"{p} carries a default ACL, which what is written in it later inherits"
    return None


def changer(core: Path, uid: int | None = None) -> str | None:
    """Why a uid other than root and `uid` (default: this process's) can change the core at `core`:
    its real path, every directory above it, every entry below it. None: none can."""
    me = os.geteuid() if uid is None else uid
    seen: dict[int, str | None] = {}

    def fail(exc: OSError) -> None:
        raise exc

    try:
        real = Path(os.path.realpath(core))
        for p in [real, *real.parents]:
            why = _changer(p, os.stat(p), me, seen, inside=p == real)
            if why:
                return why
        if not real.is_dir():
            return f"{real} is not a directory"
        for part in RUNS:
            top_level = real / part
            s = os.lstat(top_level)
            if stat.S_ISLNK(s.st_mode):
                return f"{top_level} is a symlink: where it points is not checked"
            why = _changer(top_level, s, me, seen, inside=True)
            if why:
                return why
            for top, dirs, files in os.walk(top_level, onerror=fail):
                for name in sorted(dirs + files):
                    p = Path(top, name)
                    s = os.lstat(p)
                    if stat.S_ISLNK(s.st_mode):
                        return f"{p} is a symlink: where it points is not checked"
                    why = _changer(p, s, me, seen, inside=True)
                    if why:
                        return why
    except OSError as exc:
        return f"{exc.filename or core} cannot be read ({exc.strerror})"
    return None


def needed(root: Path, core: Path, uid: int | None = None) -> str | None:
    """Why the person must run the decision from their own trusted core rather than `core`, the one
    that would run (None: `core` will do)."""
    if signature_required(root):
        return "this host's trust root requires the decision signed"
    why = changer(core, uid)
    return f"a uid other than yours can change the core that would run: {why}" if why else None


def pastable(args: str) -> bool:
    """The person's rule for the arguments they paste after the command they typed, as code: no
    control character and none of BARRED."""
    return not set(args) & BARRED and not any(unicodedata.category(c) == "Cc" for c in args)


def person_line(root: Path, aec: Path | None, verb: str, args: str, uid: int | None = None, *,
                main: str | None = None) -> str:
    """What a stop prints for the person's decision `verb` (one of VERBS) with `args`, run by `aec` (a
    core's bin/aec). Where needed() says a trusted core protects something, for the uid that will paste
    (paster): three lines, apart - the command to type, TYPED and the verb; the arguments to paste after
    it; where a trusted core comes from (hint). Else one paste-ready line that runs `aec` itself;
    judged with no login uid, that is for this process's own uid, it says so: AEC_JUDGED_FOR=<uid> in
    front, which refusal() names if a person of another uid runs it. With `main`, the verb runs from
    the person's own checkout pulled to that commit of core main, which no `aec` here is: always the
    three lines, the hint naming that commit."""
    if main is not None:
        return f"{TYPE_IT}{TYPED} {verb}\n{PASTE_IT}{args}\n{hint(root, main)}"
    judged = paster(uid)
    if needed(root, Path(aec).parents[1], judged):
        return f"{TYPE_IT}{TYPED} {verb}\n{PASTE_IT}{args}\n{hint(root)}"
    front = f"python3.10 -I {shlex.quote(str(aec))}"
    front = f"{JUDGED_ENV}={judged} {front}" if uid is None and login() is None else front
    return f"{front} {verb} {args}"


def runs(text: str) -> str:
    """The one line the person's shell runs from what person_line printed: the typed command and the
    pasted arguments on one line, or the paste-ready line itself."""
    lines = text.split("\n")
    if len(lines) == 3 and lines[0].startswith(TYPE_IT) and lines[1].startswith(PASTE_IT):
        return f"{lines[0][len(TYPE_IT):]} {lines[1][len(PASTE_IT):]}"
    return text


def checkout(root: Path, core: Path) -> Path | None:
    """`core` when it is a git checkout of its own outside the project; a project's pinned .core/,
    and the commit hook's temporary export of it, is none."""
    from core import frozen
    try:
        real = Path(core).resolve()
        inside = real.is_relative_to(Path(root).resolve())
        return None if inside or not frozen._is_checkout(real) else real
    except (OSError, ValueError):
        return None


def judged_for(me: int) -> str:
    """The sentence that says why a pasted line named a core `me` may not run: the line was printed
    with no login uid and judged for another uid (AEC_JUDGED_FOR, person_line). Words only: the marker is
    the printer's and never decides anything. "" when the line carries none, or was judged for `me`."""
    raw = os.environ.get(JUDGED_ENV, "")
    if not _UID.fullmatch(raw) or int(raw) == me:
        return ""
    return (f"the line was printed by a session with no login uid (a system service, cron or a container), so "
            f"it was judged for uid {int(raw)}, not for you (uid {me}); naming {TRUSTED_ENV} fixes it: run "
            f"\"${TRUSTED_ENV}\"/bin/aec in place of the core it names. ")


def refusal(root: Path, core: Path | None = None, uid: int | None = None) -> str | None:
    """Why a decision must not be recorded from `core` (default: the running one) by `uid` (default:
    this process's, the one running the command); None: it may."""
    core = running() if core is None else Path(core)
    me = os.geteuid() if uid is None else uid
    why = changer(core, me)
    if why:
        return f"{judged_for(me)}a uid other than yours can change the core that runs, {core}: {why}. {hint(root)}"
    if signature_required(root) and checkout(root, core) is None:
        return (f"this host's trust root requires the decision signed, and {core} is no git checkout of the core "
                f"of its own outside the project (a project's pinned .core/ is code the agent can edit): {hint(root)}")
    return None
