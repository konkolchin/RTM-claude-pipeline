"""The person's own card: a host claim that waives the GPU series on every card gate (D1, 2026-12-14).

On a host the project has to itself (the frozen scope's machine.shared false), the card gates that
refuse to run unapproved -- preflight, the bench, delivery_isolated, the adapter gates of a target with
a run_wrapper -- ask the person for a GPU series (core.loop.gpu_series), and every freeze ends a series.
On the person's OWN card the owner decided (D1 of the attention-budget audit, 2026-12-14) that no
series is asked, at any delegation level and at every port level: the card's hygiene is checked before
each gate instead -- the card is the one claimed, by its UUID, and no foreign process holds it. A
foreign holder, a card that cannot be read, a shared or rented host, any doubt: the series path,
exactly as before (core.loop.gpu_series.cover).

The claim removes a person's question, so it is the person's own, and nothing the agent can write
carries it: not the project (scope.yaml's machine.own_local_card is not read here), not .core, not the
environment. It is a host file beside the trust root (core.decisions), read with the trust root's
checks made stricter -- and a separate file, so that claiming a card does not switch signing on for
every project on the host:

    /etc/amd-enablement/own_cards                  root's: the route where the agent runs as the
                                                   person's own uid (one sudo, once per host)
    ~PERSON/.config/amd-enablement/own_cards       the person's: counted only when the run is another
                                                   uid (the agent-user setup, core.agent_user)

One line per card; '#' starts a comment line:

    own-card GPU-3b0e1119eaef27ea user=maxim peers=0000:10:00.0

`user` is the person the card is claimed for: a run counts the line only when the core it runs is
that user's (core.decisions.core_owner) and so is the project directory -- another person on the same
host gets the series path. `peers` (optional) are the host's other GPUs the card's runs may see
beside it, by PCI address, as a series' --peers names them (delivery_isolated binds their render
nodes, masked to the card by its UUID).

Fail closed, each of these is no claim and the series are asked as before: no file, an empty one,
one that cannot be read; a link (opened O_NOFOLLOW, the open file is the one checked); not a regular
file; owned by anyone but its route's owner; writable by group or others, or by this process; owned
by this process's uid, or under a directory that is, or that is writable by group or others (a
sticky one owned by root excepted), or that is a link; a run as root, in a user namespace, or where
the host's root directory does not read as root's; one malformed line (the whole file is refused).
`check` says which.

One switch, for test isolation only: AEC_NO_OWN_CARD in the environment, with any value or an empty
one, means no claim -- read() opens no claims file and counts none, so every card gate takes the series
path, as on a host with no claim. It can only take the waiver away, never give it (no value of it
names a card, and its absence changes nothing): fail closed. tests/run_all.py sets it for every tier,
so a claim this host holds never sends a check's subprocess to the card's identity (rocminfo).

The person writes the file once per host with the command install_command builds (and `check
--device-uuid U` prints it, filled in, when no claim covers the card): it replaces the file, so where
another person claims a card on the same host too, root edits the file instead. The core never runs it.

    printf '%s\\n' 'own-card GPU-... user=NAME peers=PCI' | sudo install -D -m 644 -o root -g root \\
        /dev/stdin /etc/amd-enablement/own_cards

    python3.10 -I CORE/bin/aec core.own_card check [--root R] [--device-uuid U [--peers PCI,...]]

Exit: 0 a claim names the card for this run's person; 1 none does (why on stdout); 2 usage.
"""
from __future__ import annotations

import argparse
import errno
import os
import pwd
import re
import shlex
import stat
import sys
from dataclasses import dataclass, field
from pathlib import Path

SYSTEM_CLAIMS = Path("/etc/amd-enablement/own_cards")
SYSTEM_OWNER = 0
HOME_CLAIMS = Path(".config/amd-enablement/own_cards")   # under the core owner's home
NO_CLAIM_ENV = "AEC_NO_OWN_CARD"   # set (any value, empty too): no claim is counted (test isolation)
MAX_BYTES = 64 * 1024
KEYWORD = "own-card"
_USER = re.compile(r"[a-z_][a-z0-9_-]{0,31}")


def euid() -> int:
    """This process's effective uid (a seam for the checks; the core never replaces it)."""
    return os.geteuid()


@dataclass(frozen=True)
class Claim:
    uuid: str
    user: str
    peers: tuple[str, ...]
    source: str


@dataclass
class Reading:
    """What the host claims, as this run may count it: `problems` name each file refused (whole)."""
    claims: list[Claim] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    looked_at: list[str] = field(default_factory=list)


# --- the lines -------------------------------------------------------------------------------------

def parse(text: str, source: str = "<text>") -> tuple[list[Claim], list[str]]:
    """(claims, problems). Strict: one bad line refuses the whole file (the caller drops its claims)."""
    from core.loop.gpu_series import peer_problem
    from core.providers import provider
    form = provider("device_uuid_form")
    claims: list[Claim] = []
    problems: list[str] = []
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        words = line.split()
        if words[0] != KEYWORD or len(words) < 3:
            problems.append(f"line {n} is not `{KEYWORD} GPU-UUID user=NAME [peers=PCI,...]`")
            continue
        uuid, opts, bad = words[1], {}, None
        for word in words[2:]:
            key, eq, value = word.partition("=")
            if not eq or key not in ("user", "peers") or key in opts:
                bad = f"line {n}: {word!r} is not one of user=NAME, peers=PCI,... (each at most once)"
                break
            opts[key] = value
        if bad is None and form is None:
            bad = "the target layer has no device_uuid_form, so no card's UUID can be checked"
        elif bad is None and not form(uuid):
            bad = f"line {n}: {uuid!r} is not the UUID of one card (rocminfo's Uuid line, GPU- and hex digits)"
        elif bad is None and not _USER.fullmatch(opts.get("user", "")):
            bad = f"line {n}: user={opts.get('user', '')!r} is not a user name (user= is required)"
        peers = [p for p in opts.get("peers", "").split(",") if p] if bad is None else []
        if bad is None and "peers" in opts:
            why = peer_problem(peers) if peers else "peers= names no PCI address"
            bad = f"line {n}: {why}" if why else None
        if bad is None and any(c.uuid == uuid for c in claims):
            bad = f"line {n}: {uuid} is claimed twice"
        if bad is not None:
            problems.append(bad)
            continue
        claims.append(Claim(uuid=uuid, user=opts["user"], peers=tuple(peers), source=source))
    return claims, problems


# --- the file --------------------------------------------------------------------------------------

def host_problem(owner: int) -> str | None:
    """Why no claim can be counted by this process at all (None: it can)."""
    from core.decisions import namespace_problem
    if euid() == 0:
        return "this process runs as root, which can write any claim: no claim counts for it"
    ns = namespace_problem(owner)
    if ns:
        return ns
    try:
        top = os.lstat("/").st_uid
    except OSError as exc:
        return f"/ cannot be read ({exc.strerror})"
    if top != 0:
        # Not /proc's word (a mount namespace can lay a tmpfs over /proc): in any user namespace a
        # user can make, the host's root is unmapped and its files read as the overflow uid.
        return f"/ reads as owned by uid {top}, not root: a user namespace hides the host's users"
    return None


def _dir_problem(path: Path, trusted: int, me: int) -> str | None:
    """Why directory `path` (lstat, not followed) cannot hold a claim; None when it can."""
    try:
        s = os.lstat(path)
    except OSError as exc:
        return f"{path} cannot be read ({exc.strerror})"
    if stat.S_ISLNK(s.st_mode) or not stat.S_ISDIR(s.st_mode):
        return f"{path} is not a directory but a link or a file"
    if s.st_uid == me:
        return f"{path} is owned by this process's uid {me}, which can put any claim under it"
    if s.st_uid not in (0, trusted):
        return f"{path} is owned by uid {s.st_uid}, neither root nor the claim's owner (uid {trusted})"
    if s.st_mode & 0o022 and not (s.st_uid == 0 and s.st_mode & stat.S_ISVTX):
        return f"{path} is writable by group or others (mode {stat.S_IMODE(s.st_mode):o})"
    return None


def _read(path: Path, trusted: int) -> tuple[str | None, str | None]:
    """(text, None), (None, why it is refused), or (None, None) when there is no file."""
    me = euid()
    path = Path(path)
    if not path.is_absolute():
        return None, f"{path} is not an absolute path"
    if not os.path.lexists(path):
        return None, None
    parent = path.parent
    if os.path.realpath(parent) != str(parent):
        return None, f"{path} is refused: a directory above it is a link ({parent} is {os.path.realpath(parent)})"
    for d in [parent, *parent.parents]:
        why = _dir_problem(d, trusted, me)
        if why:
            return None, f"{path} is refused: {why}"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0))
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None, f"{path} is refused: it is a link"
        return None, f"{path} cannot be read ({exc.strerror})"
    try:
        st = os.fstat(fd)   # the file opened, not the path: what is checked is what is read
        if not stat.S_ISREG(st.st_mode):
            return None, f"{path} is refused: not a regular file"
        if st.st_uid == me:
            return None, f"{path} is refused: owned by this process's uid {me}, which can write it"
        if st.st_uid != trusted:
            return None, f"{path} is refused: owned by uid {st.st_uid}, not uid {trusted}"
        if st.st_mode & 0o022:
            return None, (f"{path} is refused: writable by group or others (mode {stat.S_IMODE(st.st_mode):o}): "
                          f"chmod go-w it")
        if os.access(path, os.W_OK, follow_symlinks=False):
            return None, f"{path} is refused: this process (uid {me}) can write it (an ACL?)"
        if st.st_size > MAX_BYTES:
            return None, f"{path} is refused: larger than {MAX_BYTES} bytes"
        chunks, size = [], 0
        while True:
            chunk = os.read(fd, 8192)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_BYTES:
                return None, f"{path} is refused: larger than {MAX_BYTES} bytes"
            chunks.append(chunk)
    except OSError as exc:
        return None, f"{path} cannot be read ({exc.strerror})"
    finally:
        os.close(fd)
    try:
        return b"".join(chunks).decode("utf-8"), None
    except UnicodeDecodeError:
        return None, f"{path} is refused: not UTF-8 text"


def read(owner: int | None = None) -> Reading:
    """The host's claims this run may count, every file refused whole when one check fails."""
    from core.decisions import core_owner
    owner = core_owner() if owner is None else owner
    routes = [(SYSTEM_CLAIMS, SYSTEM_OWNER)]
    if owner != 0:
        try:
            routes.append((Path(pwd.getpwuid(owner).pw_dir) / HOME_CLAIMS, owner))
        except KeyError:
            pass
    out = Reading(looked_at=[str(p) for p, _ in routes])
    if NO_CLAIM_ENV in os.environ:
        out.problems.append(f"{NO_CLAIM_ENV} is set: no own-card claim is counted (test isolation)")
        return out
    host = host_problem(owner)
    if host:
        out.problems.append(host)
        return out
    for path, trusted in routes:
        if trusted == euid() and os.path.lexists(path):
            out.problems.append(f"{path} is not counted: this process runs as its owner (uid {trusted}), who can "
                                f"write it; where the agent runs as the person's own uid the claim is root's "
                                f"({SYSTEM_CLAIMS})")
            continue
        text, why = _read(path, trusted)
        if why:
            out.problems.append(why)
            continue
        if text is None:
            continue
        claims, problems = parse(text, str(path))
        if problems:
            out.problems.append(f"{path} is refused whole: " + "; ".join(problems))
            continue
        out.claims += claims
    return out


# --- whom the run is for ---------------------------------------------------------------------------

def person(root: Path, owner: int | None = None) -> tuple[str | None, str | None]:
    """(the user name of the person this run is for, None) or (None, why it cannot be told). The
    person is the owner of the core that runs, and must own the project directory too."""
    from core.decisions import core_owner
    owner = core_owner() if owner is None else owner
    try:
        name = pwd.getpwuid(owner).pw_name
    except KeyError:
        return None, f"the core's owner, uid {owner}, has no user name on this host"
    try:
        project_uid = os.stat(root).st_uid
    except OSError as exc:
        return None, f"the project {root} cannot be read ({exc.strerror})"
    if project_uid != owner:
        return None, (f"the project {root} is uid {project_uid}'s, not the core owner's ({name}): the run is not "
                      f"plainly one person's")
    return name, None


def person_claims(root: Path, *, owner: int | None = None) -> tuple[list[Claim], str]:
    """(the claims this run's person holds on this host, "") or ([], why there are none). Reads no
    device: the card's UUID is read only when the person holds a claim."""
    reading = read(owner)
    name, why = person(Path(root), owner)
    if why:
        return [], why
    mine = [c for c in reading.claims if c.user == name]
    if mine:
        return mine, ""
    said = "; ".join(reading.problems)
    if reading.claims:
        return [], ("the host's own-card claims are " + ", ".join(f"{c.uuid} user {c.user}'s" for c in reading.claims)
                    + f", and this run is {name}'s" + (f"; {said}" if said else ""))
    return [], said or f"no own-card claim on this host ({', '.join(reading.looked_at)})"


def claim_for(root: Path, device_uuid, *, owner: int | None = None) -> tuple[Claim | None, str]:
    """(the claim naming `device_uuid` for this run's person, "") or (None, why none counts)."""
    mine, why = person_claims(root, owner=owner)
    if not mine:
        return None, why
    return match(mine, device_uuid)


def match(mine: list[Claim], device_uuid) -> tuple[Claim | None, str]:
    """(the claim of `mine` naming the card `device_uuid`, "") or (None, why none does)."""
    if not isinstance(device_uuid, str) or not device_uuid:
        return None, "the card's UUID cannot be read, so no claim can name it"
    for c in mine:
        if c.uuid == device_uuid:
            return c, ""
    return None, (f"the card reads as {device_uuid}, and the person's own-card claim names "
                  f"{', '.join(sorted(c.uuid for c in mine))}")


# --- the person's command ---------------------------------------------------------------------------

def claim_line(uuid: str, user: str, peers=()) -> str:
    """The one line that claims the card `uuid` for `user`, with `peers` beside it. Built and then
    read back by parse, the reader's own rules: a line parse would refuse raises ValueError."""
    line = f"{KEYWORD} {uuid} user={user}" + (f" peers={','.join(peers)}" if peers else "")
    claims, problems = parse(line)
    if problems or len(claims) != 1 or len(line.splitlines()) != 1:
        raise ValueError("; ".join(problems) or f"{line!r} is not one own-card line")
    return line


def install_command(uuid: str, user: str, peers=()) -> str:
    """The one command the person runs, once per host, to claim the card: root writes SYSTEM_CLAIMS,
    0644, the directories above it 0755 when it makes them. It REPLACES the file: where another person
    claims a card on the same host too, root edits the file instead. The core never runs it."""
    return (f"printf '%s\\n' {shlex.quote(claim_line(uuid, user, peers))} | sudo install -D -m 644 "
            f"-o root -g root /dev/stdin {SYSTEM_CLAIMS}")


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="core.own_card", description="the person's own-card claim, as this run reads it")
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="whether a claim names the card for this run's person")
    c.add_argument("--root", type=Path, default=None)
    c.add_argument("--device-uuid", default=None, help="the card's UUID (default: every claim, and why each counts)")
    c.add_argument("--peers", default="", help="with --device-uuid: the PCI addresses the printed command names")
    args = ap.parse_args(argv)
    from core.paths import project_root
    root = Path(args.root) if args.root else project_root()
    if args.device_uuid:
        claim, why = claim_for(root, args.device_uuid)
        if claim is None:
            print(f"own-card: no: {why}; the GPU series are asked as before")
            name, _ = person(root)
            try:
                cmd = install_command(args.device_uuid, name or "", [p for p in args.peers.split(",") if p])
            except ValueError as exc:
                print(f"own-card: no command to print ({exc})")
            else:
                print(f"own-card: to claim it for {name}, the person runs once on this host (it replaces "
                      f"{SYSTEM_CLAIMS}):\n    {cmd}")
            return 1
        print(f"own-card: yes: {claim.uuid} is {claim.user}'s ({claim.source}); peers {', '.join(claim.peers) or 'none'}")
        return 0
    reading = read()
    name, why = person(root)
    print(f"own-card: looked at {', '.join(reading.looked_at)}; this run is for {name or why}")
    for c in reading.claims:
        print(f"own-card: {c.uuid} user={c.user} peers={','.join(c.peers) or '-'} ({c.source})")
    for p in reading.problems:
        print(f"own-card: refused: {p}")
    return 0 if any(c.user == name for c in reading.claims) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
