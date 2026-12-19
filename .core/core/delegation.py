"""Who decides what, at each delegation level: the ONE table, and the report of what the agent decided.

The owner's decision of 2026-12-02. The first question a port asks the person is how fully they
delegate decisions to the agent (playbooks/onboarding.md step 0):

    full     (a) full and risky: the agent decides everything it may; the person gets the result
    partial  (b) partial, a moderate risk of errors: the fast onboarding (at most 3 batches), every push asks
    control  (c) full control: the full onboarding, every doubt goes to the person

GATES below is the single source of truth for what each level leaves to the agent. It is
rendered into contracts/delegation.md (`render`), which AGENTS.md and the playbooks refer to;
tests/unit/check_delegation.py holds the document equal to this table. A cell is one of

    agent     the agent decides and records it (the final report of `full` lists it: `decided`)
    person    the person decides; the agent asks, records the answer with source person, waits
    announce  the agent announces once and waits 30 minutes (core.loop.gpu_announce)
    blocker   nothing proceeds until the person provides it; said once, never worked around
    none      no question at all

The mechanical guards are not in the table because no level moves them: the frozen reference
(core.frozen), the weakening gate (core.weakening) and the reserved questions of the decision
log (core.loop.autonomy.RESERVED: the agent's own name is refused for them in every level).

    python3.10 -I CORE/bin/aec core.delegation table              the table, as markdown
    python3.10 -I CORE/bin/aec core.delegation decided [--root R] what the agent decided, to open the report
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

LEVELS = ("full", "partial", "control")
LETTER = {"full": "a", "partial": "b", "control": "c"}
CELLS = ("agent", "person", "announce", "blocker", "none")

# (id, the gate, full, partial, control, where it is enforced or recorded)
GATES: tuple[tuple[str, str, str, str, str, str], ...] = (
    ("delegable", "the delegable judgements: flaky or red, which defect first, patch adequacy, another "
     "iteration", "agent", "agent", "person", "core.loop.autonomy DELEGABLE; core.autonomy answers_delegable"),
    ("initial-choices", "choosing the tolerances, the reference, the workload and the test surface before the freeze",
     "agent", "agent", "person", "the agent drafts them as PROVISIONAL scope values with their sources; "
     "control asks each one"),
    ("scope-provisional", "confirming a PROVISIONAL scope value the agent filled, technical fields only "
     "(tolerances, the reference source, the test surface, the workload, targets)", "agent", "person", "person",
     "core.scope confirm --delegated (full only), the allowlist core.delegation.AGENT_MAY; the person "
     "confirms in the one pass of partial"),
    ("scope-person-only", "every other scope field: money and every cap, what leaves the host, machine "
     "access and sharing, git grants, the level itself, rights, upstream PRs and outside recipients",
     "person", "person", "person", "core.delegation.PERSON_ONLY (all fields not in AGENT_MAY), refused by "
     "confirm --delegated"),
    ("compat-layer", "using a third-party compatibility layer", "agent", "person", "person",
     "scope delivery.third_party_compat_layers"),
    ("push-own", "a push to the project's own remote (git.remote)", "agent", "person", "person",
     "the agent's git grant git.agent_may; own is decided by core.delegation own-remote, and a push it "
     "does not call own asks the person"),
    ("push-others", "a push or a PR to another person's repository", "person", "person", "person",
     "scope delivery.upstream_pr; never by the agent alone"),
    ("mail-outside", "mail or any message to recipients outside the project", "person", "person", "person",
     "scope done.recipients; never by the agent alone"),
    ("refreeze", "a re-freeze of the reference", "person", "person", "person",
     "core.frozen approve-refreeze (reserved, signed)"),
    ("test-surface", "a change to the test surface after the freeze", "person", "person", "person",
     "core.weakening (reserved approve_test_surface_change, signed)"),
    ("library-tests", "a change to the library's own tests", "person", "person", "person",
     "core.weakening"),
    ("repin", "re-pinning the core", "person", "person", "person", "core.init_project (reserved, signed)"),
    ("adopt-legacy", "adopting unsigned decisions recorded before signing", "person", "person", "person",
     "core.decisions adopt (reserved, signed)"),
    ("level", "the delegation level itself", "person", "person", "person",
     "core.autonomy set (reserved, signed)"),
    ("quarantine", "quarantining a failure, raising a budget", "person", "person", "person",
     "core.loop.autonomy RESERVED"),
    ("gpu-dedicated", "every card gate on the person's own card: the frozen scope says machine.shared "
     "false AND the host's own-card claim names the card for this run's person; before and after each "
     "gate the card is the claimed UUID and no foreign KFD process holds it", "none", "none", "none",
     "core.own_card (a root-owned host file, user-bound, the agent cannot write it); "
     "core.loop.gpu_series.own_card_entry before each gate and own_card_exit after it (a foreign "
     "holder at the end voids the result, class harness, and the gate reruns); an L2/L3 card run "
     "(core.profile) enters through core.loop.gpu_series.level_entry under the same rule: "
     "own_card_entry before its passes, own_card_exit after them (a foreign holder then voids the "
     "profile and nothing is written)"),
    ("gpu-unclaimed", "a card gate that refuses to run unapproved (preflight, bench, delivery_isolated, "
     "an adapter gate under a run_wrapper) on a dedicated host with no own-card claim for the card and "
     "person, or with a foreign holder; the other card gates there ask nothing",
     "announce", "person", "person",
     "core.loop.gpu_series.asks_approval and cover: a series the person approves, else "
     "core.loop.gpu_announce, as for gpu-shared; an L2/L3 card run (core.profile) asks the same cover "
     "through gpu_series.level_entry and counts one pass of the reference gate"),
    ("gpu-shared", "the GPU on a shared host, no series approved", "announce", "person", "person",
     "core.loop.gpu_announce: full runs alongside after 30 minutes unanswered; partial and control wait "
     "for the answer; a series the person approves (core.loop.gpu_series) covers it at every level"),
    ("gpu-force", "stopping other users' jobs on the card", "person", "person", "person",
     "core.loop.gpu_announce answer --choice force (reserved, signed); the agent does not recommend it"),
    ("money", "any paid spend: LLM, rented machines, GPU credits, an optimiser's paid credential",
     "blocker", "blocker", "blocker", "only the person writes a spend field, not even 0; open means no spend"),
    ("credentials", "credentials and access to a machine", "blocker", "blocker", "blocker",
     "full: only the hardware and access already at hand"),
)

# The scope fields the agent may confirm in the person's place at the level full (scope-provisional):
# technical judgements only. An ALLOWLIST: a field added to the scope later stays the person's until it
# is named here.
AGENT_MAY = ("library.workload", "library.out_of_scope", "targets", "delivery.per_target", "delivery.form",
             "delivery.third_party_compat_layers", "correctness.reference_source", "correctness.tolerances",
             "correctness.nvidia_available", "optimization.metric", "data.sets", "machine.containers",
             "machine.network")


def _person_only() -> tuple[str, ...]:
    from core.scope import FIELDS
    return tuple(f for f in FIELDS if f not in AGENT_MAY)


# Every other scope field: no level lets the agent confirm it (scope-person-only) -- money and every
# cap, what leaves the host, machine access and sharing, git grants, the level, rights, verification,
# the library pinned, the deadline, acceptance and recipients.
PERSON_ONLY = _person_only()

# The money fields: only the person writes them, not even 0, at every level (core.scope_draft refuses
# any other source; core.scope check flags a value the person did not give). Open means no spend.
SPEND_FIELDS = ("budgets.llm_spend", "budgets.gpu_credits", "verification.rental_budget",
                "optimization.budget")

# The fields no agent source ever writes, at any level: `draft` never fills them (not from a default,
# not from a probe) and `set` refuses every source but `person`. machine.own_local_card waives
# nothing: no gate reads it, the root-owned own-card claim (core.own_card) is what stops the GPU
# series. `core.scope propose` mirrors that claim into it (scope_draft.Project.mirror), and only so.
NEVER_DRAFTED = ("machine.own_local_card",)

# The level restart policy (core.scope.RESTART_FIELDS, the owner's decision of 2026-12-18): reserved to
# the person like a spend field. `set` refuses every source but `person`, `draft` never fills it, and
# `core.scope propose` shows its default for the person's yes (accept writes it as theirs).
def _reserved() -> tuple[str, ...]:
    from core.scope import RESTART_FIELDS
    return tuple(RESTART_FIELDS)


RESERVED_FIELDS = _reserved()


# --- own remote -----------------------------------------------------------------------------------

_SCP = re.compile(r"^(?:[A-Za-z0-9._-]+@)?(?P<host>[A-Za-z0-9.-]+):(?P<path>[^/].*)$")
_SEGMENT = re.compile(r"^[A-Za-z0-9._-]+$")


def remote_key(url) -> tuple[str, str] | None:
    """(host, path) of a git remote URL, normalised: host lower-cased, user and port dropped, no
    trailing .git or slash; ssh (scp form or ssh://) and http(s) and git:// read alike. None for
    anything else: a local path, file://, a query, a fragment, a path with an empty, dot or odd
    segment, or fewer than two segments (owner and repository)."""
    if not isinstance(url, str):
        return None
    url = url.strip()
    if not url or any(c.isspace() for c in url) or "?" in url or "#" in url or "\\" in url:
        return None
    if "://" in url:
        from urllib.parse import urlsplit
        try:
            parts = urlsplit(url)
            host = parts.hostname
            parts.port   # raises on a malformed port
        except ValueError:
            return None
        if parts.scheme.lower() not in ("https", "http", "ssh", "git", "git+ssh") or not host:
            return None
        path = parts.path
    else:
        m = _SCP.match(url)
        if not m:
            return None
        host, path = m["host"], m["path"]
    host = host.lower().rstrip(".")
    if not host or ".." in host:
        return None
    path = path.strip("/")
    if path.lower().endswith(".git"):
        path = path[:-4].rstrip("/")
    segments = path.split("/")
    if len(segments) < 2 or any(s in ("", ".", "..") or not _SEGMENT.match(s) for s in segments):
        return None
    return host, "/".join(segments)


def local_key(url) -> tuple[str, str] | None:
    """("", path) of a remote on this machine: an absolute path, or file:// with no host. The path
    is kept as written but for a trailing slash: no .git dropped (two directories), no symlink or
    case folded, so a path that only resolves to git.remote is not it (fails closed). None for a
    relative path, a host, a query or fragment, whitespace, a backslash, or an empty, dot or odd
    segment."""
    if not isinstance(url, str):
        return None
    url = url.strip()
    if url.startswith("file://"):          # git's own prefix, lower case only: FILE:// is no file URL to git
        url = url[len("file://"):]
        if not url.startswith("/"):        # file://host/path names a host
            return None
    if not url.startswith("/"):
        return None
    segments = url.strip("/").split("/")   # _SEGMENT refuses whitespace, ?, # and a backslash
    if not segments or any(s in ("", ".", "..") or not _SEGMENT.match(s) for s in segments):
        return None
    return "", "/" + "/".join(segments)


def _any_key(url) -> tuple[str, str] | None:
    """remote_key, else local_key: a network URL and a path on this machine never compare equal."""
    return remote_key(url) or local_key(url)


def _scope_value(scope, field: str):
    node = scope
    for part in field.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def own_remote_why(url, scope) -> str | None:
    """None when `url` is the project's own remote, git.remote of `scope` (a loaded scope.yaml);
    else why not. Fails closed: an unreadable URL or git.remote, another host, owner or
    repository, and a git.remote that is the upstream library itself are all 'not own'. A git.remote
    on this machine (an absolute path or file:///) is own only for that same path (local_key)."""
    own = _scope_value(scope, "git.remote")
    own_key = _any_key(own)
    if own_key is None:
        return f"git.remote {own!r} is not a remote URL this check can read"
    key = _any_key(url)
    if key is None:
        return f"{url!r} is not a remote URL this check can read"
    upstream = _any_key(_scope_value(scope, "library.repository"))
    if upstream is not None and own_key == upstream:
        return "git.remote names the upstream library itself: a push there is the person's"
    if key != own_key:
        return f"{url} is not git.remote ({own}): another host, owner or repository"
    return None


def own_answer_why(project: Path) -> str | None:
    """None when git.remote of the project is the person's answer: a source of kind person, not
    PROVISIONAL. A remote the agent wrote or proposed is no ground for a push without asking."""
    from core import scope_draft as SD
    try:
        p = SD.Project(project)
    except Exception as exc:   # an unreadable draft decides nothing
        return f"the scope cannot be read ({type(exc).__name__}: {exc})"
    source = p.answered.get("git.remote")
    try:
        kind = SD.source_kind(source)
    except SD.DraftError:
        kind = None
    if kind != "person" or "git.remote" in p.provisional:
        return f"git.remote is not the person's answer (source {source!r})"
    return None


def is_own_remote(url, scope) -> bool:
    return own_remote_why(url, scope) is None


def push_urls(project: Path, remote: str) -> list[str]:
    """Every URL `git push REMOTE` would write to, REMOTE a remote name of the project's
    repository: git remote get-url applies pushurl, insteadOf and pushInsteadOf as a push does.
    A URL given in place of a name is refused (empty), as is a name none can be read for: a URL
    as typed would skip the rewrites."""
    if not isinstance(remote, str) or not _SEGMENT.match(remote):   # after --, an option is a name
        return []
    import subprocess
    proc = subprocess.run(["git", "-C", str(project), "remote", "get-url", "--push", "--all", "--", remote],
                          capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def cell(gate_id: str, level: str) -> str:
    """Who decides `gate_id` at `level` (an alias read as its level); KeyError for an unknown gate."""
    from core.autonomy import canonical
    lv = canonical(level)
    if lv is None:
        raise ValueError(f"{level!r} is not a delegation level")
    for row in GATES:
        if row[0] == gate_id:
            return row[2 + LEVELS.index(lv)]
    raise KeyError(gate_id)


# The closed vocabulary of gate kinds other modules check against (core.choices among them).
GATE_KINDS: tuple[str, ...] = tuple(row[0] for row in GATES)


def gate_reserved(kind, level) -> bool:
    """True when the agent may NOT decide gate `kind` at `level` on its own: the table's cell is
    person, blocker or announce. False only for agent, and for none (no gate at all). Fails closed:
    an unknown kind, an unknown or None level, or an argument that is not a string is reserved."""
    if not isinstance(kind, str) or not isinstance(level, str) or kind not in GATE_KINDS:
        return True
    try:
        return cell(kind, level) not in ("agent", "none")
    except (KeyError, ValueError):
        return True


def render() -> str:
    """The table as contracts/delegation.md carries it between its markers."""
    head = "| gate | what | " + " | ".join(f"{lv} ({LETTER[lv]})" for lv in LEVELS) + " | where |"
    lines = [head, "|" + "---|" * (3 + len(LEVELS))]
    for gid, what, *cells, where in GATES:
        lines.append(f"| `{gid}` | {what} | " + " | ".join(cells) + f" | {where} |")
    return "\n".join(lines) + "\n"


BEGIN, END = "<!-- delegation table: begin (core.delegation render) -->", "<!-- delegation table: end -->"


def doc_table(text: str) -> str | None:
    """The table between the markers of contracts/delegation.md, or None when they are missing."""
    if BEGIN not in text or END not in text:
        return None
    return text.split(BEGIN, 1)[1].split(END, 1)[0].strip("\n") + "\n"


# --- what the agent decided -----------------------------------------------------------------------

def decided(root: Path) -> list[dict]:
    """What the agent decided for the person: {id, what, revert}. The final report of the level
    full opens with these (playbooks/handoff.md section 3)."""
    root = Path(root)
    out: list[dict] = []
    try:
        from core import scope_draft
        for field, value, source, provisional in scope_draft.decisions(root):
            if isinstance(source, str) and source.strip().startswith("delegated"):
                out.append({"id": f"scope:{field}", "what": f"{field} = {json.dumps(value, default=str)} ({source})",
                            "revert": f"core.scope set {root} {field} VALUE --source 'person: ...' "
                                      f"(after the freeze, a re-freeze the person approves)"})
    except Exception as exc:  # noqa: BLE001 -- no scope yet is no scope decision
        out.append({"id": "scope", "what": f"the scope cannot be read ({type(exc).__name__}: {exc})", "revert": "-"})
    from core.loop import gpu_announce
    for ann in gpu_announce.announcements(root):
        answered = gpu_announce.answer_of(root, ann["id"])
        if answered is None:
            out.append({"id": ann["id"], "what": f"announced GPU use of {ann['device_uuid']} ({ann['target']}) at "
                        f"{ann['at']}; no answer, so it ran after {gpu_announce.WAIT_MINUTES} minutes if the level "
                        f"was full, alongside any other work", "revert": f"core.loop.gpu_announce answer --id "
                        f"{ann['id']} --choice deny --decided-by NAME (stops the passes not yet run)"})
    notes = root / "notes" / "decisions.md"
    try:
        from core import choices  # type: ignore[attr-defined]  # the structured decision log, when it lands
    except ImportError:
        choices = None
    if choices is not None:
        for entry in choices.entries(root, decided_by="agent", include_reverted=False):
            if entry.get("status") == "proposal":   # awaiting the person: not decided
                continue
            out.append({"id": str(entry.get("id")), "what": choices.summary_line(entry),
                        "revert": f"core.choices revert {entry.get('id')}"})
    elif notes.is_file():
        out.append({"id": "notes/decisions.md", "what": "the agent's choices, as written in notes/decisions.md",
                    "revert": "edit the choice there and tell the agent"})
    return out


def report(root: Path) -> str:
    rows = decided(root)
    lines = ["## What the AI decided for you", ""]
    if not rows:
        lines.append("Nothing: every decision was yours.")
    for r in rows:
        lines.append(f"- `{r['id']}`: {r['what']}. To revert: {r['revert']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="core.delegation", description="the gate-by-level table, and what the "
                                 "agent decided for the person")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("table", help="the table, as markdown")
    d = sub.add_parser("decided", help="the report section: what the AI decided for you")
    d.add_argument("--root", type=Path, default=None)
    c = sub.add_parser("cell", help="who decides GATE at LEVEL: agent, person, announce, blocker or none")
    c.add_argument("gate", help="a gate id of the table (contracts/delegation.md)")
    c.add_argument("level", help="full, partial or control (auto and hitl read as partial and control)")
    o = sub.add_parser("own-remote", help="exit 0 only when every URL a push to REMOTE writes to is git.remote; "
                       "1: not own, ask the person; 2: cannot tell")
    o.add_argument("project", type=Path)
    o.add_argument("remote", help="a remote name of the project's repository (a URL is refused)")
    args = ap.parse_args(argv)
    if args.command == "table":
        print(render(), end="")
        return 0
    if args.command == "cell":
        try:
            print(cell(args.gate, args.level))
        except KeyError:
            print(f"cell: {args.gate!r} is no gate of the table ({', '.join(GATE_KINDS)})", file=sys.stderr)
            return 2
        except ValueError as exc:
            print(f"cell: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.command == "own-remote":
        from core import scope as sc
        try:
            scope = sc.load(args.project)
        except sc.ScopeError as exc:
            print(f"own-remote: {exc}: not own, ask the person", file=sys.stderr)
            return 2
        why = own_answer_why(args.project)
        if why:
            print(f"own-remote: {why}: not own, ask the person", file=sys.stderr)
            return 2
        urls = push_urls(args.project, args.remote)
        if not urls:
            print(f"own-remote: no push URL can be read for {args.remote!r}: not own, ask the person",
                  file=sys.stderr)
            return 2
        whys = [w for w in (own_remote_why(u, scope) for u in urls) if w]
        if whys:
            print("own-remote: NOT the project's own remote, ask the person before this push: "
                  + "; ".join(whys), file=sys.stderr)
            return 1
        print(f"own-remote: {', '.join(urls)} is git.remote")
        return 0
    from core.paths import project_root
    print(report(Path(args.root) if args.root else project_root()), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
