"""Fast onboarding: fill the scope with sourced proposals, and list every decision.

The person answers only the key questions (playbooks/onboarding.md, step 3). Every other field
the agent fills itself, and each value it writes carries a source and the PROVISIONAL mark, so
the person confirms or corrects the whole list in one pass. The existing gate stays the
backstop: core.scope check exits 0 with PROVISIONAL answers, and the freeze and the delivery
refuse until the person has confirmed each one (core.scope.provisional_in).

Three commands, all under core.scope:

    python3.10 -I bin/aec core.scope draft ROOT [--probe PROBE.json]
    python3.10 -I bin/aec core.scope set ROOT FIELD VALUE --source SOURCE
    python3.10 -I bin/aec core.scope confirm ROOT [FIELD ...] --source "person: ..."
    python3.10 -I bin/aec core.scope list ROOT
    python3.10 -I bin/aec core.scope defaults ROOT

`draft` writes DEFAULTS (the owner's standing policy) into every field that is still
unanswered, in scope.yaml and in budgets.yaml's caps, and, with --probe (the JSON that
core.probe_host printed), the machine facts the probe established. A field that already holds
an answer is never touched. Each value it writes is added to `provisional:` and its source to
`answered:`.

`set` writes one value. VALUE is read as YAML (`false`, `12`, `[a, b]`, a plain string).
FIELD is a scope field (`correctness.tolerances`) or a budgets cap
(`budgets.yaml:per_project.max_iterations`). SOURCE names where the value came from, one of
SOURCE_KINDS, optionally followed by `: detail`:

    person    the person said it; the field leaves `provisional:`
    repo      read in the library's repository (say which file)
    probe     a read-only probe of this host (say which)
    web       a web page; the detail must hold its http(s) URL
    record    a document the owner wrote (an F1-F3a candidate record, a decision)
    policy    the owner's standing policy
    default   a default of this module
    delegated the agent confirmed it in the person's place at the level full (confirm --delegated)

Every kind but `person` makes the value PROVISIONAL. A spend field (core.delegation.SPEND_FIELDS:
the LLM spend, GPU credits, the rental budget, the level budget) takes only a `person` source: no
other kind writes it, not even 0, and `draft` never fills it; it stays open until the person
answers (r280). A field of core.delegation.NEVER_DRAFTED (machine.own_local_card) is the same:
`draft` skips it even when a default or a probe fact offers it, and `set` takes only `person`.
Only `core.scope propose` writes it otherwise, as a mirror of the host's own-card claim
(Project.mirror, core.level_proposal); no gate reads it. The level restart policy
(core.delegation.RESERVED_FIELDS: levels.L2/L3.restart_policy and max_restarts) is reserved too:
only a `person` source sets it, `draft` never fills it, it is never PROVISIONAL, and `core.scope
propose` shows its default for the person's yes (core.level_restart reads it from the frozen scope). A
value the person gave (its recorded
source starts with `person`) is changed only by another `person` value: an agent's proposal
never overwrites the person's answer.

`confirm` records the person's confirmation of PROVISIONAL values as they stand: the named
fields, or every PROVISIONAL one when none is named, leave `provisional:`; SOURCE must be a
`person` source, and the source each value had is kept after it.

`defaults` prints the one item the first question batch after the level carries at `full` and
`partial` (playbooks/onboarding.md, step 3c): every PROVISIONAL value of a field the person keeps
(not in core.delegation.AGENT_MAY), grouped, and the one `confirm` command that a "yes" runs. It
records that the batch was put (notes/defaults-asked.json, with the fields), which core.phase
reads.

`list` prints every field of scope.yaml and every cap of budgets.yaml with its value, its
source and the PROVISIONAL mark, then the gaps of pins.yaml and project.yaml, and a summary
line. It is the full list of decisions the agent shows the person at the end of onboarding.

The files are edited in place, keeping their comments: only the value of a field line changes,
and the `provisional:` and `answered:` blocks are rewritten. If the edited text would not read
back as exactly the intended document, the file is written as plain YAML instead (the comments
are lost; a line on stderr says so). A symlinked scope.yaml or budgets.yaml is refused: the
write would land wherever it points.

Exit codes: 0 done; 2 a usage error, a malformed file, a value outside the schema, a bad
source, or a refused overwrite. Nothing is written on exit 2.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import yaml

from core import scope as sc

POLICY_OPEN_SOURCE = "policy: open-source/permissive only (the core ports no client-private code)"

# The owner's standing defaults, written PROVISIONAL by `draft`: field -> (value, source).
DEFAULTS: dict[str, tuple[object, str]] = {
    "library.out_of_scope": (["everything outside library.workload"],
                             "default: the scope is the named computation only"),
    "delivery.per_target": (False, "default: one delivery for all targets"),
    "delivery.form": ("patch_series", "default: a patch series over the pinned upstream revision"),
    "delivery.upstream_pr": (False, "default: no upstream pull request unless the person asks"),
    "delivery.third_party_compat_layers": (
        False, "default: the project enables AMD's own stack; a third-party CUDA-on-AMD layer is not tried"),
    "verification.allow_not_verified": ([], "default: every target must verify (one target)"),
    "rights.distribution_model": ("upstream licence", "default: the patches carry the upstream licence"),
    "correctness.reference_source": ("cpu", "default: the library's CPU path is the reference"),
    "autonomy.contact": ("this agent session", "default: the person answers in the session"),
    "budgets.iterations": (20, "default: a starting cap, the person tunes it"),
    "optimization.hyperloom": ("none", "default: enablement only, no optimisation"),
    "optimization.metric": ("none", "default: no optimisation, so no metric"),
    "optimization.gain_is_acceptance": (False, "default: a speed-up is not the acceptance"),
    # No default for optimization.level or optimization.attempt (the person's), optimization.budget
    # (spend) or machine.own_local_card (never drafted).
    "optimization.go_threshold": ({"L2": 1.05, "L3": 1.15},
                                  "default: a level is go when its forecast upper bound reaches L2 1.05x, L3 1.15x"),
    "confidentiality.external_llm": (True, POLICY_OPEN_SOURCE),
    "confidentiality.rented_machine": (True, POLICY_OPEN_SOURCE),
    "data.may_leave_host": (True, POLICY_OPEN_SOURCE),
    "machine.shared": (True, "default: a host is shared until the person says it is not"),
    "done.definition": ("verdict 0 reproduced on the Instinct target",
                        "default: the core's verdict, reproduced on the target card"),
}

_CAP_SOURCE = "default: a starting cap, the person tunes it"
DEFAULT_CAPS: dict[str, int] = {
    "per_work_unit.default.max_iterations": 10,
    "per_work_unit.default.max_wall_clock_s": 4 * 3600,
    "per_work_unit.default.max_patch_count": 20,
    "per_work_unit.default.max_diff_lines": 2000,
    "per_project.max_iterations": 200,
    "per_project.max_wall_clock_s": 5 * 24 * 3600,
    "per_project.max_patch_count": 200,
    "per_project.max_diff_lines": 20000,
}

SOURCE_KINDS = ("person", "repo", "probe", "web", "record", "policy", "default", "delegated")
DEFAULTS_ASKED = Path("notes") / "defaults-asked.json"
SPEND_REFUSED = ("{field}: a spend field takes only the person's answer (--source 'person: ...'), "
                 "never a proposal, not even 0; ask the person, or leave it open")
NEVER_DRAFTED_REFUSED = ("{field}: no agent source sets it; it is never drafted or proposed. core.scope "
                         "propose mirrors the host's own-card claim (core.own_card) into it, and the person "
                         "may state it (--source 'person: ...'); no gate reads it")
RESERVED_REFUSED = ("{field}: the level restart policy is the person's only (core.level_restart): no agent "
                    "source sets it, it is never drafted; core.scope propose shows its default for the "
                    "person's yes, or the person states it (--source 'person: ...')")
MIRROR_SOURCE = "probe: core.own_card"     # the one source of a NEVER_DRAFTED mirror (Project.mirror)
_SOURCE = re.compile(r"^(?P<kind>[a-z]+)(?::\s*(?P<detail>.+))?$", re.S)
_URL = re.compile(r"https?://\S+")
_USERINFO = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://[^/\s]*@")   # scheme://user[:pass]@host


class DraftError(ValueError):
    """A refused draft, set or list: nothing was written."""


# ----------------------------------------------------------------- sources

def source_kind(source: str) -> str:
    """The kind of a source string; raises DraftError for a malformed one."""
    if not isinstance(source, str) or "\n" in source:
        raise DraftError("a source is one line of text")
    m = _SOURCE.match(source.strip())
    if not m or m["kind"] not in SOURCE_KINDS:
        raise DraftError(f"source {source!r}: must start with one of {', '.join(SOURCE_KINDS)}, "
                         f"optionally followed by ': detail'")
    if m["kind"] == "web" and not _URL.search(m["detail"] or ""):
        raise DraftError(f"source {source!r}: a web source names its http(s) URL")
    if _USERINFO.search(source):
        raise DraftError("a source URL carries a user or a password; scope.yaml is tracked, "
                         "so name the URL without them")
    return m["kind"]


# ----------------------------------------------------- the files, comments kept

_KEY = re.compile(r"^(?P<ind> *)(?P<key>[A-Za-z_][A-Za-z0-9_]*):(?P<rest>.*)$")
# A one-line value (or none) and its comment. A value on later lines, or a `#` inside a quoted
# value, makes the edit read back wrong, and _render then writes plain YAML instead.
_EMPTY_VALUE = re.compile(r"^(?P<value>[^#]*?)\s*(?P<comment>#.*)?$")


def _flow(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def _edit_values(text: str, updates: dict[str, object]) -> str | None:
    """`text` with each dotted path of `updates` given its new value on its own line, keeping
    the line's comment, or None when a path has no such line."""
    lines = text.split("\n")
    stack: list[tuple[int, str]] = []
    done: set[str] = set()
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#") or stripped.startswith("-"):
            continue
        m = _KEY.match(line)
        if not m:
            continue
        indent = len(m["ind"])
        while stack and stack[-1][0] >= indent:
            stack.pop()
        path = ".".join([k for _, k in stack] + [m["key"]])
        stack.append((indent, m["key"]))
        if path not in updates:
            continue
        v = _EMPTY_VALUE.match(m["rest"])
        if not v:
            return None
        new = f"{m['ind']}{m['key']}: {_flow(updates[path])}"
        if v["comment"]:
            column = line.index(v["comment"], len(m["ind"]) + len(m["key"]) + 1)
            new = new.ljust(column - 1) + " " + v["comment"]
        lines[i] = new
        done.add(path)
    return "\n".join(lines) if done == set(updates) else None


def _drop_block(lines: list[str], key: str) -> int | None:
    """Remove the top-level `key:` entry and its indented or `-` lines; return where it was."""
    for i, line in enumerate(lines):
        if re.match(rf"^{key}:", line):
            j = i + 1
            while j < len(lines) and (lines[j].startswith((" ", "-")) and lines[j].strip()):
                j += 1
            del lines[i:j]
            return i
    return None


def _meta_lines(provisional: list[str], answered: dict[str, str]) -> list[str]:
    out = ["provisional: []"] if not provisional else ["provisional:"] + [f"  - {_flow(p)}" for p in provisional]
    if answered:
        out += ["answered:"] + [f"  {_flow(k)}: {_flow(v)}" for k, v in answered.items()]
    return out


def _edit_scope_text(text: str, updates: dict[str, object], doc: dict) -> str | None:
    edited = _edit_values(text, updates) if updates else text
    if edited is None:
        return None
    lines = edited.split("\n")
    at = _drop_block(lines, "provisional")
    at2 = _drop_block(lines, "answered")
    if at is None:
        at = at2
    if at is None:
        at = next((i + 1 for i, line in enumerate(lines) if line.startswith("schema_version:")), 0)
    lines[at:at] = _meta_lines(doc.get("provisional") or [], doc.get("answered") or {})
    return "\n".join(lines)


def _write(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text if text.endswith("\n") else text + "\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _render(path: Path, old_text: str, edited: str | None, doc: dict) -> str:
    """The text to write: the comment-keeping edit when it reads back as `doc`, else plain YAML."""
    if edited is not None:
        try:
            if yaml.safe_load(edited) == doc:
                return edited
        except yaml.YAMLError:
            pass
    print(f"scope: {path.name} rewritten as plain YAML; its comments are not kept", file=sys.stderr)
    return yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


def _read(path: Path) -> tuple[str, dict]:
    if path.is_symlink():
        raise DraftError(f"{path}: a symlink; refused, the write would land where it points")
    try:
        text = path.read_text(encoding="utf-8")
        doc = yaml.safe_load(text)
    except OSError as exc:
        raise DraftError(f"{path}: cannot be read ({exc.strerror})") from None
    except yaml.YAMLError as exc:
        raise DraftError(f"{path}: not YAML") from exc
    if not isinstance(doc, dict):
        raise DraftError(f"{path}: not a mapping")
    return text, doc


def _get(doc, dotted: str):
    return sc._lookup(doc, dotted)


def _put(doc: dict, dotted: str, value) -> None:
    *head, last = dotted.split(".")
    node = doc
    for key in head:
        node = node.setdefault(key, {})
    node[last] = value


# ------------------------------------------------------------------ the work

class Project:
    """scope.yaml and budgets.yaml of one project, read once, changed in memory, saved once."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.scope_path = self.root / sc.SCOPE_FILE
        self.budgets_path = self.root / sc.BUDGETS_FILE
        self.scope_text, self.scope = _read(self.scope_path)
        try:
            sc.missing_in(self.scope)
            sc.provisional_in(self.scope, self.root)
        except sc.ScopeError as exc:
            raise DraftError(str(exc)) from None
        self.budgets_text, self.budgets = (None, None)
        if self.budgets_path.exists() or self.budgets_path.is_symlink():
            self.budgets_text, self.budgets = _read(self.budgets_path)
        self.scope_updates: dict[str, object] = {}
        self.budget_updates: dict[str, object] = {}

    @property
    def provisional(self) -> list[str]:
        return list(self.scope.get("provisional") or [])

    @property
    def answered(self) -> dict[str, str]:
        return dict(self.scope.get("answered") or {})

    def value(self, field: str):
        if field.startswith(sc.BUDGETS_PREFIX):
            return _get(self.budgets, field[len(sc.BUDGETS_PREFIX):]) if self.budgets is not None else None
        return _get(self.scope, field)

    def is_unanswered(self, field: str) -> bool:
        if field.startswith(sc.BUDGETS_PREFIX):
            return not sc._answered_cap(self.value(field))
        return sc._unanswered(field, self.value(field))

    def put(self, field: str, value, source: str) -> None:
        kind = source_kind(source)
        given = self.answered.get(field, "")
        # An answer with no recorded source (written by hand, by an older onboarding, by
        # import-record) is the person's, as `list` shows it. An agent source may then only
        # record where the SAME value came from; it never changes it.
        unsourced = given in (None, "") and not self.is_unanswered(field)
        if kind != "person" and (_persons(given) or (unsourced and self.value(field) != value)):
            raise DraftError(f"{field}: the person answered it ({given or 'no source recorded'}); "
                             f"only the person changes it")
        if kind != "person" and unsourced:
            # The same value, sourced: the answer stays the person's (not PROVISIONAL, still
            # protected; the recorded text does not parse as an agent kind), the source is added.
            answered = self.answered
            answered[field] = f"person (no source recorded); also {source.strip()}"
            self.scope["answered"] = answered
            return
        from core.delegation import NEVER_DRAFTED, RESERVED_FIELDS, SPEND_FIELDS
        if field in SPEND_FIELDS and kind != "person":
            raise DraftError(SPEND_REFUSED.format(field=field))
        if field in RESERVED_FIELDS and kind != "person":
            raise DraftError(RESERVED_REFUSED.format(field=field))
        if field in NEVER_DRAFTED and kind != "person":
            raise DraftError(NEVER_DRAFTED_REFUSED.format(field=field))
        if field.startswith(sc.BUDGETS_PREFIX):
            cap = field[len(sc.BUDGETS_PREFIX):]
            if cap not in DEFAULT_CAPS:
                raise DraftError(f"{field}: not a cap of budgets.yaml ({', '.join(DEFAULT_CAPS)})")
            if self.budgets is None:
                raise DraftError(f"{self.budgets_path}: missing")
            if not sc._answered_cap(value):
                raise DraftError(f"{field}: a cap is a non-negative integer")
            _put(self.budgets, cap, value)
            self.budget_updates[cap] = value
        else:
            if field not in sc.FIELDS and field not in sc.RESTART_FIELDS:
                raise DraftError(f"{field}: not a field of scope.yaml")
            if sc._unanswered(field, value):
                raise DraftError(f"{field}: {value!r} is no answer; write what settles it, or leave it open")
            # Fail closed, as from_record does: any @ ? # (an scp-style user@host too).
            if field in ("library.repository", "git.remote") and isinstance(value, str) \
                    and any(c in value for c in "@?#"):
                raise DraftError(f"{field}: carries a user, a password, a query or a fragment; "
                                 f"scope.yaml is tracked, so write the remote without them")
            _put(self.scope, field, value)
            self.scope_updates[field] = value
        answered = self.answered
        answered[field] = source.strip()
        self.scope["answered"] = answered
        provisional = [p for p in self.provisional if p != field]
        if kind != "person":
            provisional.append(field)
        self.scope["provisional"] = provisional

    def mirror(self, field: str, value, source: str) -> None:
        """Mirror a host fact into a NEVER_DRAFTED field: machine.own_local_card from the own-card
        claim reader (core.level_proposal), a bool, with a `probe: core.own_card: FACTS` source. It
        is no answer and no proposal: it stays outside `provisional:` (so the scope is complete
        without a question and the freeze takes it), it never replaces the person's answer, and no
        gate reads it, the gates read the claim itself each time."""
        from core.delegation import NEVER_DRAFTED
        if field not in NEVER_DRAFTED:
            raise DraftError(f"{field}: only {', '.join(NEVER_DRAFTED)} takes a mirror of a host fact")
        if not isinstance(value, bool):
            raise DraftError(f"{field}: a mirror is true or false, not {value!r}")
        if not (isinstance(source, str) and source.startswith(MIRROR_SOURCE + ": ") and source.strip() == source
                and "\n" not in source and "\r" not in source):
            raise DraftError(f"{field}: a mirror's source is '{MIRROR_SOURCE}: FACTS', on one line")
        given = self.answered.get(field, "")
        if _persons(given) or (given in (None, "") and not self.is_unanswered(field)):
            raise DraftError(f"{field}: the person answered it ({given or 'no source recorded'}); "
                             f"a mirror never replaces it")
        _put(self.scope, field, value)
        self.scope_updates[field] = value
        answered = self.answered
        answered[field] = source
        self.scope["answered"] = answered
        self.scope["provisional"] = [p for p in self.provisional if p != field]

    def save(self) -> None:
        try:
            sc.missing_in(self.scope)
            sc.provisional_in(self.scope, self.root)
        except sc.ScopeError as exc:
            raise DraftError(str(exc)) from None
        scope_text = _render(self.scope_path, self.scope_text,
                             _edit_scope_text(self.scope_text, self.scope_updates, self.scope), self.scope)
        budgets_text = None
        if self.budget_updates:
            budgets_text = _render(self.budgets_path, self.budgets_text,
                                   _edit_values(self.budgets_text, self.budget_updates), self.budgets)
        if budgets_text is not None:
            _write(self.budgets_path, budgets_text)
        _write(self.scope_path, scope_text)


def _persons(given) -> bool:
    """Whether a recorded source protects its value as the person's. Fails closed: only a source
    whose prefix names an agent kind is not the person's; one that does not parse (hand-edited,
    not a string) is treated as the person's. No source recorded is no answer to protect."""
    if given in (None, ""):
        return False
    m = _SOURCE.match(given.strip()) if isinstance(given, str) else None
    return not (m and m["kind"] in SOURCE_KINDS and m["kind"] != "person")


def probe_facts(probe: dict) -> dict[str, tuple[bool, str]]:
    """machine.* facts a core.probe_host report establishes: field -> (value, source).
    A section that is not probed, timed out or unrecognised gives nothing."""
    out: dict[str, tuple[bool, str]] = {}
    sudo = (probe.get("sudo") or {}).get("status")
    if sudo in ("passwordless", "password_required", "absent"):
        out["machine.sudo"] = (sudo == "passwordless", f"probe: core.probe_host --tools, sudo {sudo}")
    containers = probe.get("containers") or {}
    tools = {k: v for k, v in containers.items() if k in ("docker", "podman") and isinstance(v, dict)}
    if tools and all(isinstance(v.get("present"), bool) for v in tools.values()):
        present = sorted(k for k, v in tools.items() if v["present"])
        out["machine.containers"] = (bool(present), "probe: core.probe_host --tools, "
                                     + (f"{', '.join(present)} present" if present else "no docker, no podman"))
    remote = (probe.get("remote") or {}).get("status")
    if remote == "reachable":
        out["machine.network"] = (True, "probe: core.probe_host --remote, the git remote answered")
    return out


def draft(root: Path, probe: dict | None = None) -> list[str]:
    """Fill every unanswered field that has a default or a probe fact; return the fields written."""
    from core.delegation import NEVER_DRAFTED
    project = Project(root)
    written = []
    facts = probe_facts(probe) if probe else {}
    for field, (value, source) in list(facts.items()) + list(DEFAULTS.items()):
        if field in written or field in NEVER_DRAFTED or not project.is_unanswered(field):
            continue
        if field == "verification.allow_not_verified" and len(project.value("targets") or []) > 1:
            continue    # with several targets, which may stay unverified is the person's
        project.put(field, value, source)
        written.append(field)
    if project.budgets is not None:
        for cap, value in DEFAULT_CAPS.items():
            field = sc.BUDGETS_PREFIX + cap
            if project.is_unanswered(field):
                project.put(field, value, _CAP_SOURCE)
                written.append(field)
    project.save()
    return written


def set_field(root: Path, field: str, value, source: str) -> None:
    project = Project(root)
    project.put(field, value, source)
    project.save()


def delegated_source(root: Path) -> str:
    """The source a value confirmed in the person's place carries: the level full, and the
    person's set_autonomy_mode that chose it. DraftError when the level is not full."""
    from core import autonomy
    try:
        state = autonomy.current(Path(root))
    except autonomy.SwitchError as exc:
        raise DraftError(f"--delegated: the delegation level cannot be read ({exc})") from None
    if state.get("mode") != "full":
        raise DraftError(f"--delegated confirms in the person's place only at the delegation level full; "
                         f"it is {state.get('mode')} ({state.get('source')}): the person confirms")
    return f"delegated: level full, set by {state.get('decided_by')} at {state.get('at')}"


def confirm(root: Path, fields: list[str], source: str | None = None, *, delegated: bool = False) -> list[str]:
    """The person confirms PROVISIONAL values as they stand: each named field (every PROVISIONAL
    one when none is named) leaves `provisional:`, its source becomes `source` plus the source it
    had. Returns the fields confirmed.

    delegated: the agent confirms in the person's place, at the delegation level full only
    (core.delegation, gate scope-provisional); the source is delegated_source()'s, and a field
    outside the allowlist core.delegation.AGENT_MAY (every field but the technical ones: money and
    every cap, access, machine sharing, grants, rights, outside recipients)
    is refused: with no field named, every PROVISIONAL one but those."""
    from core.delegation import AGENT_MAY
    project = Project(root)
    pending = project.provisional
    if delegated:
        if source is not None:
            raise DraftError("--delegated writes its own source; give no --source")
        source = delegated_source(root)
        kept = [f for f in fields if f not in AGENT_MAY]
        if kept:
            raise DraftError(f"no level confirms {', '.join(kept)} in the person's place: the person confirms it")
        chosen = fields or [f for f in pending if f in AGENT_MAY]
    else:
        if source is None or source_kind(source) != "person":
            raise DraftError("only the person confirms: the source starts with 'person'")
        chosen = fields or pending
    stray = [f for f in chosen if f not in pending]
    if stray:
        raise DraftError(f"not PROVISIONAL: {', '.join(stray)}")
    answered = project.answered
    for field in chosen:
        if project.is_unanswered(field):
            raise DraftError(f"{field}: holds no answer to confirm; set it")
        was = answered.get(field)
        answered[field] = source.strip() + (f" (confirmed; was {was})" if was else " (confirmed)")
    project.scope["answered"] = answered
    project.scope["provisional"] = [f for f in pending if f not in chosen]
    project.save()
    return list(chosen)


def decisions(root: Path) -> list[tuple[str, object, str, bool]]:
    """(field, value, source, provisional) for every scope field and budgets cap, in order;
    an unanswered field has value None."""
    project = Project(root)
    provisional = set(project.provisional)
    answered = project.answered
    fields = list(sc.FIELDS) + [f for f in sc.RESTART_FIELDS if not project.is_unanswered(f)]  # optional: when set
    fields += [sc.BUDGETS_PREFIX + c for c in DEFAULT_CAPS] if project.budgets is not None else []
    out = []
    for field in fields:
        value = None if project.is_unanswered(field) else project.value(field)
        out.append((field, value, answered.get(field, ""), field in provisional))
    return out


DEFAULT_GROUPS = (
    ("caps", ("budgets.yaml:", "budgets.")),
    ("rights and licence", ("rights.", "library.revision")),
    ("what leaves the host", ("confidentiality.", "data.")),
    ("delivery", ("delivery.",)),
    ("done", ("done.", "verification.")),
)


def person_defaults(root: Path) -> list[str]:
    """The PROVISIONAL values of fields the person keeps at every level (not in AGENT_MAY): the
    budgets.yaml caps and every person-only scope field the agent proposed, less the fields of a
    level proposal not yet accepted (core.level_proposal): that item asks them."""
    from core.delegation import AGENT_MAY
    from core.level_proposal import proposed_fields
    pending = set(proposed_fields(root))
    return [f for f in Project(root).provisional if f not in AGENT_MAY and f not in pending]


def _group(field: str) -> str:
    for name, prefixes in DEFAULT_GROUPS:
        if any(field.startswith(p) for p in prefixes):
            return name
    return "other"


def defaults_item(root: Path) -> tuple[str, list[str]]:
    """(the batch item, its fields): the person-only PROVISIONAL defaults, grouped, and the one
    confirm command a "yes" runs. Empty text and no fields when none is left."""
    fields = person_defaults(root)
    if not fields:
        return "", []
    project = Project(root)
    groups: dict[str, list[str]] = {}
    for field in fields:
        groups.setdefault(_group(field), []).append(f"{field} = {_flow(project.value(field))}")
    order = [n for n, _ in DEFAULT_GROUPS] + ["other"]
    lines = ["The defaults below are proposed for your fields; reply 'yes' to confirm all, "
             "or name the ones to change."]
    lines += [f"  {name}: " + "; ".join(groups[name]) for name in order if name in groups]
    lines.append("On 'yes' (with the person's words quoted): python3.10 -I CORE/bin/aec core.scope confirm "
                 f"{root} {' '.join(fields)} --source 'person: \"yes\" to the defaults'")
    return "\n".join(lines), fields


def record_defaults_asked(root: Path, fields: list[str]) -> None:
    path = Path(root) / DEFAULTS_ASKED
    path.parent.mkdir(parents=True, exist_ok=True)
    _write(path, json.dumps({"at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                             "fields": fields}, indent=2) + "\n")


def defaults_asked(root: Path) -> list[str]:
    """The fields the recorded defaults item named; [] when it was never put or cannot be read."""
    try:
        doc = json.loads((Path(root) / DEFAULTS_ASKED).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    fields = doc.get("fields") if isinstance(doc, dict) else None
    return [f for f in fields if isinstance(f, str)] if isinstance(fields, list) else []


def format_decisions(root: Path) -> str:
    rows = decisions(root)
    width = max(len(f) for f, *_ in rows)
    lines = []
    for field, value, source, prov in rows:
        if value is None:
            shown, src = "UNANSWERED", ""
        else:
            shown = _flow(value)
            src = source or "person (no source recorded)"
        mark = "  PROVISIONAL" if prov and value is not None else ""
        lines.append(f"  {field.ljust(width)}  {shown}  [{src}]{mark}" if src else f"  {field.ljust(width)}  {shown}")
    others = sc.questionnaire_gaps(root)
    others = [g for g in others if not g.startswith(sc.BUDGETS_FILE + " ")] + sc.test_surface_gaps(root) + sc.allowance_gaps(root)
    lines += [f"  {g}" for g in others]
    n_open = sum(1 for _, v, _, _ in rows if v is None) + len(others)
    n_prov = sum(1 for _, v, _, p in rows if p and v is not None)
    n_person = sum(1 for _, v, _, p in rows if v is not None and not p)
    head = [f"scope decisions: {len(rows)} fields, {n_person} the person's, {n_prov} PROVISIONAL, "
            f"{n_open} open"]
    # G2: the tolerance decides what counts as a correct port, so it is read first.
    tol = next(r for r in rows if r[0] == "correctness.tolerances")
    if tol[1] is None:
        head.append("  CHECK FIRST  correctness.tolerances is UNANSWERED: it decides what counts as a correct port")
    else:
        head.append(f"  CHECK FIRST  correctness.tolerances = {_flow(tol[1])}  [{tol[2] or 'person (no source recorded)'}]"
                    + ("  PROVISIONAL" if tol[3] else "") + ": it decides what counts as a correct port")
    # G1: who confirmed is the words recorded with each `person` source; the core cannot verify them.
    head.append("  A [person: ...] source quotes the words recorded for the person's answer or confirmation. The core "
                "cannot tell a source the person gave from one an agent wrote as `person`: read those lines too.")
    return "\n".join(head + lines)


# ------------------------------------------------------------------- CLI

def add_parsers(sub) -> None:
    d = sub.add_parser("draft", help="fill unanswered fields with the standing defaults, PROVISIONAL")
    d.add_argument("root", type=Path)
    d.add_argument("--probe", type=Path, help="the JSON core.probe_host printed")
    s = sub.add_parser("set", help="write one value with its source")
    s.add_argument("root", type=Path)
    s.add_argument("field")
    s.add_argument("value")
    s.add_argument("--source", required=True)
    c = sub.add_parser("confirm", help="the person confirms PROVISIONAL values as they stand")
    c.add_argument("root", type=Path)
    c.add_argument("fields", nargs="*", help="the fields to confirm; none: every PROVISIONAL one")
    c.add_argument("--source", default=None, help="person: DETAIL")
    c.add_argument("--delegated", action="store_true",
                   help="the agent confirms in the person's place: only at the delegation level full, "
                        "never a money, access or outside-recipient field (contracts/delegation.md)")
    li = sub.add_parser("list", help="every field, its value, its source, PROVISIONAL marked")
    li.add_argument("root", type=Path)
    df = sub.add_parser("defaults", help="the one batch item: the person-only PROVISIONAL defaults, "
                                         "confirmed by one 'yes' (full and partial)")
    df.add_argument("root", type=Path)


def run(args) -> int:
    try:
        if args.cmd == "draft":
            probe = None
            if args.probe is not None:
                try:
                    probe = json.loads(args.probe.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    raise DraftError(f"{args.probe}: not a core.probe_host report ({exc})") from None
                if not isinstance(probe, dict):
                    raise DraftError(f"{args.probe}: not a core.probe_host report")
            written = draft(args.root, probe)
            print(f"scope: drafted {len(written)} field(s), each PROVISIONAL with its source")
            for field in written:
                print(f"  {field}")
            return 0
        if args.cmd == "set":
            try:
                value = yaml.safe_load(args.value)
            except yaml.YAMLError:
                raise DraftError(f"{args.field}: the value is not YAML") from None
            if isinstance(value, (datetime.date, datetime.datetime)):
                value = args.value.strip()     # a date stays the text the person gave; scope.yaml holds no date type
            set_field(args.root, args.field, value, args.source)
            kind = source_kind(args.source)
            print(f"scope: {args.field} = {_flow(value)} [{args.source.strip()}]"
                  + ("" if kind == "person" else " PROVISIONAL"))
            return 0
        if args.cmd == "confirm":
            done = confirm(args.root, args.fields, args.source, delegated=args.delegated)
            left = len(Project(args.root).provisional)
            who = "the agent, at the level full," if args.delegated else "the person"
            print(f"scope: {who} confirmed {len(done)} value(s); {left} PROVISIONAL left")
            return 0
        if args.cmd == "defaults":
            text, fields = defaults_item(args.root)
            if not fields:
                print("scope: no person-only PROVISIONAL default is left")
                return 0
            record_defaults_asked(args.root, fields)
            print(text)
            return 0
        print(format_decisions(args.root))
        return 0
    except DraftError as exc:
        print(f"scope: refused: {exc}", file=sys.stderr)
        return 2
