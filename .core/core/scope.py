"""The onboarding scope: the human's answers, and whether they are complete.

`scope.yaml` in the enablement project (schema `scope.v1`,
contracts/scope.schema.json) holds one answer per field of spec section 7.
Every later phase refuses to start while a field is unanswered.

A field is every schema property that is not itself an object with
properties (FIELDS, in schema order). It is **unanswered** when it is absent
or null, when it is a blank string or the string `unknown` (an unknown fact
is no answer: the agent asks or probes instead of guessing), and, for
`targets` only, when the list is empty, and, for `optimization.budget` only,
when the mapping is empty. `false`, `0` and an empty list are answers.

The port levels (plan 2026-12-11): `optimization.level` (L1, L2 or L3) is
always required. When it is exactly L1, the fields only the higher levels use
(LEVEL_EXEMPT: optimization.go_threshold, optimization.attempt,
optimization.budget, machine.own_local_card) count as answered, so an L1
project is not sent back to onboarding for them. `level_answers` reads the five.

Two passes: the schema checks the shape (types, enums, no unknown key) and
raises ScopeError on any violation; then `missing_in` lists the unanswered
fields.

Import from an F1-F3a candidate record (docs/reference/f1-f3a-candidate-record.md):
`from_record` copies only the fields the two share, by RECORD_MAP, and leaves
everything else unanswered, never defaulted, so `check` still lists it:

    record                          scope
    repository                      library.repository
    revision                        library.revision
    workload                        library.workload
    constraints.distribution_model  rights.distribution_model
    constraints.gpu_budget_usd      not carried: budgets.gpu_credits stays null, a
                                    note on stderr names the record's figure; money is
                                    the person's own answer (r280)
    constraints.hyperloom_required  optimization.hyperloom  (true -> required;
                                    false stays open: it may be wanted or none)
    optimization_metric             optimization.metric
    reference                       correctness.reference_source  (only when it
                                    names exactly one of cpu, cuda, analytical)
    quality_gate                    correctness.tolerances

The record's `target_gpu` is free text naming one card; the scope's `targets`
is a list of target-profile ids, so it is never copied. The record says
nothing about delivery, verification, autonomy, confidentiality, data,
machine, git or handoff; those stay unanswered. A value `unknown` or blank is
never copied.

CLI:

    python3.10 -I bin/aec core.scope check [ROOT]
    python3.10 -I bin/aec core.scope import-record RECORD.yaml
    python3.10 -I bin/aec core.scope draft|set|confirm|list|defaults ROOT ...   (fast onboarding, core/scope_draft.py)

`check`: ROOT defaults to the project resolved by core.paths. It checks
scope.yaml, and the caps of budgets.yaml and the pins of pins.yaml
(questionnaire_gaps), project.yaml's test_surface (test_surface_gaps), and that
verification.allow_not_verified names only targets (allowance_gaps). Exit 0 complete,
1 incomplete (one `  <field>: unanswered` line per field on stderr), 2
malformed, unreadable or no project. `import-record` prints the imported
scope as YAML on stdout (exit 0), or exits 2 on a malformed record.
"""
from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

import jsonschema
import yaml

from core.messages import schema_problem, yaml_problem
from core.paths import CORE_ROOT, ProjectNotFoundError, project_root

SCHEMA_PATH = CORE_ROOT / "contracts" / "scope.schema.json"
SCOPE_FILE = "scope.yaml"
SCHEMA_VERSION = "scope.v1"
NON_EMPTY_LISTS = ("targets",)
# Answered only by a non-empty mapping: a budget keyed by no level grants nothing.
NON_EMPTY_MAPS = ("optimization.budget",)
# The port levels (plan 2026-12-11): the level, and the fields only L2 and L3 need.
LEVEL_FIELD = "optimization.level"
LEVEL_EXEMPT = ("optimization.go_threshold", "optimization.attempt", "optimization.budget",
                "machine.own_local_card")
LEVEL_KEYS = {"level": LEVEL_FIELD, "go_threshold": "optimization.go_threshold",
              "attempt": "optimization.attempt", "budget": "optimization.budget",
              "own_local_card": "machine.own_local_card"}
REFERENCE_SOURCES = ("cpu", "cuda", "analytical")


class ScopeError(ValueError):
    """The scope or a record is unreadable or has the wrong shape."""


def _schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


# Top-level keys about the answers, not answers themselves.
META_KEYS = ("schema_version", "provisional", "answered")
BUDGETS_PREFIX = "budgets.yaml:"


# Fields the core gives a default for: never unanswered, so never a stop for the person (the L3
# portfolio's settings, core.portfolio.DEFAULTS; orchestrator 2, 2026-12-16).
OPTIONAL_FIELDS = ("optimization.portfolio", "levels")

# The restart policy of each level (core.level_restart, the owner's decision of 2026-12-18): optional
# (each unset key takes the default, manual and 2), and reserved -- only a `person` source sets it
# (core.scope_draft.Project.put), it is never drafted, never PROVISIONAL (provisional_in refuses a path
# outside FIELDS), and the reader takes it from the frozen scope only.
RESTART_LEVELS = ("L2", "L3")
RESTART_FIELDS = tuple(f"levels.{lv}.{key}" for lv in RESTART_LEVELS for key in ("restart_policy", "max_restarts"))


def _fields(node: dict, prefix: str = "") -> list[str]:
    out = []
    for name, sub in node.get("properties", {}).items():
        if not prefix and name in META_KEYS:
            continue
        if f"{prefix}{name}" in OPTIONAL_FIELDS:
            continue
        if "properties" in sub:
            out += _fields(sub, f"{prefix}{name}.")
        else:
            out.append(f"{prefix}{name}")
    return out


FIELDS: tuple[str, ...] = tuple(_fields(_schema()))


def _lookup(doc: dict, path: str):
    node = doc
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _unanswered(field: str, value) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip().lower() in ("", "unknown"):
        return True
    if field in NON_EMPTY_MAPS and isinstance(value, dict) and not value:
        return True
    return field in NON_EMPTY_LISTS and isinstance(value, list) and not value


def _validate(doc, schema: dict, what: str) -> None:
    errors = sorted(jsonschema.Draft7Validator(schema).iter_errors(doc), key=lambda e: list(e.path))
    if errors:
        raise ScopeError("; ".join(
            f"{what}{'.' if e.path else ''}{'.'.join(str(p) for p in e.path)}: {schema_problem(e)}"
            for e in errors))


def missing_in(doc) -> list[str]:
    """Unanswered fields of a parsed scope, in schema order. Raises
    ScopeError when the document does not have the scope's shape.

    The fields of the higher levels (LEVEL_EXEMPT) count as answered when
    optimization.level is exactly L1, so an L1 project is not sent back to
    onboarding by fields it will never use. The level itself is always
    required: an absent or null level exempts nothing."""
    _validate(doc, _schema(), "scope")
    exempt = LEVEL_EXEMPT if _lookup(doc, LEVEL_FIELD) == "L1" else ()
    return [f for f in FIELDS if f not in exempt and _unanswered(f, _lookup(doc, f))]


def level_answers(doc) -> dict:
    """{level, go_threshold, attempt, budget, own_local_card} of a parsed scope; an
    unanswered value (absent, null, blank, an empty budget) reads as None.
    It reads and does not validate: missing_in checks the shape."""
    out = {}
    for key, field in LEVEL_KEYS.items():
        value = _lookup(doc, field)
        out[key] = None if _unanswered(field, value) else value
    return out


def _has(doc, dotted: str) -> bool:
    node = doc
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return False
        node = node[key]
    return True


def provisional_in(doc, root: Path | None = None) -> list[str]:
    """The PROVISIONAL answers of a parsed scope: the paths in its top-level `provisional:` list,
    each a field of scope.yaml or, as `budgets.yaml:<dotted>`, of budgets.yaml. Raises ScopeError
    when the list is not a list of paths, or a path names no field of its file: a typo must not
    hide a proposal."""
    value = doc.get("provisional") if isinstance(doc, dict) else None
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(p, str) and p.strip() for p in value):
        raise ScopeError("scope: provisional must be a list of field paths")
    budgets = None
    out = []
    for path in value:
        if path.startswith(BUDGETS_PREFIX):
            if budgets is None:
                budgets, problem = _read_yaml(Path(root) / BUDGETS_FILE) if root is not None else (None, "no root")
                if problem:
                    raise ScopeError(f"scope: provisional {path!r}: budgets.yaml {problem}")
            if not _has(budgets, path[len(BUDGETS_PREFIX):]):
                raise ScopeError(f"scope: provisional {path!r} names no field of budgets.yaml")
        elif path not in FIELDS:
            raise ScopeError(f"scope: provisional {path!r} names no field of scope.yaml")
        out.append(path)
    return out


def provisional(root: Path) -> list[str]:
    """The PROVISIONAL answers of <root>/scope.yaml (see provisional_in)."""
    return provisional_in(load(root), root)


def load(root: Path) -> dict:
    path = Path(root) / SCOPE_FILE
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ScopeError(f"{path}: cannot be read ({exc.strerror})") from None
    except yaml.YAMLError as exc:
        raise ScopeError(f"{path}: {yaml_problem(exc)}") from None
    return doc


def load_frozen(root: Path) -> dict:
    """The scope a verified freeze recorded: every level read of scope.yaml (budget, go_threshold,
    attempt, the portfolio settings, the restart policy) goes through here (review 46's F1 on r431).

    The freeze is verified, never warned about: core.frozen.freeze_links over HEAD must hold (the
    first freeze, then only the person's re-freezes, each bound to its decision), the freeze
    artifact on disk must be the one its last link committed, and scope.yaml's bytes, read once,
    must be the ones that link's scope_hash names; those same bytes are parsed. An agent that edits
    scope.yaml and recomputes scope_hash in the artifact (on disk or in a commit of its own) breaks
    the history or the artifact and is refused here. A history rewritten whole - scope.yaml and a
    first freeze over it made again, or a link put on the pushed refs_commit with a scope_hash of
    its own - holds locally, so the link the scope is read from must also be pushed: an ancestor of
    the tracking ref of HEAD's branch, the same anchor core.frozen.assert_frozen checks
    (core.frozen.pushed_problems). Raises ScopeError naming why: no freeze, a freeze that does not
    hold or is not pushed, a scope that is not the frozen one, or one that cannot be read. The way
    out is to restore scope.yaml, or the person's re-freeze (core.frozen approve-refreeze), pushed."""
    import hashlib

    from core import frozen
    root = Path(root)
    way_out = ("a level reads its scope only through a verified freeze: restore scope.yaml, or record the "
               "person's re-freeze (core.frozen approve-refreeze, then freeze --refreeze), pushed")
    try:
        try:
            commit, payload = frozen.verified_link(root)   # the history, the pushed anchor, the artifact
        except frozen.FrozenError as exc:
            raise ScopeError(f"{SCOPE_FILE}: {exc}; {way_out}") from None
        want = payload.get("scope_hash")
        if not isinstance(want, str):
            raise ScopeError(f"{SCOPE_FILE}: the freeze at {commit[:12]} records no scope_hash; {way_out}")
        path = root / SCOPE_FILE
        if path.is_symlink():
            raise ScopeError(f"{SCOPE_FILE}: a link, not the file the freeze recorded; {way_out}")
        data = path.read_bytes()
    except ScopeError:
        raise
    except Exception as exc:  # noqa: BLE001 - a freeze that cannot be verified is no freeze to read from
        raise ScopeError(f"{SCOPE_FILE}: the freeze cannot be verified ({type(exc).__name__}: {exc}); "
                         f"{way_out}") from None
    now = "sha256:" + hashlib.sha256(data).hexdigest()
    if now != want:
        raise ScopeError(f"{SCOPE_FILE} is not the one the freeze recorded ({now[:19]}..., frozen {want[:19]}...); "
                         f"{way_out}")
    try:
        doc = yaml.safe_load(data.decode("utf-8"))
    except UnicodeDecodeError:
        raise ScopeError(f"{SCOPE_FILE}: the frozen scope is not UTF-8") from None
    except yaml.YAMLError as exc:
        raise ScopeError(f"{SCOPE_FILE}: {yaml_problem(exc)}") from None
    return doc if isinstance(doc, dict) else {}


def missing(root: Path) -> list[str]:
    """Unanswered fields of <root>/scope.yaml. Raises ScopeError when it is
    missing, unreadable or malformed."""
    return missing_in(load(root))


# ------------------------------------------------------- the other answers

BUDGETS_FILE = "budgets.yaml"
PINS_FILE = "pins.yaml"
_CAP_SCOPES = ("per_work_unit.default", "per_project")


def _read_yaml(path: Path):
    """(document, problem): a problem is a short reason the file is not an answer."""
    if path.is_symlink():
        return None, "a symlink, never an answer: the file itself must hold the values"
    if not path.is_file():
        return None, "missing"
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")), None
    except (OSError, UnicodeDecodeError):
        return None, "cannot be read"
    except yaml.YAMLError as exc:
        return None, yaml_problem(exc)


def _answered_cap(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def questionnaire_gaps(root: Path) -> list[str]:
    """The unanswered parts of budgets.yaml and pins.yaml, one line each.

    budgets.yaml: every cap of per_work_unit.default and per_project
    (core.state.CAP_KEYS) set to a non-negative integer, never null and never
    absent. pins.yaml: core.pins.validate finds nothing. The person answers
    them at onboarding; nothing here supplies a default.
    """
    from core.pins import validate
    from core.state import CAP_KEYS

    root = Path(root)
    gaps: list[str] = []
    doc, problem = _read_yaml(root / BUDGETS_FILE)
    if problem:
        gaps.append(f"{BUDGETS_FILE}: {problem}")
    else:
        for where in _CAP_SCOPES:
            node = doc
            for part in where.split("."):
                node = node.get(part) if isinstance(node, dict) else None
            for cap in CAP_KEYS.values():
                value = node.get(cap) if isinstance(node, dict) else None
                if not _answered_cap(value):
                    gaps.append(f"{BUDGETS_FILE} {where}.{cap}: unanswered")
    doc, problem = _read_yaml(root / PINS_FILE)
    if problem:
        gaps.append(f"{PINS_FILE}: {problem}")
    else:
        gaps += [f"{PINS_FILE}: {p}" for p in validate(doc)]
    return gaps


def test_surface_gaps(root: Path) -> list[str]:
    """project.yaml's test_surface, missing or empty, as an unanswered item: the weakening gate
    refuses without it (core.weakening.surface), so a fresh project is told here first."""
    from core.weakening.surface import surface_problems

    doc, problem = _read_yaml(Path(root) / "project.yaml")
    if problem:
        return [f"project.yaml: {problem}"]
    value = doc.get("test_surface") if isinstance(doc, dict) else None
    if value is not None and not isinstance(value, list):
        return ["project.yaml test_surface: not a list of globs"]
    return [f"project.yaml test_surface: {p}" for p in surface_problems(value or [])]


COMMON_TARGET = "common"


def allowance_gaps(root: Path) -> list[str]:
    """verification.allow_not_verified entries that are not targets of the project.

    The field names TARGETS whose cells may stay not verified, so that a run that verified the
    other targets ends pass_partial; it never names a gate, a cell or `common`. An entry must be
    in scope.yaml's `targets` and, once project.yaml lists targets, there too: the verdict
    refuses anything else, but only at the end of a run, so the scope check says it first. A gate
    name is told as such ("bench is a gate; this field takes targets"), the commonest slip.
    Unreadable files are other checks' problems; an unanswered or empty field has no gap."""
    doc, problem = _read_yaml(Path(root) / SCOPE_FILE)
    if problem or not isinstance(doc, dict):
        return []
    verification = doc.get("verification")
    value = verification.get("allow_not_verified") if isinstance(verification, dict) else None
    if not isinstance(value, list) or not value:
        return []
    targets = [t for t in (doc.get("targets") or []) if isinstance(t, str)]
    project, problem = _read_yaml(Path(root) / "project.yaml")
    project_targets = None
    if not problem and isinstance(project, dict) and isinstance(project.get("targets"), list):
        listed = [t for t in project["targets"] if isinstance(t, str)]
        project_targets = listed or None  # the template's [~] lists none yet
    try:
        from core.loop.gates import GatesError, load_registry
        gates = set(load_registry()["gates"])
    except (ImportError, GatesError):
        gates = set()
    known = ", ".join(targets) or "none yet"
    out = []
    for entry in value:
        field = f"scope.yaml verification.allow_not_verified: {entry!r}"
        if entry == COMMON_TARGET:
            out.append(f"{field} is never allowed: the common cells are every target's, so they "
                       f"must be green; this field takes targets ({known})")
        elif entry in gates and entry not in targets:
            out.append(f"{field} -- {entry} is a gate; this field takes targets ({known}), and "
                       f"names a whole target whose cells may stay not verified")
        elif entry not in targets:
            out.append(f"{field} is not one of the scope's targets ({known})")
        elif project_targets is not None and entry not in project_targets:
            out.append(f"{field} is not one of project.yaml's targets ({', '.join(project_targets)})")
    return out


# ------------------------------------------------------------- record import

_TEXT = {"type": ["string", "null"]}
_OPEN = {}  # any value: carried by the record, not read by the import
RECORD_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "candidate_id": _OPEN, "project": _OPEN, "repository": _TEXT, "revision": _TEXT,
        "workload": _TEXT, "commercial_context": _OPEN, "proposed_amd_function": _OPEN,
        "target_gpu": _OPEN,
        "constraints": {
            "type": ["object", "null"],
            "additionalProperties": False,
            "properties": {
                "workdays": _OPEN,
                "gpu_budget_usd": {"type": ["number", "string", "null"]},
                "hyperloom_required": {"type": ["boolean", "string", "null"]},
                "distribution_model": _TEXT,
            },
        },
        "filters": _OPEN, "minimal_poc": _OPEN, "reference": _TEXT, "quality_gate": _TEXT,
        "optimization_metric": _TEXT, "f1_experiment": _OPEN, "critical_unknowns": _OPEN,
        "next_test": _OPEN, "final_decision": _OPEN,
    },
}


def _hyperloom(value):
    return "required" if value is True else None


def _reference(value):
    if isinstance(value, str) and value.strip().lower() in REFERENCE_SOURCES:
        return value.strip().lower()
    return None


def _text(value):
    return None if _unanswered("", value) else value


# record path -> (scope field, how the value is carried over)
RECORD_MAP = {
    "repository": ("library.repository", _text),
    "revision": ("library.revision", _text),
    "workload": ("library.workload", _text),
    "constraints.distribution_model": ("rights.distribution_model", _text),
    "constraints.hyperloom_required": ("optimization.hyperloom", _hyperloom),
    "optimization_metric": ("optimization.metric", _text),
    "reference": ("correctness.reference_source", _reference),
    "quality_gate": ("correctness.tolerances", _text),
}


def empty_scope() -> dict:
    """A scope with every field unanswered."""
    doc: dict = {"schema_version": SCHEMA_VERSION}
    for field in FIELDS:
        *head, last = field.split(".")
        node = doc
        for key in head:
            node = node.setdefault(key, {})
        node[last] = None
    return doc


def from_record(record) -> dict:
    """A scope answering only what an F1-F3a candidate record answers (see
    the module docstring). Raises ScopeError on a record of another shape."""
    _validate(record, RECORD_SCHEMA, "record")
    repository = record.get("repository")
    if isinstance(repository, str) and any(c in repository for c in "@?#"):
        # Fail closed: a password may hold `/`, `?`, `#` or `@`, so the remote is
        # not parsed to cut the secret out; scope.yaml is tracked.
        raise ScopeError("record.repository: carries a user, a password, a query or a fragment "
                         "('@', '?' or '#'); scope.yaml is tracked, so write the remote without them "
                         "(credentials belong in .env), e.g. https://host/org/repo.git")
    doc = empty_scope()
    for source, (field, carry) in RECORD_MAP.items():
        value = carry(_lookup(record, source))
        *head, last = field.split(".")
        node = doc
        for key in head:
            node = node[key]
        node[last] = copy.deepcopy(value)
    return doc


# ------------------------------------------------------------------- CLI

def incomplete(root: Path) -> tuple[list[str], list[str]]:
    """(unanswered scope fields, other gaps in budgets.yaml, pins.yaml and project.yaml): what
    `core.scope check` lists; both empty means it exits 0. core.phase asks the same. Raises
    ScopeError on a malformed file, ProjectNotFoundError when there is no project."""
    return missing(root), (questionnaire_gaps(root) + test_surface_gaps(root) + allowance_gaps(root)
                           + spend_source_gaps(root))


def spend_source_gaps(root: Path) -> list[str]:
    """A spend field (core.delegation.SPEND_FIELDS) holding a value the person did not give: its
    recorded source is not a `person` one, it has no entry in `answered:`, or the scope has no
    `answered:` map at all (a value written into scope.yaml by hand, or an import). Only the person
    sets money, not even 0 (r280). This notices a value nobody named; it is no tamper-proofing."""
    from core.delegation import SPEND_FIELDS
    doc = load(root)
    answered = doc.get("answered") if isinstance(doc, dict) else None
    out = []
    for field in SPEND_FIELDS:
        value = _lookup(doc, field)
        if _unanswered(field, value):
            continue
        source = answered.get(field) if isinstance(answered, dict) else None
        if isinstance(source, str) and re.match(r"^\s*person\b", source):
            continue
        out.append(f"{field}: {value!r} was not given by the person (source {source or 'none recorded'}); "
                   f"only the person sets a spend field, not even 0: ask them and write it with "
                   f"--source 'person: ...', or set it back to null")
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python3.10 -I bin/aec core.scope",
                                     description="check the onboarding scope, import a candidate record, "
                                                 "or draft, set and list its answers (core.scope_draft)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("root", nargs="?", type=Path)
    i = sub.add_parser("import-record")
    i.add_argument("record", type=Path)
    from core import level_proposal, scope_draft
    scope_draft.add_parsers(sub)
    level_proposal.add_parsers(sub)
    args = parser.parse_args(argv)
    if args.cmd in ("draft", "set", "confirm", "list", "defaults"):
        return scope_draft.run(args)
    if args.cmd in ("propose", "accept"):
        return level_proposal.run(args)

    if args.cmd == "import-record":
        try:
            try:
                record = yaml.safe_load(args.record.read_text(encoding="utf-8"))
            except OSError as exc:
                raise ScopeError(f"{args.record}: cannot be read ({exc.strerror})") from None
            except yaml.YAMLError as exc:
                raise ScopeError(f"{args.record}: {yaml_problem(exc)}") from None
            doc = from_record(record)
        except ScopeError as exc:
            print(f"scope: malformed record: {exc}", file=sys.stderr)
            return 2
        budget = _lookup(record, "constraints.gpu_budget_usd") if isinstance(record, dict) else None
        if budget not in (None, ""):
            print(f"scope: note: budgets.gpu_credits is left null though the record names "
                  f"constraints.gpu_budget_usd {budget!r}: a spend field takes only the person's own "
                  f"answer; ask them and write it with core.scope set ... --source 'person: ...'",
                  file=sys.stderr)
        sys.stdout.write(yaml.safe_dump(doc, sort_keys=False))
        return 0

    try:
        root = args.root if args.root is not None else project_root()
        gaps, others = incomplete(root)
        proposed = provisional(root)
    except ProjectNotFoundError as exc:
        print(f"scope: {exc}", file=sys.stderr)
        return 2
    except ScopeError as exc:
        print(f"scope: malformed: {exc}", file=sys.stderr)
        return 2
    if gaps or others:
        print(f"scope: INCOMPLETE -- {len(gaps)} field(s) unanswered, {len(others)} gap(s) in "
              f"{BUDGETS_FILE}, {PINS_FILE} and project.yaml", file=sys.stderr)
        for field in gaps:
            print(f"  {field}: unanswered", file=sys.stderr)
        for line in others:
            print(f"  {line}", file=sys.stderr)
        return 1
    if proposed:
        # Complete, so the phases go on; the freeze and the delivery wait for the person.
        print(f"scope: complete, {len(proposed)} PROVISIONAL -- proposed, not yet confirmed by the person; "
              f"the freeze and the delivery refuse until the person confirms each "
              f"(core.scope list shows them; core.scope confirm records the person's yes)")
        for path in proposed:
            print(f"  PROVISIONAL: {path}")
        return 0
    print("scope: complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
