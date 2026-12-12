"""`teaching-check`: the `teaches:` teaching markers (design 015 D4; plan site-ux-001 Phase B.2).

Each lesson cell that opens a concept's teaching section carries cell metadata
`teaches: [concept-id, ...]`. For every unit of a book:

- every manifest `concepts.introduces` id is marked exactly once, and no marker names an id
  outside the unit's `introduces:`;
- a marker sits on a markdown cell whose source begins with `### ` or `## Lesson N`
  (followed by `:`, `—`, `–` or `-`);
- a marker comes after the unit's opening hook (every cell before the first `## Lesson N`
  heading, which holds `### You will learn`) and is never on `### You will learn`;
- every `###` heading opens its cell (no `###` line after a markdown cell's first line,
  fenced code excluded), except in cell 0, the opener, which the export and the book render
  whole as one panel (plan acsl-cases-001 content review).

Concept detection (`tools.export.concepts.cell_concepts`, the scan the site export attributes
lesson blocks with) is a cross-check only: when it first finds an introduced concept in a
section other than the one its marker opens, the check prints a `WARN:` line, never a failure.
`MANUAL_ONLY` ids get no warning. Try-it cells (a `try-it` cell and its starter) never earn
teaching credit, so the cross-check skips them. The CLI fails only on `FAIL:` lines.

**Try-its** (design 015 D4; plan tryit-001 Phase A.4), from the one enumerator
(`tools.tryits.unit_tryits`), with their declared `concept:` from `cases.yaml`:

- **placement:** a Try-it sits after its concept's marker and before the earliest of the next
  marker, the next `## ` heading (the end of the marker's `## Lesson N` band, so never in another
  lesson or in `## Final build`), a `### Recap` heading, and (for a marker on the `## Lesson N`
  heading itself) the band's first `###` heading;
- **ordered closure:** the concepts detection finds in the Try-it's actual task source (its starter,
  its solution, and for a turtle Try-it its `assets/solutions_tryit_<id>.py` in place of the
  stub-installing cell) are the book's known baseline, earlier units' `introduces:`, the unit's
  `requires:`, or concepts whose marker precedes the Try-it cell. `MANUAL_ONLY` ids are exempt from
  the automated check. Unit 1's Lesson-1 exception: a `run-program`, `print` or `comment` Try-it in
  the first unit's `## Lesson 1` band may also use `print` and `string-literal`;
- **exact stdin:** the declared concept is `input` if and only if the Try-it has the stdin form,
  and a Try-it of any other concept never reads `input()` (or `sys.stdin`) in its task source.

The rules apply to books carrying the `teaching_markers` registry flag. On any other book the
check only fails a stray `teaches:` marker (markers need the flag), like acsl-check's no-op.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import yaml

from tools.books import book_flag, known_baseline
from tools.concept_scan import (
    MANUAL_ONLY,
    _exact_counter_statement,
    _is_accumulator_statement,
    _python_fences,
)
from tools.notebooks import _fail, _strip_markdown_fences, read_nb, unit_dirs

LESSON_HEADING = re.compile(r"## Lesson \d+\s*[:—–-]")
SECTION_HEADING = re.compile(r"### \S")
ANY_HEADING = re.compile(r"#{1,3} \S")
FLAG = "teaching_markers"
YOU_WILL_LEARN = re.compile(r"### You will learn\b")
RECAP = re.compile(r"### Recap\b")
H2 = re.compile(r"## \S")
LESSON_ONE = re.compile(r"## Lesson 1\s*[:—–-]")
LESSON_ONE_CONCEPTS = frozenset({"run-program", "print", "comment"})
LESSON_ONE_ALLOWED = frozenset({"print", "string-literal"})


def _warn(scope: str, detail: str) -> str:
    return f"WARN: {scope}: {detail}"


def _first_line(source: str) -> str:
    return source.split("\n", 1)[0]


def _is_marker_cell(cell) -> bool:
    if cell.cell_type != "markdown":
        return False
    first = _first_line(cell.source)
    return bool(SECTION_HEADING.match(first) or LESSON_HEADING.match(first))


def _introduces(unit_dir: Path) -> tuple[list[str] | None, str | None]:
    path = unit_dir / "manifest.yaml"
    if not path.is_file():
        return None, "missing manifest.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    concepts = data.get("concepts") if isinstance(data, dict) else None
    ids = concepts.get("introduces", []) if isinstance(concepts, dict) else []
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        return None, "manifest concepts.introduces must be a list of concept ids"
    return ids, None


def _cell_detections(cell, registry) -> set[str]:
    """The registered concepts the site export attributes to this cell (override, else scan)."""
    from tools.export.concepts import cell_concepts

    override = cell.metadata.get("concepts")
    if isinstance(override, list) and all(isinstance(v, str) for v in override):
        return set(override) & registry.ids
    if cell.cell_type == "code":
        return set(cell_concepts(registry.profile, registry.ids, cell.source))
    if cell.cell_type == "markdown":
        fences, _open = _python_fences(cell.source)
        found: set[str] = set()
        for fence in fences:
            found |= set(cell_concepts(registry.profile, registry.ids, fence))
        return found
    return set()


def _manifest_concepts(unit_dir: Path, field: str) -> set[str]:
    path = unit_dir / "manifest.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
    concepts = data.get("concepts") if isinstance(data, dict) else None
    ids = concepts.get(field, []) if isinstance(concepts, dict) else []
    return {i for i in ids if isinstance(i, str)} if isinstance(ids, list) else set()


def _earlier_units(root: Path, book: str) -> tuple[dict[str, set[str]], str | None]:
    """unit id -> the concepts the book knows before it (the known baseline and every earlier
    coverage-map entry's `introduces:`), and the book's first unit's id."""
    path = Path(root) / book / "curriculum" / "coverage-map.yaml"
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
        seen = set(known_baseline(root, book))
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError):
        data, seen = {}, set()
    entries = data.get("entries", []) if isinstance(data, dict) else []
    known: dict[str, set[str]] = {}
    first_unit = None
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        if entry.get("kind") == "unit" and isinstance(entry.get("id"), str):
            known[entry["id"]] = set(seen)
            first_unit = first_unit or entry["id"]
        introduces = entry.get("introduces") or []
        seen |= {c for c in introduces if isinstance(c, str)} if isinstance(introduces, list) else set()
    return known, first_unit


def _reads_input(source: str) -> bool:
    """Whether `source` calls `input()` or touches `sys.stdin` (by its syntax tree, so a comment
    that names `input()` does not count; a source that does not parse falls back to the text)."""
    from tools.notebooks import INTERACTIVE

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return bool(INTERACTIVE.search(source))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "input":
            return True
        if (isinstance(node, ast.Attribute) and node.attr == "stdin"
                and isinstance(node.value, ast.Name) and node.value.id == "sys"):
            return True
    return False


def _only_exact_counters(text: str) -> bool:
    """True when `text` has read-modify-write statements and every one is `name = name + 1`.

    The K2 exact-counter rule (concept_scan) for Try-it closure: such a counter is
    `loop-counter`, not `accumulator` (plan tryit-002 Phase 0).
    """
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    nodes = [node for node in ast.walk(tree)
             if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.NamedExpr))
             and _is_accumulator_statement(node)]
    return bool(nodes) and all(_exact_counter_statement(node) for node in nodes)


def _only_init_methods(text: str) -> bool:
    """True when `text` defines a class and every function directly in every class body (nested
    classes included) is an undecorated `__init__`.

    concept_scan reports `methods` for any function in a class body, `__init__` included; for
    Try-it closure such a class is `init-method`, not `methods` (plan tryit-004 Phase 0). A
    decorated `__init__` is not the taught constructor and still counts as `methods`.
    """
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    classes = [node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    return bool(classes) and all(
        isinstance(item, ast.FunctionDef) and item.name == "__init__" and not item.decorator_list
        for node in classes for item in node.body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)))


def _tryit_findings(unit_dir: Path, cells, marked: dict[str, list[int]], tryits, registry,
                    known: set[str], first_unit: bool) -> list[str]:
    """Placement, ordered closure and exact stdin for the unit's Try-its (plan tryit-001 A.4)."""
    from tools.export.concepts import cell_concepts

    scope = unit_dir.name
    findings: list[str] = []
    markers = {index: list(cells[index].metadata["teaches"]) for places in marked.values()
               for index in places}
    requires = _manifest_concepts(unit_dir, "requires")
    for tryit in tryits:
        concept = tryit.concept
        if concept is None:
            continue  # cases-check reports the missing entry
        where = f"Try-it {tryit.id}"
        places = marked.get(concept, [])
        if len(places) != 1:
            findings.append(_fail(scope, f"{where} declares concept {concept}, which no single "
                                         "teaches marker of this unit opens"))
        else:
            start = places[0]
            on_lesson_heading = bool(LESSON_HEADING.match(_first_line(cells[start].source)))
            limit = len(cells)
            for index in range(start + 1, len(cells)):
                cell = cells[index]
                first = _first_line(cell.source) if cell.cell_type == "markdown" else ""
                if (index in markers or H2.match(first) or RECAP.match(first)
                        or (on_lesson_heading and SECTION_HEADING.match(first))):
                    limit = index
                    break
            if not start < tryit.index < limit:
                findings.append(_fail(scope, f"{where} ({concept}) must sit after its teaches "
                                             f"marker (cell {cells[start].get('id')}) and before "
                                             "the next marker or the end of that lesson band"))
        # Ordered closure over the actual task source.
        allowed = known | requires | {c for index, ids in markers.items() if index < tryit.index
                                      for c in ids}
        lesson = next((cells[i] for i in range(tryit.index, -1, -1)
                       if cells[i].cell_type == "markdown"
                       and LESSON_HEADING.match(_first_line(cells[i].source))), None)
        if (first_unit and concept in LESSON_ONE_CONCEPTS and lesson is not None
                and LESSON_ONE.match(_first_line(lesson.source))):
            allowed = allowed | LESSON_ONE_ALLOWED
        sources = tryit.task_sources()
        if registry is not None:
            for source_where, text in sources:
                found = set(cell_concepts(registry.profile, registry.ids, text))
                if "loop-counter" in allowed and _only_exact_counters(text):
                    found.discard("accumulator")
                if "init-method" in allowed and _only_init_methods(text):
                    found.discard("methods")
                early = sorted(found - allowed - MANUAL_ONLY)
                if early:
                    findings.append(_fail(scope, f"{where}: its {source_where} uses "
                                                 f"{', '.join(early)}, not yet taught at this "
                                                 "point of the lesson"))
        # Exact stdin.
        if (concept == "input") != (tryit.form == "stdin"):
            findings.append(_fail(scope, f"{where}: a Try-it uses the stdin form if and only if "
                                         f"its concept is input (concept {concept}, form "
                                         f"{tryit.form or tryit.check})"))
        if concept != "input":
            for source_where, text in sources:
                if _reads_input(text):
                    findings.append(_fail(scope, f"{where}: its {source_where} reads input(), "
                                                 f"but its concept is {concept}"))
    return findings


def _registry(root: Path, book: str):
    from tools.export.concepts import book_registry

    try:
        return book_registry(root, book)
    except (OSError, KeyError, TypeError, yaml.YAMLError):
        return None


def _unit_findings(unit_dir: Path, registry, root: Path | None = None, book: str | None = None,
                   known: set[str] | None = None, first_unit: bool = False) -> list[str]:
    scope = unit_dir.name
    findings: list[str] = []
    introduces, problem = _introduces(unit_dir)
    if problem:
        return [_fail(scope, problem)]
    lesson = unit_dir / "lesson.ipynb"
    if not lesson.is_file():
        return [_fail(scope, "missing lesson.ipynb")]
    cells = read_nb(lesson).cells

    # Every `###` heading opens its cell, except in cell 0: the opener, which the export and the
    # book render whole as one panel (`opener_hook`, `render_chapter`), its own headings inside it.
    for cell in cells[1:]:
        if cell.cell_type != "markdown":
            continue
        later = _strip_markdown_fences(cell.source).split("\n")[1:]
        for line in later:
            if line.startswith("###") and (len(line) == 3 or line[3] in " \t"):
                findings.append(_fail(
                    scope, f"cell {cell.get('id')}: `###` heading not at the start of its cell: "
                    f"{line.strip()!r}"))

    first_lesson = next(
        (i for i, cell in enumerate(cells)
         if cell.cell_type == "markdown" and LESSON_HEADING.match(_first_line(cell.source))),
        None,
    )
    if first_lesson is None:
        findings.append(_fail(scope, "lesson.ipynb has no `## Lesson N` heading cell"))

    marked: dict[str, list[int]] = {}
    for index, cell in enumerate(cells):
        if "teaches" not in cell.metadata:
            continue
        cell_id = cell.get("id")
        value = cell.metadata["teaches"]
        if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
            findings.append(_fail(
                scope, f"cell {cell_id}: teaches must be a non-empty list of concept ids"))
            continue
        if not _is_marker_cell(cell):
            findings.append(_fail(
                scope, f"cell {cell_id}: teaches marker must sit on a markdown cell that begins "
                "with `### ` or `## Lesson N`"))
        elif YOU_WILL_LEARN.match(_first_line(cell.source)):
            findings.append(_fail(
                scope, f"cell {cell_id}: teaches marker on `### You will learn`"))
        if first_lesson is not None and index < first_lesson:
            findings.append(_fail(
                scope, f"cell {cell_id}: teaches marker inside the opening hook "
                "(before the first `## Lesson N`)"))
        for concept in value:
            if concept not in introduces:
                findings.append(_fail(
                    scope, f"cell {cell_id}: teaches {concept}, which is not in this unit's "
                    "introduces"))
            marked.setdefault(concept, []).append(index)

    for concept in introduces:
        places = marked.get(concept, [])
        if not places:
            findings.append(_fail(scope, f"introduced concept {concept} has no teaches marker"))
        elif len(places) > 1:
            ids = ", ".join(str(cells[i].get("id")) for i in places)
            findings.append(_fail(
                scope, f"introduced concept {concept} is marked {len(places)} times (cells {ids})"))

    from tools.tryits import lesson_tryits, unit_tryits

    if root is not None and book is not None:
        tryits, _match = unit_tryits(root, book, unit_dir)  # cases-check reports the match
        findings += _tryit_findings(unit_dir, cells, marked, tryits, registry, known or set(),
                                    first_unit)
    lesson_found, _form = lesson_tryits(cells)
    tryit_cells = ({t.index for t in lesson_found}
                   | {t.starter_index for t in lesson_found if t.starter_index is not None})
    if registry is None:
        return findings
    # Detection cross-check: the section (nearest heading cell at or before) where detection
    # first finds each introduced concept should be the section its marker opens. Try-it cells
    # never earn teaching credit, so they are skipped.
    opener: int | None = None
    first_seen: dict[str, tuple[int, int | None]] = {}
    for index, cell in enumerate(cells):
        if cell.cell_type == "markdown" and ANY_HEADING.match(_first_line(cell.source)):
            opener = index
        if index in tryit_cells:
            continue
        for concept in _cell_detections(cell, registry):
            first_seen.setdefault(concept, (index, opener))
    for concept in introduces:
        places = marked.get(concept, [])
        if len(places) != 1 or concept in MANUAL_ONLY or concept not in first_seen:
            continue
        index, section = first_seen[concept]
        if section != places[0]:
            findings.append(_warn(
                scope, f"concept {concept}: detection first finds it in cell "
                f"{cells[index].get('id')}, outside the section its marker (cell "
                f"{cells[places[0]].get('id')}) opens"))
    return findings


def teaching_findings(root: Path, book: str, unit: str | None = None) -> list[str]:
    """`FAIL:` findings for the teaching-marker rules, plus `WARN:` detection cross-checks."""
    units, findings = unit_dirs(root, book, unit)
    if findings:
        return findings
    if not book_flag(root, book, FLAG):
        for unit_dir in units:
            lesson = unit_dir / "lesson.ipynb"
            cells = read_nb(lesson).cells if lesson.is_file() else []
            if any("teaches" in c.metadata for c in cells):
                findings.append(_fail(
                    unit_dir.name, f"teaches markers need the {FLAG!r} book flag"))
            if any("try-it" in c.metadata.get("tags", []) for c in cells):
                findings.append(_fail(
                    unit_dir.name, f"Try-its need the {FLAG!r} book flag (placement needs markers)"))
        return findings
    registry = _registry(root, book)
    known, first_unit = _earlier_units(root, book)
    for unit_dir in units:
        findings += _unit_findings(unit_dir, registry, root, book,
                                   known.get(unit_dir.name, set()), unit_dir.name == first_unit)
    return findings
