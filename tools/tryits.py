"""In-class Try-its: the one Try-it enumerator and cases-check's Try-it rules (design 015 D4;
plan tryit-001 Phase A).

**The notebook form.**

- `lesson.ipynb`: a markdown cell tagged `try-it` whose first line is `#### Try it: <title>` (then
  the statement and worked sample), followed by exactly one **starter** code cell. The Try-it's id
  is the `try-it` cell's id. The starter is identified by its place (the code cell right after a
  `try-it` cell); it needs no tag of its own.
- `lesson-solutions.ipynb`: per Try-it, in the lesson's order, a markdown cell whose first line is
  `#### Try it: <title>` with cell metadata `tryit: <id>`, followed by exactly one solution code
  cell. A turtle Try-it's solution program is `assets/solutions_tryit_<id>.py`; its solution cell
  installs the stub and calls `run_path` on it, as `solutions.ipynb` does.
- `cases.yaml` `try-its:`: one entry per Try-it id (`tools.cases.TryItEntry`).

`unit_tryits` is the **only** source of Try-its for the checks (and, from Phase B, the exporter and
the answer model). It returns every Try-it of a unit (each statement of the lesson, with whatever
solution, asset and entry match it) and the findings of the one-to-one match: a missing, duplicate
or orphan id in any of the three places fails, whether or not the unit is complete.

`tryit_findings` is cases-check's part (plan A.4): D3's rules 1-8 for every case-backed Try-it
(through `tools.cases.entry_rule_findings` on the Try-it's `Item`), the expected-output solution's
qualification, the starter rules (it parses unless `error-demo`; it runs clean unless `no-exec` or
`error-demo`; it holds no solution, per check form) and the staged completeness rule
(`try-its-complete: true`). The placement, ordered-closure and exact-stdin rules are teaching-check's
(`tools.teaching`), and the `lesson-solutions.ipynb` policy is the notebook checks'
(`tools.notebooks`).
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

import nbformat
import yaml

from tools.notebooks import _fail, read_nb, tags

TRYIT_TAG = "try-it"
STDIN_CASE_TAG = "stdin-case"
LESSON_SOLUTIONS = "lesson-solutions.ipynb"
TRYIT_METADATA = "tryit"
HEADING = re.compile(r"#### Try it:[ \t]*(\S.*?)[ \t]*$")
HEADING_START = re.compile(r"####\s+Try it\b")
ASSET_PREFIX = "solutions_tryit_"
ASSET_NAME = re.compile(r"solutions_tryit_(.+)\.py")
RUN_ASSET = re.compile(r"\brun_path\s*\(\s*[\"']assets/solutions_tryit_([^\"']+)\.py[\"']")
EXEMPT_TAGS = ("no-exec", "error-demo")


def _first_line(source: str) -> str:
    return source.split("\n", 1)[0]


def is_tryit_cell(cell) -> bool:
    return TRYIT_TAG in tags(cell)


@dataclass
class LessonTryIt:
    """A Try-it as the lesson holds it: its `try-it` cell and its starter (None when missing)."""

    id: str
    title: str
    index: int
    statement: nbformat.NotebookNode
    starter_index: int | None
    starter: nbformat.NotebookNode | None


@dataclass
class SolutionGroup:
    """A `lesson-solutions.ipynb` Try-it: its heading cell and its code cells."""

    id: str | None
    title: str | None
    index: int
    heading: nbformat.NotebookNode
    code: list


@dataclass
class TryIt:
    """One Try-it of a unit, as the enumerator matched it. `solution`, `asset` and `entry` are None
    when the match is incomplete (the enumerator's findings say why)."""

    id: str
    title: str
    unit_dir: Path
    index: int
    statement: nbformat.NotebookNode
    starter: nbformat.NotebookNode | None
    solution_heading: nbformat.NotebookNode | None = None
    solution: nbformat.NotebookNode | None = None
    asset: Path | None = None
    entry: object | None = None  # tools.cases.TryItEntry

    @property
    def concept(self) -> str | None:
        return getattr(self.entry, "concept", None)

    @property
    def check(self) -> str | None:
        return getattr(self.entry, "check", None)

    @property
    def form(self) -> str | None:
        """The case form (`given-values`, `expression`, `stdin`), or None for a single check."""
        case = getattr(self.entry, "entry", None)
        return getattr(case, "form", None)

    @property
    def starter_source(self) -> str:
        return self.starter.source if self.starter is not None else ""

    def solution_program(self) -> str | None:
        """The solution's task program: the asset's text for a turtle Try-it, else the solution
        cell's source (None when there is no solution)."""
        if self.asset is not None and self.asset.is_file():
            return self.asset.read_text(encoding="utf-8")
        return self.solution.source if self.solution is not None else None

    def task_sources(self) -> list[tuple[str, str]]:
        """The Try-it's actual task source, `(where, text)`: the starter, then the solution (the
        asset in place of a turtle Try-it's stub-installing cell, which is harness, not task)."""
        out = []
        if self.starter is not None:
            out.append((f"starter {self.starter.get('id')}", self.starter.source))
        if self.asset is not None and self.asset.is_file():
            out.append((f"assets/{self.asset.name}", self.asset.read_text(encoding="utf-8")))
        elif self.solution is not None:
            out.append((f"{LESSON_SOLUTIONS} cell {self.solution.get('id')}", self.solution.source))
        return out

    def item(self, book: str, *, starter_as_solution: bool = False):
        """The Try-it as an `Item` (`mode="try-it"`, `kind="try-it"`, `notebook="lesson"`, key
        `…/lesson/<id>`), so the case machinery (`tools.export.answers`) runs it like an exercise.
        `starter_as_solution` puts the starter in the solution's place (the no-solution rule)."""
        from tools.export.ids import item_key
        from tools.export.items import Item

        if starter_as_solution:
            cells = [self.starter] if self.starter is not None else []
        else:
            cells = [self.solution] if self.solution is not None else []
        body = self.statement.source.split("\n", 1)
        return Item(
            key=item_key(book, self.unit_dir.name, "lesson", self.id), kind="try-it", number=None,
            label=f"Try it: {self.title}", title=self.title, division=[], stretch=False,
            concepts=[self.concept] if self.concept else [],
            statement_md=body[1].strip() if len(body) > 1 else "",
            starter=self.starter_source, files=[], heading_cell=self.statement, before=[],
            solution_group={"cells": cells}, book=book, entry_dir=self.unit_dir,
            entry_kind="unit", mode="try-it", notebook="lesson",
            cells=[c for c in (self.statement, self.starter) if c is not None],
            statement_source=self.statement.source, tryit=self,
        )


def asset_path(unit_dir: Path, tryit_id: str) -> Path:
    return Path(unit_dir) / "assets" / f"{ASSET_PREFIX}{tryit_id}.py"


def has_tryits(unit_dir: Path) -> bool:
    """Whether the unit holds any Try-it material: a `try-it` lesson cell, a
    `lesson-solutions.ipynb`, a Try-it asset or a non-empty `cases.yaml` `try-its:`."""
    unit_dir = Path(unit_dir)
    if (unit_dir / LESSON_SOLUTIONS).is_file() or any((unit_dir / "assets").glob(
            f"{ASSET_PREFIX}*.py")):
        return True
    cases = unit_dir / "cases.yaml"
    if cases.is_file():
        data = yaml.safe_load(cases.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("try-its"):
            return True
    lesson = unit_dir / "lesson.ipynb"
    return lesson.is_file() and any(is_tryit_cell(cell) for cell in read_nb(lesson).cells)


def is_tryit_asset(path: Path) -> bool:
    """`assets/solutions_tryit_*.py`, a Try-it's hidden solution program."""
    return Path(path).name.startswith(ASSET_PREFIX) and Path(path).suffix == ".py"


# --- the lesson ---------------------------------------------------------------------------------


def lesson_tryits(cells, scope: str = "lesson.ipynb") -> tuple[list[LessonTryIt], list[str]]:
    """The lesson's Try-its in order, and the notebook-form findings (A.1)."""
    out: list[LessonTryIt] = []
    findings: list[str] = []
    for index, cell in enumerate(cells):
        first = _first_line(cell.source) if cell.cell_type == "markdown" else ""
        if not is_tryit_cell(cell):
            if HEADING_START.match(first):
                findings.append(_fail(scope, f"cell {cell.get('id')}: a `#### Try it:` heading "
                                             f"without the `{TRYIT_TAG}` tag"))
            continue
        cell_id = cell.get("id")
        if cell.cell_type != "markdown":
            findings.append(_fail(scope, f"cell {cell_id}: the `{TRYIT_TAG}` tag belongs on a "
                                         "markdown cell"))
            continue
        match = HEADING.fullmatch(first)
        if match is None:
            findings.append(_fail(scope, f"cell {cell_id}: a Try-it begins `#### Try it: "
                                         "<title>`"))
        title = match[1] if match else first
        following = cells[index + 1] if index + 1 < len(cells) else None
        if following is None or following.cell_type != "code" or is_tryit_cell(following):
            findings.append(_fail(scope, f"Try-it {cell_id}: is not followed by its starter code "
                                         "cell"))
            out.append(LessonTryIt(cell_id, title, index, cell, None, None))
            continue
        after = cells[index + 2] if index + 2 < len(cells) else None
        if after is not None and after.cell_type == "code":
            findings.append(_fail(scope, f"Try-it {cell_id}: has more than one starter code cell "
                                         f"(cell {after.get('id')})"))
        out.append(LessonTryIt(cell_id, title, index, cell, index + 1, following))
    return out, findings


def starter_ids(notebook) -> set[str]:
    """The ids of the lesson's Try-it starter cells (kept out of exec-lessons and lesson-outputs)."""
    found, _findings = lesson_tryits(notebook.cells)
    return {t.starter.get("id") for t in found if t.starter is not None}


def tryit_cell_ids(notebook) -> set[str]:
    """The ids of every Try-it cell of the lesson: the `try-it` cells and their starters."""
    found, _findings = lesson_tryits(notebook.cells)
    return ({t.id for t in found}
            | {t.starter.get("id") for t in found if t.starter is not None})


# --- lesson-solutions.ipynb ---------------------------------------------------------------------


def solution_groups(cells, scope: str = LESSON_SOLUTIONS) -> tuple[list[SolutionGroup], list[str]]:
    """The `lesson-solutions.ipynb` Try-it groups in order, and their structure findings."""
    groups: list[SolutionGroup] = []
    findings: list[str] = []
    for index, cell in enumerate(cells):
        is_heading = cell.cell_type == "markdown" and TRYIT_METADATA in cell.metadata
        first = _first_line(cell.source) if cell.cell_type == "markdown" else ""
        if is_heading:
            value = cell.metadata[TRYIT_METADATA]
            match = HEADING.fullmatch(first)
            if match is None:
                findings.append(_fail(scope, f"cell {cell.get('id')}: a `{TRYIT_METADATA}:` cell "
                                             "begins `#### Try it: <title>`"))
            if not isinstance(value, str) or not value:
                findings.append(_fail(scope, f"cell {cell.get('id')}: `{TRYIT_METADATA}:` must be "
                                             "a Try-it id"))
                value = None
            groups.append(SolutionGroup(value, match[1] if match else None, index, cell, []))
            continue
        if cell.cell_type == "markdown" and HEADING_START.match(first):
            findings.append(_fail(scope, f"cell {cell.get('id')}: a `#### Try it:` heading "
                                         f"without `{TRYIT_METADATA}:` metadata"))
        if cell.cell_type == "code":
            if not groups:
                findings.append(_fail(scope, f"code cell {cell.get('id')} is outside every Try-it"))
            else:
                groups[-1].code.append(cell)
    for group in groups:
        if len(group.code) != 1:
            findings.append(_fail(scope, f"Try-it {group.id}: needs exactly one solution code "
                                         f"cell, has {len(group.code)}"))
    return groups, findings


# --- the enumerator -----------------------------------------------------------------------------


def _read(path: Path):
    return read_nb(path) if path.is_file() else None


def notebook_tryits(unit_dir: Path) -> tuple[list[TryIt], list[str]]:
    """The unit's Try-its from its two notebooks and its assets (no `cases.yaml`), and the
    notebook findings: the lesson form, the `lesson-solutions.ipynb` structure, the one-to-one
    match of statements and solutions with the headings mirrored in order and by title, and the
    turtle assets."""
    unit_dir = Path(unit_dir)
    scope = unit_dir.name
    lesson = _read(unit_dir / "lesson.ipynb")
    solutions = _read(unit_dir / LESSON_SOLUTIONS)
    findings: list[str] = []
    statements, problems = (lesson_tryits(lesson.cells, scope) if lesson is not None else ([], []))
    findings += problems
    groups: list[SolutionGroup] = []
    if solutions is not None:
        groups, problems = solution_groups(solutions.cells, f"{scope}/{LESSON_SOLUTIONS}")
        findings += problems
    lesson_ids = [t.id for t in statements]
    solution_ids = [g.id for g in groups if g.id is not None]
    for duplicate in sorted({i for i in solution_ids if solution_ids.count(i) > 1}):
        findings.append(_fail(scope, f"{LESSON_SOLUTIONS} has Try-it {duplicate} "
                                     f"{solution_ids.count(duplicate)} times"))
    for orphan in [i for i in dict.fromkeys(solution_ids) if i not in lesson_ids]:
        findings.append(_fail(scope, f"{LESSON_SOLUTIONS} Try-it {orphan} has no `{TRYIT_TAG}` "
                                     "cell in the lesson"))
    by_id = {g.id: g for g in groups if g.id is not None}
    for statement in statements:
        if statement.id not in by_id:
            findings.append(_fail(scope, f"Try-it {statement.id} has no solution in "
                                         f"{LESSON_SOLUTIONS}"))
    # The structure mirror: the same ids in the same order, with the same titles.
    common = [i for i in lesson_ids if i in by_id]
    if [i for i in dict.fromkeys(solution_ids) if i in lesson_ids] != common:
        findings.append(_fail(scope, f"{LESSON_SOLUTIONS}'s Try-its are not in the lesson's order "
                                     f"({', '.join(common)})"))
    titles = {t.id: t.title for t in statements}
    for tryit_id in common:
        if by_id[tryit_id].title is not None and by_id[tryit_id].title != titles[tryit_id]:
            findings.append(_fail(scope, f"Try-it {tryit_id}: {LESSON_SOLUTIONS} titles it "
                                         f"{by_id[tryit_id].title!r}, the lesson "
                                         f"{titles[tryit_id]!r}"))
    out: list[TryIt] = []
    used_assets: set[str] = set()
    for statement in statements:
        group = by_id.get(statement.id)
        solution = group.code[0] if group is not None and len(group.code) == 1 else None
        asset = None
        if solution is not None:
            named = RUN_ASSET.findall(solution.source)
            if named:
                if named != [statement.id]:
                    findings.append(_fail(scope, f"Try-it {statement.id}: its solution runs "
                                                 f"{', '.join(f'{ASSET_PREFIX}{n}.py' for n in named)}"
                                                 f", not {ASSET_PREFIX}{statement.id}.py"))
                asset = asset_path(unit_dir, statement.id)
                used_assets.add(asset.name)
                if not asset.is_file():
                    findings.append(_fail(scope, f"Try-it {statement.id}: missing "
                                                 f"assets/{asset.name}"))
        out.append(TryIt(statement.id, statement.title, unit_dir, statement.index,
                         statement.statement, statement.starter,
                         group.heading if group is not None else None, solution, asset))
    assets = unit_dir / "assets"
    if assets.is_dir():
        for path in sorted(assets.glob(f"{ASSET_PREFIX}*.py")):
            if path.name not in used_assets:
                findings.append(_fail(scope, f"assets/{path.name} is no Try-it's solution "
                                             "(no lesson-solutions cell runs it)"))
    return out, findings


def unit_tryits(root: Path, book: str, unit_dir: Path) -> tuple[list[TryIt], list[str]]:
    """Every Try-it of the unit, matched one-to-one across its `try-it` lesson cells, their
    starters, `lesson-solutions.ipynb` and `cases.yaml` `try-its:`; and the match's findings (the
    notebook findings of `notebook_tryits` plus missing and orphan entries). A malformed
    `cases.yaml` is reported by cases-check's loader, not here."""
    from tools.cases import unit_cases

    del root, book  # the match is per unit; the arguments keep one signature for every consumer
    tryits, findings = notebook_tryits(unit_dir)
    parsed, _problems = unit_cases(unit_dir)
    entries = parsed.try_its if parsed is not None else {}
    scope = Path(unit_dir).name
    ids = {t.id for t in tryits}
    for tryit in tryits:
        tryit.entry = entries.get(tryit.id)
        if tryit.entry is None:
            findings.append(_fail(scope, f"Try-it {tryit.id} has no `try-its:` entry in "
                                         "cases.yaml"))
    for orphan in entries:
        if orphan not in ids:
            findings.append(_fail(scope, f"cases.yaml `try-its:` entry {orphan} has no "
                                         f"`{TRYIT_TAG}` cell in the lesson"))
    return tryits, findings


# --- cases-check: the Try-it rules (plan A.3, A.4) -----------------------------------------------


def _parses(source: str) -> str | None:
    try:
        ast.parse(source)
    except SyntaxError as error:
        return f"line {error.lineno}: {error.msg}"
    return None


def _code_lines(source: str) -> list[str]:
    return [line.strip() for line in source.split("\n")
            if line.strip() and not line.strip().startswith("#")]


def _statement_lines(statement: str) -> set[str]:
    """Every line the statement gives: each stripped line, and each inline code span."""
    lines = {line.strip() for line in statement.split("\n") if line.strip()}
    lines |= {span.strip() for span in re.findall(r"`([^`\n]+)`", statement)}
    return lines


def starter_findings(book: str, tryit: TryIt, runs=None) -> list[str]:
    """The starter rules (A.4): it parses (unless `error-demo`), runs clean on its own (unless
    `no-exec` or `error-demo`) and holds no solution, per check form. `runs` are the reference
    solution's case runs when the caller has them."""
    from tools.export import answers

    scope = f"{tryit.unit_dir.name} Try-it {tryit.id}"
    starter = tryit.starter
    if starter is None or tryit.entry is None:
        return []
    findings: list[str] = []
    starter_tags = tags(starter)  # its outputs and execution_count: hygiene-check
    if "error-demo" not in starter_tags:
        problem = _parses(starter.source)
        if problem:
            return [*findings, _fail(scope, f"the starter does not parse ({problem})")]
    if not any(tag in starter_tags for tag in EXEMPT_TAGS):
        run = answers.run_python(tryit.unit_dir, starter.source)
        if run.status != "ok":
            detail = (run.stderr.strip().splitlines() or [run.status])[-1]
            findings.append(_fail(scope, f"the starter does not run clean ({detail})"))
    if tryit.solution is None or _parses(starter.source):
        return findings  # an error-demo starter that does not parse fails every case and check
    # No solution in the starter, per check form.
    if tryit.check == "cases":
        try:
            reference = runs if runs is not None else answers.case_runs(tryit.item(book),
                                                                        tryit.entry.entry)
            twin = answers.case_runs(tryit.item(book, starter_as_solution=True), tryit.entry.entry)
        except ValueError as error:
            return [*findings, _fail(scope, f"the starter's cases cannot run: {error}")]
        if any(run.status != "ok" for run in reference):
            return findings  # rule 2 reports the reference
        fmt = answers.case_format({})
        if all(mine.status == "ok"
               and answers.case_observation(mine, fmt) == answers.case_observation(ref, fmt)
               for mine, ref in zip(twin, reference, strict=True)):
            findings.append(_fail(scope, "the starter passes every case: it holds the solution"))
    elif tryit.check == "expected-output":
        solution = answers.run_python(tryit.unit_dir, tryit.solution.source)
        mine = answers.run_python(tryit.unit_dir, starter.source)
        if mine.status == "ok" and mine.stdout == solution.stdout:
            findings.append(_fail(scope, "the starter prints the solution's output: it holds the "
                                         "solution"))
    elif tryit.check == "self-check":
        given = _statement_lines(tryit.statement.source)
        extra = [line for line in _code_lines(starter.source) if line not in given]
        if extra:
            findings.append(_fail(scope, f"a self-check starter holds only comments and the "
                                         f"statement's lines; it adds {extra[0]!r}"))
    return findings


def tryit_findings(root: Path, book: str, unit_dir: Path, tryits: list[TryIt],
                   parsed) -> list[str]:
    """cases-check's Try-it rules for one unit: D3's rules, the check contract, the starter rules
    and staged completeness (per unit, or book-wide under the `try_its_complete` flag)."""
    from tools.cases import entry_rule_findings
    from tools.export import answers
    from tools.teaching import _introduces

    findings: list[str] = []
    for tryit in tryits:
        if tryit.entry is None or tryit.solution is None or tryit.starter is None:
            continue
        scope = f"{unit_dir.name} Try-it {tryit.id}"
        item = tryit.item(book)
        runs = None
        if tryit.check == "cases":
            try:
                runs = answers.case_runs(item, tryit.entry.entry)
            except ValueError as error:
                findings.append(str(error))
                continue
            findings += entry_rule_findings(item, tryit.entry.entry, runs)
        elif tryit.check == "expected-output":
            qualifies, reason = answers.expected_output_runs(item)
            if not qualifies:
                findings.append(_fail(scope, f"an expected-output Try-it's solution must print a "
                                             f"stable output: {reason}"))
        findings += starter_findings(book, tryit, runs)
    from tools.books import book_flag
    from tools.cases import TRYITS_COMPLETE_FLAG

    book_wide = book_flag(root, book, TRYITS_COMPLETE_FLAG)
    if book_wide or (parsed is not None and parsed.try_its_complete):
        rule = ("the book flag try_its_complete is set" if book_wide
                else "try-its-complete: true")
        introduces, problem = _introduces(unit_dir)
        if problem:
            findings.append(_fail(unit_dir.name, problem))
        else:
            covered = {t.concept for t in tryits if t.entry is not None}
            for concept in introduces or []:
                if concept not in covered:
                    findings.append(_fail(unit_dir.name, f"{rule} but introduced concept "
                                                         f"{concept} has no Try-it"))
    return findings
