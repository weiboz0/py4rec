"""Notebook verification functions promoted from the Plan 004 interim tests."""

from __future__ import annotations

import ast
import copy
import json
import os
import py_compile
import re
import subprocess
import tempfile
from pathlib import Path

import nbformat
import yaml
from nbclient import NotebookClient

from tools.books import book_flag
from tools.curriculum import auxiliary_schema_details

REQUIRED_FILES = (
    "manifest.yaml",
    "lesson.ipynb",
    "exercises.ipynb",
    "solutions.ipynb",
    "teacher-notes.md",
)
CHECKPOINT_REQUIRED_FILES = (
    "manifest.yaml",
    "checkpoint.ipynb",
    "solutions.ipynb",
    "teacher-notes.md",
)
PROJECT_REQUIRED_FILES = (
    "manifest.yaml",
    "brief.ipynb",
    "solutions.ipynb",
    "teacher-notes.md",
)
MANIFEST_KEYS = {"id", "kind", "blueprint_version", "lessons", "concepts", "provenance"}
# Optional manifest keys, each allowed only on books with the named books.yaml flag.
FLAGGED_MANIFEST_KEYS = {"acsl": "acsl", "lab": "labs"}
MANIFEST_CONCEPT_KEYS = {
    1: {"introduces", "requires", "practices"},
    2: {"introduces", "requires", "practices", "auxiliary"},
}
NOTES_HEADINGS = (
    "## Goals",
    "## Pacing",
    "## Common mistakes",
    "## Discussion prompts",
    "## Differentiation",
)
CHECKPOINT_NOTES_HEADINGS = (*NOTES_HEADINGS, "## Grading")
PROJECT_NOTES_HEADINGS = (*NOTES_HEADINGS, "## Rubric")
# INTERACTIVE also matches stdin reads so a stdin-reading lesson cell is forced no-exec (else
# nbclient silently returns "" for sys.stdin.read() and the cell "executes clean" on garbage).
INTERACTIVE = re.compile(r"\binput\s*\(|\bsys\.stdin\b")
GUI_IMPORT = re.compile(r"^\s*(import|from)\s+(turtle|tkinter)\b", re.MULTILINE)
RANDOM_FROM_IMPORT = re.compile(r"^\s*from\s+random\s+import\b", re.MULTILINE)
EXERCISE_HEADING = re.compile(r"^## Exercise \d+", re.MULTILINE)
QUESTION_HEADING = re.compile(r"^## Question \d+", re.MULTILINE)
MILESTONE_HEADING = re.compile(r"^## Milestone \d+", re.MULTILINE)
PROBLEM_HEADING = re.compile(r"^### Problem \d+", re.MULTILINE)
SOLUTION_HEADING = re.compile(r"(?i)^#+\s*solution", re.MULTILINE)
ASSET_REF = re.compile(r"assets/[\w.-]+\.py")


def is_stdin_model_entry(entry_dir: Path) -> bool:
    """Plan-036 new model: an entry that ships an ``assets/`` dir containing >=1 ``.py`` solver.

    Such an entry is verified by ``judge-check`` (stdin fixtures), so the old ``solve()``-assert
    checks (_solution_policy_findings, exec-solutions) are skipped for it. Entries without such an
    ``assets/`` dir stay on the old path unchanged.
    """
    assets = entry_dir / "assets"
    return assets.is_dir() and any(assets.glob("*.py"))


def is_judged_entry(root: Path, book: str, entry_dir: Path) -> bool:
    """Whether an entry is verified on the stdin model (judge-check), not by ``solve()`` + asserts.

    True for a ``judge`` book's entry that ships ``.py`` solvers, and for EVERY entry of an ``acsl``
    book (design 009 D4): a short-answer-only unit or checkpoint must not escape the solver rule.
    """
    if not book_flag(root, book, "judge"):
        return False
    return book_flag(root, book, "acsl") or is_stdin_model_entry(entry_dir)


def _fail(scope: str, detail: str) -> str:
    return f"FAIL: {scope}: {detail}"


def is_tautology(test) -> bool:
    """Tests true by construction that prove nothing about the solution.

    A bare truthy constant, ``not <constant>``, or a comparison whose two sides are both constants
    or the syntactically identical name (``1 == 1``, ``score == score``).
    """
    if isinstance(test, ast.Constant):
        return bool(test.value)
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return isinstance(test.operand, ast.Constant)
    if isinstance(test, ast.Compare) and len(test.comparators) == 1:
        left, right = test.left, test.comparators[0]
        if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
            return True
        if isinstance(left, ast.Name) and isinstance(right, ast.Name) and left.id == right.id:
            return True
    return False


def book_root(root: Path, book: str) -> Path:
    return Path(root).resolve() / book


def unit_dirs(root: Path, book: str, unit: str | None = None) -> tuple[list[Path], list[str]]:
    # A MISSING book/units directory fails closed (a typo'd --book/--root must not PASS);
    # an existing-but-empty units/ passes (the prefix rule's N=0 case).
    book_dir = book_root(root, book)
    if not book_dir.is_dir():
        return [], [_fail(book, "book root does not exist")]
    units = book_dir / "units"
    if not units.is_dir():
        return [], [_fail(book, "units/ directory does not exist")]
    if unit is not None:
        path = units / unit
        if not path.is_dir():
            return [], [_fail(unit, "unit directory does not exist")]
        return [path], []
    return sorted(path for path in units.glob("unit-*") if path.is_dir()), []


def checkpoint_dirs(
    root: Path, book: str, ident: str | None = None
) -> tuple[list[Path], list[str]]:
    book_dir = book_root(root, book)
    if not book_dir.is_dir():
        return [], [_fail(book, "book root does not exist")]
    checkpoints = book_dir / "checkpoints"
    if not checkpoints.is_dir():
        return [], [_fail(book, "checkpoints/ directory does not exist")]
    if ident is not None:
        path = checkpoints / ident
        if not path.is_dir():
            return [], [_fail(ident, "checkpoint directory does not exist")]
        return [path], []
    return sorted(path for path in checkpoints.glob("checkpoint-*") if path.is_dir()), []


def project_dirs(
    root: Path, book: str, ident: str | None = None
) -> tuple[list[Path], list[str]]:
    book_dir = book_root(root, book)
    if not book_dir.is_dir():
        return [], [_fail(book, "book root does not exist")]
    projects = book_dir / "projects"
    if not projects.is_dir():
        return [], [_fail(book, "projects/ directory does not exist")]
    if ident is not None:
        path = projects / ident
        if not path.is_dir():
            return [], [_fail(ident, "project directory does not exist")]
        return [path], []
    return sorted(path for path in projects.glob("project-*") if path.is_dir()), []


def content_dirs(
    root: Path, book: str, ident: str | None = None
) -> tuple[list[tuple[Path, str]], list[str]]:
    if ident is not None:
        if ident.startswith("checkpoint-"):
            paths, findings = checkpoint_dirs(root, book, ident)
            return [(path, "checkpoint") for path in paths], findings
        if ident.startswith("project-"):
            paths, findings = project_dirs(root, book, ident)
            return [(path, "project") for path in paths], findings
        paths, findings = unit_dirs(root, book, ident)
        return [(path, "unit") for path in paths], findings
    units, findings = unit_dirs(root, book)
    checkpoints, checkpoint_findings = checkpoint_dirs(root, book)
    findings.extend(checkpoint_findings)
    projects, project_findings = project_dirs(root, book)
    findings.extend(project_findings)
    paths = [(path, "unit") for path in units]
    paths.extend((path, "checkpoint") for path in checkpoints)
    paths.extend((path, "project") for path in projects)
    return paths, list(dict.fromkeys(findings))


def milestone_notebooks(root: Path, book: str) -> list[Path]:
    """Project milestone notebooks: ``<book>/projects/*/milestones/*.ipynb``, sorted.

    Milestone notebooks are a first-class gated artifact (executed, hygiene/seed-checked,
    concept-scanned) but are NOT ``project-*`` curriculum-map entries, so they never reach
    ``project_dirs``/coverage/prereq/capstone. Fail-closed: a missing ``projects/`` or
    ``milestones/`` directory yields an empty list, not an error. Dotfiles are skipped so a stray
    ``.ipynb_checkpoints`` or other hidden notebook is never swept. The ``projects/*/milestones/``
    glob also excludes ``projects/.gitkeep``, ``projects/bookrec/tests/``, ``__pycache__`` and
    ``pyproject.toml`` by construction.
    """
    projects = book_root(root, book) / "projects"
    if not projects.is_dir():
        return []
    return sorted(
        path
        for path in projects.glob("*/milestones/*.ipynb")
        if path.is_file() and not path.name.startswith(".")
    )


def _milestone_scope(path: Path) -> str:
    """Identify a milestone notebook by ``<project>/<notebook>`` (e.g. ``bookrec/m1.ipynb``)."""
    return f"{path.parents[1].name}/{path.name}"


def read_nb(path: Path):
    return nbformat.read(path, as_version=4)


def code_cells(notebook):
    return [cell for cell in notebook.cells if cell.cell_type == "code"]


def tags(cell) -> list[str]:
    return cell.get("metadata", {}).get("tags", [])


def _strip_markdown_fences(source: str) -> str:
    lines = []
    fence_character = None
    fence_width = 0
    for line in source.splitlines():
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if fence_character is None:
            if marker:
                fence_character = marker.group(1)[0]
                fence_width = len(marker.group(1))
                lines.append("")
            else:
                lines.append(line)
            continue
        is_closing = (
            marker is not None
            and marker.group(1)[0] == fence_character
            and len(marker.group(1)) >= fence_width
            and not line[marker.end() :].strip()
        )
        lines.append("")
        if is_closing:
            fence_character = None
            fence_width = 0
    return "\n".join(lines)


def _markdown_heading_occurrences(notebook, pattern) -> list[tuple[str, int]]:
    return [
        (match.group(), cell_index)
        for cell_index, cell in enumerate(notebook.cells)
        if cell.cell_type == "markdown"
        for match in pattern.finditer(_strip_markdown_fences(cell.source))
    ]


def _has_markdown_heading(source: str, heading: str) -> bool:
    return bool(
        re.search(
            rf"^{re.escape(heading)}[ \t]*$",
            _strip_markdown_fences(source),
            re.MULTILINE,
        )
    )


def _sanitized_code_source(source: str) -> str:
    return "\n".join(
        "" if line.lstrip().startswith(("%", "!")) else line
        for line in source.splitlines()
    )


def _is_random_attribute(node, random_names: set[str]) -> bool:
    return (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in random_names
    )


def _is_seed_four_call(node, random_names: set[str]) -> bool:
    return (
        isinstance(node, ast.Call)
        and _is_random_attribute(node.func, random_names)
        and node.func.attr == "seed"
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, int)
        and not isinstance(node.args[0].value, bool)
        and node.args[0].value == 4
    )


def _parse_code_cells(notebook) -> tuple[list, list[tuple[int, ast.AST]]]:
    """Return (code cells, [(index, AST)]), tolerating magics/syntax errors as the policy does."""
    codes = code_cells(notebook)
    parsed = []
    for cell_index, cell in enumerate(codes):
        try:
            tree = ast.parse(cell.source)
        except SyntaxError:
            try:
                tree = ast.parse(_sanitized_code_source(cell.source))
            except SyntaxError:
                continue
        parsed.append((cell_index, tree))
    return codes, parsed


def _random_usage(parsed: list[tuple[int, ast.AST]]) -> tuple[list, list]:
    """Return (seed_positions, use_positions) for stdlib ``random`` across parsed cells.

    A position is ``(cell_index, lineno, col_offset)``. ``seed_positions`` are the ``random.seed(4)``
    calls; ``use_positions`` are every other ``random.<attr>`` access. Shared by the solution seed
    policy and the milestone seed policy so both enforce the identical fixed-seed-before-use rule.
    """
    random_names = {"random"}
    seed_attributes = set()
    seed_positions = []
    use_positions = []
    for cell_index, tree in parsed:
        events = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.Call, ast.Attribute))
        ]
        events.sort(
            key=lambda node: (
                node.lineno,
                node.col_offset,
                0 if isinstance(node, ast.Import) else 1 if isinstance(node, ast.Call) else 2,
            )
        )
        for node in events:
            if isinstance(node, ast.Import):
                random_names.update(
                    alias.asname
                    for alias in node.names
                    if alias.name == "random" and alias.asname is not None
                )
            elif isinstance(node, ast.Call) and _is_seed_four_call(node, random_names):
                seed_attributes.add(id(node.func))
            elif isinstance(node, ast.Attribute) and _is_random_attribute(node, random_names):
                position = (cell_index, node.lineno, node.col_offset)
                if id(node) in seed_attributes:
                    seed_positions.append(position)
                else:
                    use_positions.append(position)
    return seed_positions, use_positions


def _numpy_random_attr(
    node, numpy_names: set[str], numpy_random_names: set[str]
) -> str | None:
    """Return the numpy-random function ``<attr>`` that ``node`` accesses, or ``None``.

    Two access shapes count, and nothing else:

    * ``<numpy>.random.<attr>`` — the two-level attribute off a numpy package name
      (``import numpy`` / ``import numpy as np``);
    * ``<numpy_random>.<attr>`` — a one-level attribute off a name bound directly to the
      ``numpy.random`` module (``import numpy.random as npr``, ``from numpy import random as rng``).

    The bare ``np.random`` module access and non-random numpy (``np.array``, ``np.argsort``,
    ``np.allclose``, ...) never match.
    """
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "random"
        and isinstance(node.value.value, ast.Name)
        and node.value.value.id in numpy_names
    ):
        return node.attr
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in numpy_random_names
    ):
        return node.attr
    return None


def _is_none_literal(node) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def _call_is_seeded(call: ast.Call) -> bool:
    """Does ``call`` pass a deterministic seed (not ``None``, not absent)?

    The seed is the first positional argument or a ``seed=`` keyword. A seed of the literal ``None``
    (``default_rng(None)``, ``default_rng(seed=None)``, ``np.random.seed(None)``) is nondeterministic
    and is treated as **unseeded**; a missing seed is unseeded too. Any non-``None`` value — a
    literal or a variable/expression — counts as seeded (a bare variable is given the benefit of the
    doubt to avoid false positives).
    """
    seed_value = None
    if call.args:
        seed_value = call.args[0]
    else:
        for keyword in call.keywords:
            if keyword.arg == "seed":
                seed_value = keyword.value
                break
    return seed_value is not None and not _is_none_literal(seed_value)


def _numpy_random_usage(
    parsed: list[tuple[int, ast.AST]],
) -> tuple[list, list, list]:
    """Return ``(seed_positions, use_positions, unseeded_generator_positions)`` for numpy RNG.

    The numpy counterpart to :func:`_random_usage`; it fails closed in three ways:

    * an **unseeded** ``default_rng()`` — no seed, or a ``None`` seed (``default_rng()``,
      ``default_rng(None)``, ``default_rng(seed=None)``) — is an unseeded ``Generator`` and is
      recorded in ``unseeded_generator_positions``. A deterministic ``default_rng(0)`` is fine, as
      is a name later bound to it (``rng = np.random.default_rng(0); rng.random()`` — ``rng`` is not
      a numpy module name, so it is never a legacy use).
    * a **legacy global** call ``np.random.<func>(...)`` (``random``/``rand``/``randint``/
      ``choice``/``shuffle``/``normal``/...) is a *use* recorded in ``use_positions``; it must be
      preceded by a deterministic ``np.random.seed(<seed>)`` (``seed_positions``), the same
      seed-before-use rule the stdlib detector enforces. ``seed`` and ``default_rng`` are not uses,
      and ``np.random.seed(None)`` does not count as a seed.

    The ``numpy.random`` module is tracked under every binding shape: ``import numpy[/.random]``,
    ``import numpy as np``, ``import numpy.random as npr``, ``from numpy.random import default_rng``,
    and ``from numpy import random[ as rng]``. Non-random numpy (``np.array``, ``np.argsort``,
    ``np.allclose``, ...) and generator-method calls on a bound name are never flagged.
    """
    numpy_names = {"numpy"}
    numpy_random_names: set[str] = set()
    default_rng_names: set[str] = set()
    seed_positions = []
    use_positions = []
    unseeded_generator_positions = []
    for cell_index, tree in parsed:
        events = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.Call, ast.Attribute))
        ]
        events.sort(
            key=lambda node: (
                node.lineno,
                node.col_offset,
                0
                if isinstance(node, (ast.Import, ast.ImportFrom))
                else 1
                if isinstance(node, ast.Call)
                else 2,
            )
        )
        for node in events:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "numpy":
                        numpy_names.add(alias.asname or alias.name)
                    elif alias.name == "numpy.random" and alias.asname:
                        numpy_random_names.add(alias.asname)
            elif isinstance(node, ast.ImportFrom):
                if node.module == "numpy.random":
                    default_rng_names.update(
                        alias.asname or alias.name
                        for alias in node.names
                        if alias.name == "default_rng"
                    )
                elif node.module == "numpy":
                    numpy_random_names.update(
                        alias.asname or alias.name
                        for alias in node.names
                        if alias.name == "random"
                    )
            elif isinstance(node, ast.Call):
                position = (cell_index, node.lineno, node.col_offset)
                func = node.func
                func_attr = _numpy_random_attr(func, numpy_names, numpy_random_names)
                is_default_rng = func_attr == "default_rng" or (
                    isinstance(func, ast.Name) and func.id in default_rng_names
                )
                if is_default_rng:
                    if not _call_is_seeded(node):
                        unseeded_generator_positions.append(position)
                    continue
                if func_attr == "seed" and _call_is_seeded(node):
                    seed_positions.append(position)
            elif isinstance(node, ast.Attribute):
                attr = _numpy_random_attr(node, numpy_names, numpy_random_names)
                if attr is not None and attr not in {"seed", "default_rng"}:
                    use_positions.append((cell_index, node.lineno, node.col_offset))
    return seed_positions, use_positions, unseeded_generator_positions


def _solution_policy_findings(scope: str, notebook) -> list[str]:
    findings = []
    codes, parsed = _parse_code_cells(notebook)

    def _non_vacuous_assert(tree) -> bool:
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert) and not is_tautology(node.test):
                return True
        return False

    assert_count = sum(_non_vacuous_assert(tree) for _cell_index, tree in parsed)
    if assert_count < 3:
        findings.append(_fail(scope, "solutions need >=3 non-vacuous assert cells"))
    for cell in codes:
        if INTERACTIVE.search(cell.source):
            findings.append(_fail(scope, "solutions call input()"))
        if GUI_IMPORT.search(cell.source):
            findings.append(_fail(scope, "solutions import a GUI"))
        if RANDOM_FROM_IMPORT.search(cell.source):
            findings.append(_fail(scope, "solutions use 'from random import'"))
    seed_positions, use_positions = _random_usage(parsed)
    if seed_positions or use_positions:
        first_use = min(use_positions, default=None)
        if not seed_positions:
            findings.append(_fail(scope, "solutions use random without random.seed(4)"))
        elif first_use is not None and min(seed_positions) >= first_use:
            findings.append(_fail(scope, "solutions: random.seed(4) must precede first use"))
    numpy_seed, numpy_use, numpy_unseeded = _numpy_random_usage(parsed)
    if numpy_unseeded:
        findings.append(_fail(scope, "solutions use numpy default_rng() without a seed"))
    if numpy_use:
        first_numpy_use = min(numpy_use)
        if not numpy_seed:
            findings.append(_fail(scope, "solutions use numpy random without np.random.seed(...)"))
        elif min(numpy_seed) >= first_numpy_use:
            findings.append(_fail(scope, "solutions: np.random.seed(...) must precede first use"))
    return findings


def _top_level_assert(source: str) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return any(isinstance(node, ast.Assert) and not is_tautology(node.test) for node in tree.body)


def lesson_solutions_policy_findings(unit_dir: Path, tryits) -> list[str]:
    """The explicit `lesson-solutions.ipynb` policy (design 015 D4; plan tryit-001 A.5), for the
    unit's Try-its (`tools.tryits.unit_tryits`):

    - **assert floor:** each case-backed Try-it's solution cell has a top-level non-vacuous assert
      (a `stdin-case` cell is exempt: it never runs in the notebook, and the case machinery checks
      it on all 10 stdin cases); a `self-check` Try-it's has none;
    - **`stdin-case`:** a solution cell may read `input()` only when tagged `stdin-case` and only
      when `cases.yaml` declares the stdin form for its Try-it; the tag means nothing elsewhere;
    - no GUI import (a turtle Try-it installs the stub and runs its asset), no
      `from random import`, and `random.seed(4)` before any `random` use (the solutions policy).
    """
    from tools.tryits import LESSON_SOLUTIONS, STDIN_CASE_TAG

    path = Path(unit_dir) / LESSON_SOLUTIONS
    if not path.is_file():
        return []
    scope = f"{Path(unit_dir).name}/{LESSON_SOLUTIONS}"
    findings: list[str] = []
    for tryit in tryits:
        cell = tryit.solution
        if cell is None:
            continue
        where = f"Try-it {tryit.id}"
        stdin_case = STDIN_CASE_TAG in tags(cell)
        if stdin_case and tryit.form != "stdin":
            findings.append(_fail(scope, f"{where}: `{STDIN_CASE_TAG}` needs the stdin form "
                                         "declared in cases.yaml"))
        if INTERACTIVE.search(cell.source) and not (stdin_case and tryit.form == "stdin"):
            findings.append(_fail(scope, f"{where}: the solution calls input() (only a "
                                         f"`{STDIN_CASE_TAG}` cell of a stdin Try-it may)"))
        if tryit.check == "cases" and not stdin_case and not _top_level_assert(cell.source):
            findings.append(_fail(scope, f"{where}: a case-backed Try-it's solution needs a "
                                         "top-level non-vacuous assert"))
        if tryit.check == "self-check" and _top_level_assert(cell.source):
            findings.append(_fail(scope, f"{where}: a self-check Try-it's solution has no "
                                         "asserts"))
    notebook = read_nb(path)
    codes, parsed = _parse_code_cells(notebook)
    for cell in codes:
        if GUI_IMPORT.search(cell.source):
            findings.append(_fail(scope, f"cell {cell.get('id')}: solutions import a GUI"))
        if RANDOM_FROM_IMPORT.search(cell.source):
            findings.append(_fail(scope, f"cell {cell.get('id')}: solutions use "
                                         "'from random import'"))
    seed_positions, use_positions = _random_usage(parsed)
    if use_positions and (not seed_positions or min(seed_positions) >= min(use_positions)):
        findings.append(_fail(scope, "solutions: random.seed(4) must precede first use"))
    return findings


def layout_findings(root: Path, book: str, unit: str | None = None) -> list[str]:
    units, findings = unit_dirs(root, book, unit)
    if findings:
        return findings
    for unit_dir in units:
        missing = [name for name in REQUIRED_FILES if not (unit_dir / name).is_file()]
        findings.extend(_fail(unit_dir.name, f"missing {name}") for name in missing)
        manifest_path = unit_dir / "manifest.yaml"
        if not manifest_path.is_file():
            continue
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            continue
        concepts = manifest.get("concepts")
        if not isinstance(concepts, dict):
            continue
        # A unit that INTRODUCES, REQUIRES, or PRACTICES turtle ships assets — a unit that
        # merely requires turtle (e.g. unit-05 applies functions to turtle) must still fail
        # closed on missing/unreferenced/uncompilable assets, not just an introducing one.
        uses_turtle = any(
            isinstance(concepts.get(field), list) and "turtle-basics" in concepts[field]
            for field in ("introduces", "requires", "practices")
        )
        assets = unit_dir / "assets"
        if uses_turtle and not assets.is_dir():
            findings.append(_fail(unit_dir.name, "uses turtle but has no assets/"))
            continue
        findings.extend(
            _assets_reference_findings(
                unit_dir,
                ("lesson.ipynb", "exercises.ipynb", "solutions.ipynb", "lesson-solutions.ipynb"),
            )
        )
    return findings


def _assets_reference_findings(entry_dir: Path, notebook_names) -> list[str]:
    """For ANY entry with an assets/ dir (turtle or Plan-036 stdin): referenced assets must exist and
    every asset must compile."""
    assets = entry_dir / "assets"
    if not assets.is_dir():
        return []
    findings: list[str] = []
    referenced: set[str] = set()
    for name in notebook_names:
        path = entry_dir / name
        if path.is_file():
            for cell in read_nb(path).cells:
                referenced.update(ASSET_REF.findall(cell.source))
    for reference in sorted(referenced):
        if not (entry_dir / reference).is_file():
            findings.append(_fail(entry_dir.name, f"references missing {reference}"))
    # assets/verify/*.py (plan 094: answer-checking evaluators imported by verify cells) compile too.
    scripts = sorted(assets.glob("*.py")) + sorted((assets / "verify").glob("*.py"))
    for script in scripts:
        with tempfile.NamedTemporaryFile(suffix=".pyc", delete=False) as compiled:
            compiled_path = Path(compiled.name)
        try:
            py_compile.compile(str(script), cfile=str(compiled_path), doraise=True)
        except py_compile.PyCompileError:
            name = script.relative_to(assets).as_posix()
            findings.append(_fail(entry_dir.name, f"asset {name} does not compile"))
        finally:
            compiled_path.unlink(missing_ok=True)
    return findings


def manifest_findings(root: Path, book: str, unit: str | None = None) -> list[str]:
    contents, findings = content_dirs(root, book, unit)
    if findings:
        return findings
    map_path = book_root(root, book) / "curriculum/coverage-map.yaml"
    data = yaml.safe_load(map_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return [_fail(book, "coverage-map.yaml must be a mapping")]
    map_entries = data.get("entries")
    if not isinstance(map_entries, list):
        return [_fail(book, "coverage-map entries must be a list")]
    if any(not isinstance(entry, dict) for entry in map_entries):
        return [_fail(book, "coverage-map entries must be mappings")]
    map_version = data.get("map_version")
    if map_version not in MANIFEST_CONCEPT_KEYS:
        return [_fail(book, "coverage-map map_version must be 1 or 2")]
    if map_version == 2 and not book_flag(root, book, "patterns"):
        return [_fail(book, "map_version 2 is only supported for patterns books")]
    for index, entry in enumerate(map_entries):
        if not isinstance(entry.get("id"), str):
            return [_fail(book, f"coverage-map entry {index} id must be a string")]
    entries = {entry.get("id"): entry for entry in map_entries}
    for content_dir, expected_kind in contents:
        path = content_dir / "manifest.yaml"
        if not path.is_file():
            findings.append(_fail(content_dir.name, "missing manifest.yaml"))
            continue
        manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            findings.append(_fail(content_dir.name, "manifest must be a mapping"))
            continue
        flagged = {key for key in set(manifest) - MANIFEST_KEYS if key in FLAGGED_MANIFEST_KEYS}
        misplaced = sorted(
            key for key in flagged if not book_flag(root, book, FLAGGED_MANIFEST_KEYS[key])
        )
        if misplaced:
            findings.extend(
                _fail(
                    content_dir.name,
                    f"manifest key {key!r} is only allowed in books with the "
                    f"{FLAGGED_MANIFEST_KEYS[key]!r} flag",
                )
                for key in misplaced
            )
            continue
        if set(manifest) - flagged != MANIFEST_KEYS:
            findings.append(_fail(content_dir.name, f"manifest keys {set(manifest)}"))
            continue
        if manifest["kind"] != expected_kind:
            findings.append(_fail(content_dir.name, f"kind must be {expected_kind}"))
        blueprint_version = manifest["blueprint_version"]
        if blueprint_version != map_version:
            if map_version == 1:
                findings.append(
                    _fail(content_dir.name, "blueprint_version must be 1")
                )
            else:
                findings.append(
                    _fail(
                        content_dir.name,
                        f"blueprint_version {blueprint_version} differs from "
                        f"coverage-map map_version {map_version}",
                    )
                )
        if manifest["provenance"] != "original":
            findings.append(_fail(content_dir.name, "provenance must be original"))
        if manifest["id"] != content_dir.name:
            findings.append(_fail(content_dir.name, "id does not match directory"))
            continue
        entry = entries.get(manifest["id"])
        if entry is None:
            findings.append(_fail(content_dir.name, "not in coverage map"))
            continue
        if entry.get("kind") != expected_kind:
            findings.append(_fail(content_dir.name, "kind differs from coverage map"))
        if manifest["lessons"] != entry.get("lessons"):
            findings.append(_fail(content_dir.name, "lessons differs from coverage map"))
        concepts = manifest["concepts"]
        if not isinstance(concepts, dict):
            findings.append(_fail(content_dir.name, "manifest concepts must be a mapping"))
            continue
        if set(concepts) != MANIFEST_CONCEPT_KEYS[map_version]:
            findings.append(_fail(content_dir.name, f"concept keys {set(concepts)}"))
            continue
        for field in ("introduces", "requires", "practices"):
            if not isinstance(concepts[field], list):
                findings.append(
                    _fail(content_dir.name, f"manifest concepts.{field} must be a list")
                )
                continue
            if not all(isinstance(value, str) for value in concepts[field]):
                findings.append(
                    _fail(
                        content_dir.name,
                        f"manifest concepts.{field} must be a list of ids",
                    )
                )
                continue
            map_values = entry.get(field)
            if not isinstance(map_values, list):
                findings.append(
                    _fail(book, f"coverage-map {entry.get('id')}.{field} must be a list")
                )
                continue
            if not all(isinstance(value, str) for value in map_values):
                findings.append(
                    _fail(
                        book,
                        f"coverage-map {entry.get('id')}.{field} must be a list of ids",
                    )
                )
                continue
            if sorted(concepts[field]) != sorted(map_values):
                findings.append(_fail(content_dir.name, f"{field} differs from coverage map"))
        if map_version == 2:
            manifest_auxiliary_entry = {
                "kind": expected_kind,
                **concepts,
            }
            findings.extend(
                _fail(content_dir.name, detail)
                for detail in auxiliary_schema_details(manifest_auxiliary_entry, root, book)
            )
            map_auxiliary_details = auxiliary_schema_details(entry, root, book)
            findings.extend(
                _fail(book, f"coverage-map {entry.get('id')}.{detail}")
                for detail in map_auxiliary_details
            )
            manifest_auxiliary = concepts["auxiliary"]
            map_auxiliary = entry.get("auxiliary")
            if (
                isinstance(manifest_auxiliary, list)
                and all(isinstance(value, str) for value in manifest_auxiliary)
                and isinstance(map_auxiliary, list)
                and all(isinstance(value, str) for value in map_auxiliary)
                and sorted(manifest_auxiliary) != sorted(map_auxiliary)
            ):
                findings.append(
                    _fail(content_dir.name, "auxiliary differs from coverage map")
                )
    return findings


def hygiene_findings(root: Path, book: str, unit: str | None = None) -> list[str]:
    contents, findings = content_dirs(root, book, unit)
    if findings:
        return findings
    for content_dir, kind in contents:
        notebook_name = {
            "unit": "exercises.ipynb",
            "checkpoint": "checkpoint.ipynb",
            "project": "brief.ipynb",
        }[kind]
        path = content_dir / notebook_name
        if not path.is_file():
            findings.append(_fail(content_dir.name, f"missing {notebook_name}"))
            continue
        notebook = read_nb(path)
        for index, cell in enumerate(code_cells(notebook)):
            if cell.outputs:
                findings.append(
                    _fail(content_dir.name, f"{notebook_name[:-6]} code cell {index} has outputs")
                )
            if cell.execution_count is not None:
                findings.append(
                    _fail(content_dir.name, f"{notebook_name[:-6]} code cell {index} is executed")
                )
        if kind == "unit":
            has_solution_heading = any(
                SOLUTION_HEADING.search(cell.source) for cell in notebook.cells
            )
        else:
            has_solution_heading = bool(
                _markdown_heading_occurrences(notebook, SOLUTION_HEADING)
            )
        if has_solution_heading:
            detail = (
                "exercises contain a solution heading"
                if kind == "unit"
                else f"{kind} contains a solution heading"
            )
            findings.append(_fail(content_dir.name, detail))
        if kind == "unit":
            findings.extend(_starter_hygiene_findings(content_dir))
    return findings


def _starter_hygiene_findings(unit_dir: Path) -> list[str]:
    """A lesson's Try-it starters carry no outputs and no execution_count (plan tryit-001 A.1)."""
    from tools.tryits import lesson_tryits

    path = unit_dir / "lesson.ipynb"
    if not path.is_file():
        return []
    found, _form = lesson_tryits(read_nb(path).cells)
    findings = []
    for tryit in found:
        starter = tryit.starter
        if starter is None:
            continue
        if starter.get("outputs"):
            findings.append(_fail(unit_dir.name, f"Try-it {tryit.id}: starter cell "
                                                 f"{starter.get('id')} has outputs"))
        if starter.get("execution_count") is not None:
            findings.append(_fail(unit_dir.name, f"Try-it {tryit.id}: starter cell "
                                                 f"{starter.get('id')} is executed"))
    return findings


def exercise_structure_findings(
    root: Path, book: str, unit: str | None = None, *, stretch_only: bool = False
) -> list[str]:
    units, findings = unit_dirs(root, book, unit)
    if findings:
        return findings
    for unit_dir in units:
        path = unit_dir / "exercises.ipynb"
        if not path.is_file():
            findings.append(_fail(unit_dir.name, "missing exercises.ipynb"))
            continue
        notebook = read_nb(path)
        if not stretch_only:
            markdown = "\n".join(
                cell.source for cell in notebook.cells if cell.cell_type == "markdown"
            )
            count = len(EXERCISE_HEADING.findall(markdown))
            if count < 6:
                findings.append(_fail(unit_dir.name, f"{count} exercise headings (<6)"))
        stretch = [cell for cell in notebook.cells if "stretch" in tags(cell)]
        if len(stretch) < 2:
            findings.append(_fail(unit_dir.name, f"{len(stretch)} stretch-tagged cells (<2)"))
    return findings


def solutions_structure_findings(root: Path, book: str, unit: str | None = None) -> list[str]:
    units, findings = unit_dirs(root, book, unit)
    if findings:
        return findings
    for unit_dir in units:
        exercises_path = unit_dir / "exercises.ipynb"
        solutions_path = unit_dir / "solutions.ipynb"
        missing = [p.name for p in (exercises_path, solutions_path) if not p.is_file()]
        if missing:
            findings.extend(_fail(unit_dir.name, f"missing {name}") for name in missing)
            continue
        exercises = read_nb(exercises_path)
        solutions = read_nb(solutions_path)
        markdown = "\n".join(
            cell.source for cell in exercises.cells if cell.cell_type == "markdown"
        )
        headings = EXERCISE_HEADING.findall(markdown)
        sequence = [(cell.cell_type, cell.source) for cell in solutions.cells]
        for heading in headings:
            index = next(
                (
                    i
                    for i, (cell_type, source) in enumerate(sequence)
                    if cell_type == "markdown"
                    and re.search(rf"^{re.escape(heading)}\b", source, re.MULTILINE)
                ),
                None,
            )
            if index is None:
                findings.append(_fail(unit_dir.name, f"solutions missing '{heading}'"))
                continue
            following = []
            for cell_type, source in sequence[index + 1 :]:
                if cell_type == "markdown" and EXERCISE_HEADING.search(source):
                    break
                following.append(cell_type)
            if "code" not in following:
                findings.append(_fail(unit_dir.name, f"solutions: no code under '{heading}'"))
        # Plan 036: stdin-model judge-book entries are verified by judge-check, not solve()+asserts.
        if not is_judged_entry(root, book, unit_dir):
            findings.extend(_solution_policy_findings(unit_dir.name, solutions))
        findings.extend(_tryit_structure_findings(root, book, unit_dir))
    return findings


def _tryit_structure_findings(root: Path, book: str, unit_dir: Path) -> list[str]:
    """`lesson-solutions.ipynb`'s structure and policy (plan tryit-001 A.5): its `#### Try it:`
    headings mirror the lesson's, in order, with matching `tryit:` ids and titles, one solution
    cell each; then `lesson_solutions_policy_findings`."""
    from tools.tryits import has_tryits, notebook_tryits, unit_tryits

    if not has_tryits(unit_dir):
        return []
    _tryits, findings = notebook_tryits(unit_dir)
    tryits, _match = unit_tryits(root, book, unit_dir)
    return findings + lesson_solutions_policy_findings(unit_dir, tryits)


def checkpoint_layout_findings(
    root: Path, book: str, ident: str | None = None
) -> list[str]:
    checkpoints, findings = checkpoint_dirs(root, book, ident)
    if findings:
        return findings
    for checkpoint_dir in checkpoints:
        missing = [
            name for name in CHECKPOINT_REQUIRED_FILES if not (checkpoint_dir / name).is_file()
        ]
        findings.extend(_fail(checkpoint_dir.name, f"missing {name}") for name in missing)
        findings.extend(
            _assets_reference_findings(checkpoint_dir, ("checkpoint.ipynb", "solutions.ipynb"))
        )
    return findings


def checkpoint_question_range(root: Path, book: str) -> tuple[int, int]:
    """Allowed checkpoint question counts (inclusive): 6–10 on ``acsl``-flag books (plan 094: a
    contest practice holds 6 short answers plus programming/extra items), 6–8 elsewhere."""
    return (6, 10) if book_flag(root, book, "acsl") else (6, 8)


def checkpoint_question_findings(
    root: Path, book: str, ident: str | None = None
) -> list[str]:
    checkpoints, findings = checkpoint_dirs(root, book, ident)
    if findings:
        return findings
    low, high = checkpoint_question_range(root, book)
    for checkpoint_dir in checkpoints:
        path = checkpoint_dir / "checkpoint.ipynb"
        if not path.is_file():
            findings.append(_fail(checkpoint_dir.name, "missing checkpoint.ipynb"))
            continue
        notebook = read_nb(path)
        occurrences = _markdown_heading_occurrences(notebook, QUESTION_HEADING)
        count = len(occurrences)
        if count < low:
            findings.append(_fail(checkpoint_dir.name, f"{count} question headings (<{low})"))
        if count > high:
            findings.append(_fail(checkpoint_dir.name, f"{count} question headings (>{high})"))
        # Only judge numbering when the count is in range — otherwise the count finding
        # above is the story and a numbering finding would just pile on.
        if low <= count <= high:
            numbers = [int(re.search(r"\d+", text).group(0)) for text, _idx in occurrences]
            if numbers != list(range(1, len(numbers) + 1)):
                findings.append(
                    _fail(checkpoint_dir.name,
                          f"question numbers must be sequential 1..N, got {numbers}")
                )
        if any("stretch" in tags(cell) for cell in notebook.cells):
            findings.append(_fail(checkpoint_dir.name, "checkpoint contains stretch-tagged cells"))
        if _markdown_heading_occurrences(notebook, SOLUTION_HEADING):
            findings.append(_fail(checkpoint_dir.name, "checkpoint contains a solution heading"))
    return findings


def checkpoint_solutions_findings(
    root: Path, book: str, ident: str | None = None
) -> list[str]:
    checkpoints, findings = checkpoint_dirs(root, book, ident)
    if findings:
        return findings
    for checkpoint_dir in checkpoints:
        checkpoint_path = checkpoint_dir / "checkpoint.ipynb"
        solutions_path = checkpoint_dir / "solutions.ipynb"
        missing = [
            path.name for path in (checkpoint_path, solutions_path) if not path.is_file()
        ]
        if missing:
            findings.extend(_fail(checkpoint_dir.name, f"missing {name}") for name in missing)
            continue
        checkpoint = read_nb(checkpoint_path)
        solutions = read_nb(solutions_path)
        headings = [
            heading
            for heading, _cell_index in _markdown_heading_occurrences(
                checkpoint, QUESTION_HEADING
            )
        ]
        heading_occurrences = _markdown_heading_occurrences(solutions, QUESTION_HEADING)
        solution_headings = [heading for heading, _cell_index in heading_occurrences]
        unmatched_solution_headings = list(solution_headings)
        missing_heading = False
        for heading in headings:
            try:
                unmatched_solution_headings.remove(heading)
            except ValueError:
                findings.append(_fail(checkpoint_dir.name, f"solutions missing '{heading}'"))
                missing_heading = True
        if not missing_heading and solution_headings != headings:
            findings.append(
                _fail(
                    checkpoint_dir.name,
                    "solutions question headings do not mirror checkpoint",
                )
            )
        if solution_headings == headings:
            for occurrence, (heading, cell_index) in enumerate(heading_occurrences):
                next_cell_index = (
                    heading_occurrences[occurrence + 1][1]
                    if occurrence + 1 < len(heading_occurrences)
                    else len(solutions.cells)
                )
                following = solutions.cells[cell_index + 1 : next_cell_index]
                if not any(cell.cell_type == "code" for cell in following):
                    findings.append(
                        _fail(checkpoint_dir.name, f"solutions: no code under '{heading}'")
                    )
        if not is_judged_entry(root, book, checkpoint_dir):
            findings.extend(_solution_policy_findings(checkpoint_dir.name, solutions))
    return findings


def checkpoint_teacher_notes_findings(
    root: Path, book: str, ident: str | None = None
) -> list[str]:
    checkpoints, findings = checkpoint_dirs(root, book, ident)
    if findings:
        return findings
    for checkpoint_dir in checkpoints:
        path = checkpoint_dir / "teacher-notes.md"
        if not path.is_file():
            continue
        notes = path.read_text(encoding="utf-8")
        for heading in CHECKPOINT_NOTES_HEADINGS:
            if not _has_markdown_heading(notes, heading):
                findings.append(
                    _fail(checkpoint_dir.name, f"teacher notes missing '{heading}'")
                )
    return findings


def project_layout_findings(
    root: Path, book: str, ident: str | None = None
) -> list[str]:
    projects, findings = project_dirs(root, book, ident)
    if findings:
        return findings
    for project_dir in projects:
        missing = [
            name for name in PROJECT_REQUIRED_FILES if not (project_dir / name).is_file()
        ]
        findings.extend(_fail(project_dir.name, f"missing {name}") for name in missing)
        findings.extend(
            _assets_reference_findings(project_dir, ("brief.ipynb", "solutions.ipynb"))
        )
    return findings


def project_milestone_findings(
    root: Path, book: str, ident: str | None = None
) -> list[str]:
    projects, findings = project_dirs(root, book, ident)
    if findings:
        return findings
    for project_dir in projects:
        path = project_dir / "brief.ipynb"
        if not path.is_file():
            findings.append(_fail(project_dir.name, "missing brief.ipynb"))
            continue
        notebook = read_nb(path)
        occurrences = _markdown_heading_occurrences(notebook, MILESTONE_HEADING)
        count = len(occurrences)
        if count < 3:
            findings.append(_fail(project_dir.name, f"{count} milestone headings (<3)"))
        if count > 6:
            findings.append(_fail(project_dir.name, f"{count} milestone headings (>6)"))
        if 3 <= count <= 6:
            numbers = [int(re.search(r"\d+", text).group(0)) for text, _idx in occurrences]
            if numbers != list(range(1, len(numbers) + 1)):
                findings.append(
                    _fail(
                        project_dir.name,
                        f"milestone numbers must be sequential 1..N, got {numbers}",
                    )
                )
        markdown = "\n".join(
            cell.source for cell in notebook.cells if cell.cell_type == "markdown"
        )
        if not _has_markdown_heading(markdown, "## Make it yours"):
            findings.append(_fail(project_dir.name, "missing '## Make it yours'"))
        # The student-facing success criteria must be present in the brief (not only the
        # teacher-notes rubric) so students know what "done" means (gate finding sol #5).
        if not re.search(r"^##\s+Requirements", markdown, re.MULTILINE):
            findings.append(_fail(project_dir.name, "missing '## Requirements' checklist"))
        if _markdown_heading_occurrences(notebook, SOLUTION_HEADING):
            findings.append(_fail(project_dir.name, "project contains a solution heading"))
    return findings


def project_solutions_findings(
    root: Path, book: str, ident: str | None = None
) -> list[str]:
    projects, findings = project_dirs(root, book, ident)
    if findings:
        return findings
    for project_dir in projects:
        path = project_dir / "solutions.ipynb"
        if not path.is_file():
            findings.append(_fail(project_dir.name, "missing solutions.ipynb"))
            continue
        if not is_judged_entry(root, book, project_dir):
            findings.extend(_solution_policy_findings(project_dir.name, read_nb(path)))
    return findings


def project_teacher_notes_findings(
    root: Path, book: str, ident: str | None = None
) -> list[str]:
    projects, findings = project_dirs(root, book, ident)
    if findings:
        return findings
    for project_dir in projects:
        path = project_dir / "teacher-notes.md"
        if not path.is_file():
            continue
        notes = path.read_text(encoding="utf-8")
        for heading in PROJECT_NOTES_HEADINGS:
            if not _has_markdown_heading(notes, heading):
                findings.append(
                    _fail(project_dir.name, f"teacher notes missing '{heading}'")
                )
    return findings


def noexec_findings(root: Path, book: str, unit: str | None = None) -> list[str]:
    units, findings = unit_dirs(root, book, unit)
    if findings:
        return findings
    for unit_dir in units:
        path = unit_dir / "lesson.ipynb"
        if not path.is_file():
            findings.append(_fail(unit_dir.name, "lesson.ipynb does not exist"))
            continue
        notebook = read_nb(path)
        if not notebook.cells:
            findings.append(_fail(unit_dir.name, "lesson is empty"))
            continue
        first = notebook.cells[0]
        if first.cell_type != "markdown" or not first.source.strip():
            findings.append(_fail(unit_dir.name, "lesson must open with non-empty markdown"))
        for index, cell in enumerate(code_cells(notebook)):
            if (INTERACTIVE.search(cell.source) or GUI_IMPORT.search(cell.source)) and (
                "no-exec" not in tags(cell)
            ):
                findings.append(
                    _fail(
                        unit_dir.name,
                        f"lesson code cell {index} is interactive/GUI but not no-exec",
                    )
                )
    return findings


def teacher_notes_findings(root: Path, book: str, unit: str | None = None) -> list[str]:
    units, findings = unit_dirs(root, book, unit)
    if findings:
        return findings
    for unit_dir in units:
        path = unit_dir / "teacher-notes.md"
        if not path.is_file():
            continue
        notes = path.read_text(encoding="utf-8")
        for heading in NOTES_HEADINGS:
            if heading not in notes:
                findings.append(_fail(unit_dir.name, f"teacher notes missing '{heading}'"))
    return findings


def prefix_findings(root: Path, book: str) -> list[str]:
    book_path = book_root(root, book)
    data = yaml.safe_load((book_path / "curriculum/coverage-map.yaml").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return [_fail(book, "coverage-map.yaml must be a mapping")]
    entries = data.get("entries")
    if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
        return [_fail(book, "coverage-map entries must be a list of mappings")]
    map_units = [entry.get("id") for entry in entries if entry.get("kind") == "unit"]
    existing = sorted(path.name for path in (book_path / "units").glob("unit-*") if path.is_dir())
    if existing != map_units[: len(existing)]:
        findings = [_fail(book, "unit directories are not the coverage-map prefix")]
    else:
        findings = []
    map_checkpoints = [
        entry.get("id") for entry in entries if entry.get("kind") == "checkpoint"
    ]
    existing_checkpoints = sorted(
        path.name
        for path in (book_path / "checkpoints").glob("checkpoint-*")
        if path.is_dir()
    )
    if existing_checkpoints != map_checkpoints[: len(existing_checkpoints)]:
        findings.append(_fail(book, "checkpoint directories are not the coverage-map prefix"))
    map_projects = [entry.get("id") for entry in entries if entry.get("kind") == "project"]
    existing_projects = sorted(
        path.name for path in (book_path / "projects").glob("project-*") if path.is_dir()
    )
    if existing_projects != map_projects[: len(existing_projects)]:
        findings.append(_fail(book, "project directories are not the coverage-map prefix"))
    return findings


def structure_findings(root: Path, book: str, unit: str | None = None) -> list[str]:
    _, scope_errors = content_dirs(root, book, unit)
    if scope_errors:
        return scope_errors
    if unit is not None and unit.startswith("checkpoint-"):
        findings = checkpoint_layout_findings(root, book, unit)
        findings += checkpoint_question_findings(root, book, unit)
        findings += checkpoint_solutions_findings(root, book, unit)
        findings += checkpoint_teacher_notes_findings(root, book, unit)
    elif unit is not None and unit.startswith("project-"):
        findings = project_layout_findings(root, book, unit)
        findings += project_milestone_findings(root, book, unit)
        findings += project_solutions_findings(root, book, unit)
        findings += project_teacher_notes_findings(root, book, unit)
    else:
        findings = layout_findings(root, book, unit)
        findings += exercise_structure_findings(root, book, unit)
        findings += solutions_structure_findings(root, book, unit)
        findings += teacher_notes_findings(root, book, unit)
    if unit is None:
        findings += checkpoint_layout_findings(root, book)
        findings += checkpoint_question_findings(root, book)
        findings += checkpoint_solutions_findings(root, book)
        findings += checkpoint_teacher_notes_findings(root, book)
        findings += project_layout_findings(root, book)
        findings += project_milestone_findings(root, book)
        findings += project_solutions_findings(root, book)
        findings += project_teacher_notes_findings(root, book)
        findings += prefix_findings(root, book)
    # Sub-checks and layout may report the same missing file; keep one line each.
    return list(dict.fromkeys(findings))


def execute_notebooks(
    root: Path,
    book: str,
    notebook_name: str,
    unit: str | None = None,
    *,
    include_checkpoints: bool = False,
    optional: bool = False,
) -> list[str]:
    """Execute `notebook_name` in each entry, `no-exec` cells dropped; a lesson also drops its
    Try-it starters, and `lesson-solutions.ipynb` its `stdin-case` cells (plan tryit-001). With
    `optional`, an entry without the notebook is skipped instead of failing."""
    if include_checkpoints:
        contents, findings = content_dirs(root, book, unit)
        directories = [path for path, _kind in contents]
    else:
        directories, findings = unit_dirs(root, book, unit)
    if findings:
        return findings
    for content_dir in directories:
        # A judge-book entry's programming solutions are no-exec display cells mirroring the judged
        # assets/*.py (executing them would hang on stdin; judge-check verifies them). The no-exec
        # filter drops them, so what runs is the live cells, e.g. short-answer `verify` cells
        # (design 009 D4). A notebook with no live code cell left (usaco-bronze's display-only
        # solutions) has nothing to execute and is skipped.
        path = content_dir / notebook_name
        if not path.is_file():
            if not optional:
                findings.append(_fail(content_dir.name, f"{notebook_name} does not exist"))
            continue
        notebook = read_nb(path)
        notebook.cells = _runnable_cells(notebook, notebook_name)
        if not code_cells(notebook):
            continue
        try:
            NotebookClient(
                notebook,
                timeout=120,
                kernel_name="python3",
                resources={"metadata": {"path": str(content_dir)}},
            ).execute()
        except Exception as error:  # noqa: BLE001 - nbclient startup/execution failures vary
            summary = str(error).splitlines()[-1] if str(error) else type(error).__name__
            findings.append(
                _fail(content_dir.name, f"{notebook_name} execution failed: {summary}")
            )
    return findings


def _runnable_cells(notebook, notebook_name: str) -> list:
    """The cells nbclient runs: never `no-exec`; in a lesson never a Try-it starter (it would rebind
    later demos' names); in `lesson-solutions.ipynb` never a `stdin-case` cell (`input()` raises)."""
    from tools.tryits import LESSON_SOLUTIONS, STDIN_CASE_TAG, starter_ids

    dropped = starter_ids(notebook) if notebook_name == "lesson.ipynb" else set()
    return [cell for cell in notebook.cells
            if "no-exec" not in tags(cell) and cell.get("id") not in dropped
            and not (notebook_name == LESSON_SOLUTIONS and STDIN_CASE_TAG in tags(cell))]


def _execute_notebook_path(path: Path) -> str | None:
    """Execute one notebook top-to-bottom (no-exec cells dropped). Return a finding or None."""
    notebook = read_nb(path)
    notebook.cells = [cell for cell in notebook.cells if "no-exec" not in tags(cell)]
    if not code_cells(notebook):
        return None
    try:
        NotebookClient(
            notebook,
            timeout=120,
            kernel_name="python3",
            resources={"metadata": {"path": str(path.parent)}},
        ).execute()
    except Exception as error:  # noqa: BLE001 - nbclient startup/execution failures vary
        summary = str(error).splitlines()[-1] if str(error) else type(error).__name__
        return _fail(_milestone_scope(path), f"execution failed: {summary}")
    return None


def exec_milestones_findings(root: Path, book: str) -> list[str]:
    """Execute every milestone notebook top-to-bottom (fixed-seed demonstrations)."""
    findings = []
    for path in milestone_notebooks(root, book):
        finding = _execute_notebook_path(path)
        if finding:
            findings.append(finding)
    return findings


def exec_solutions_findings(root: Path, book: str, unit: str | None = None) -> list[str]:
    findings = execute_notebooks(
        root,
        book,
        "solutions.ipynb",
        unit,
        include_checkpoints=True,
    )
    # A unit's lesson-solutions.ipynb (its Try-its' solutions, plan tryit-001 A.5) runs too.
    findings.extend(execute_notebooks(root, book, "lesson-solutions.ipynb", unit,
                                      include_checkpoints=True, optional=True))
    # Milestone notebooks are book-level demonstrations (not per-unit), so they join exec-solutions
    # only on a whole-book run, routed under the book's dependency group exactly as units are.
    if unit is None:
        findings.extend(exec_milestones_findings(root, book))
    return findings


def milestone_hygiene_findings(root: Path, book: str, unit: str | None = None) -> list[str]:
    """Hygiene + seed policy for milestone notebooks (no existing solutions-hygiene hook to reuse).

    A milestone notebook is committed cleared (no stored ``outputs``, ``execution_count is None``)
    and runs clean with fixed seeds: no ``input()``/GUI, no bare ``from random import``, and any
    ``random`` use is preceded by ``random.seed(4)`` — the same seed policy the solution notebooks
    obey, via the shared ``_random_usage`` machinery.
    """
    del unit  # milestone notebooks are a book-level artifact, not keyed to a unit
    findings: list[str] = []
    for path in milestone_notebooks(root, book):
        scope = _milestone_scope(path)
        notebook = read_nb(path)
        for index, cell in enumerate(code_cells(notebook)):
            if cell.outputs:
                findings.append(_fail(scope, f"milestone code cell {index} has outputs"))
            if cell.execution_count is not None:
                findings.append(_fail(scope, f"milestone code cell {index} is executed"))
        codes, parsed = _parse_code_cells(notebook)
        for cell in codes:
            if INTERACTIVE.search(cell.source):
                findings.append(_fail(scope, "milestone calls input()"))
            if GUI_IMPORT.search(cell.source):
                findings.append(_fail(scope, "milestone imports a GUI"))
            if RANDOM_FROM_IMPORT.search(cell.source):
                findings.append(_fail(scope, "milestone uses 'from random import'"))
        seed_positions, use_positions = _random_usage(parsed)
        if seed_positions or use_positions:
            first_use = min(use_positions, default=None)
            if not seed_positions:
                findings.append(_fail(scope, "milestone uses random without random.seed(4)"))
            elif first_use is not None and min(seed_positions) >= first_use:
                findings.append(_fail(scope, "milestone: random.seed(4) must precede first use"))
        numpy_seed, numpy_use, numpy_unseeded = _numpy_random_usage(parsed)
        if numpy_unseeded:
            findings.append(_fail(scope, "milestone uses numpy default_rng() without a seed"))
        if numpy_use:
            first_numpy_use = min(numpy_use)
            if not numpy_seed:
                findings.append(
                    _fail(scope, "milestone uses numpy random without np.random.seed(...)")
                )
            elif min(numpy_seed) >= first_numpy_use:
                findings.append(
                    _fail(scope, "milestone: np.random.seed(...) must precede first use")
                )
    return findings


def exec_lessons_findings(root: Path, book: str, unit: str | None = None) -> list[str]:
    return execute_notebooks(root, book, "lesson.ipynb", unit)


def _executed_lesson(notebook, unit_dir: Path):
    """Run the same ordered, no-exec-filtered cells as exec-lessons."""
    running = copy.deepcopy(notebook)
    running.cells = _runnable_cells(running, "lesson.ipynb")
    return NotebookClient(
        running,
        timeout=120,
        kernel_name="python3",
        allow_errors=True,
        resources={"metadata": {"path": str(unit_dir)}},
    ).execute()


def _stdout_outputs(cell, scope: str) -> tuple[list[dict], str | None]:
    for output in cell.outputs:
        kind = output.get("output_type", "unknown")
        if kind != "stream" or output.get("name") != "stdout":
            if kind == "stream":
                kind = output.get("name", "unknown")
            return [], _fail(scope, f"lesson code cell {cell.id} produced non-stdout output ({kind})")
    text = "".join(output.text for output in cell.outputs)
    return ([{"name": "stdout", "output_type": "stream", "text": text.splitlines(keepends=True)}]
            if text else []), None


def _lesson_output_run(root: Path, book: str, unit: str | None, *, write: bool) -> list[str]:
    units, findings = unit_dirs(root, book, unit)
    if findings:
        return findings
    if not write and not book_flag(root, book, "publication") and all(
        (path / "lesson.ipynb").is_file() and
        not any(cell.outputs for cell in code_cells(read_nb(path / "lesson.ipynb")))
        for path in units
    ):
        return ["SKIP (plan 086)"]
    for unit_dir in units:
        path = unit_dir / "lesson.ipynb"
        if not path.is_file():
            findings.append(_fail(unit_dir.name, "lesson.ipynb does not exist"))
            continue
        original = read_nb(path)
        from tools.tryits import starter_ids

        starters = starter_ids(original)  # never run, so never given outputs (plan tryit-001)
        if not write:
            for cell in code_cells(original):
                if "no-exec" in tags(cell) and cell.outputs:
                    findings.append(_fail(unit_dir.name,
                                          f"lesson code cell {cell.id} no-exec cell has stored output"))
        try:
            executed = _executed_lesson(original, unit_dir)
        except Exception as error:  # noqa: BLE001 - kernel errors have varying classes
            summary = str(error).splitlines()[-1] if str(error) else type(error).__name__
            findings.append(_fail(unit_dir.name, f"lesson.ipynb execution failed: {summary}"))
            continue
        expected = {}
        unit_findings = []
        for cell in code_cells(executed):
            outputs, error = _stdout_outputs(cell, unit_dir.name)
            if error:
                unit_findings.append(error)
            else:
                expected[cell.id] = outputs
        findings.extend(unit_findings)
        if unit_findings:
            continue
        if write:
            raw = json.loads(path.read_text(encoding="utf-8"))
            changed = False
            for cell in raw["cells"]:
                if cell["cell_type"] != "code":
                    continue
                outputs = ([] if "no-exec" in cell.get("metadata", {}).get("tags", [])
                           or cell.get("id") in starters else expected[cell["id"]])
                if cell.get("outputs") != outputs or cell.get("execution_count") is not None:
                    cell["outputs"] = outputs
                    cell["execution_count"] = None
                    changed = True
            if changed:
                path.write_text(json.dumps(raw, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        else:
            for cell in code_cells(original):
                if "no-exec" in tags(cell) or cell.id in starters:
                    continue
                actual = [{"name": output.get("name"), "output_type": output.get("output_type"),
                           "text": str(output.get("text", "")).splitlines(keepends=True)}
                          for output in cell.outputs]
                if actual != expected[cell.id]:
                    findings.append(_fail(unit_dir.name, f"lesson code cell {cell.id} output is stale"))
    return findings


def fill_outputs_findings(root: Path, book: str, unit: str | None = None) -> list[str]:
    return _lesson_output_run(root, book, unit, write=True)


def lesson_outputs_findings(root: Path, book: str, unit: str | None = None) -> list[str]:
    return _lesson_output_run(root, book, unit, write=False)


def _ruff_command() -> list[str]:
    return ["uv", "run", "ruff", "check", "--no-cache", "--select", "E9,F63,F7,F82"]


def cell_lint_findings(root: Path, book: str, unit: str | None = None) -> list[str]:
    contents, findings = content_dirs(root, book, unit)
    if findings:
        return findings
    for content_dir, kind in contents:
        for path in sorted(content_dir.glob("*.ipynb")):
            notebook = read_nb(path)
            lines: list[str] = []
            line_cells: dict[int, int] = {}
            syntax_error_cells: set[int] = set()
            for cell_index, cell in enumerate(notebook.cells):
                if cell.cell_type != "code":
                    continue
                if kind == "unit" and "no-exec" in tags(cell):
                    continue
                source_lines = _sanitized_code_source(cell.source).splitlines()
                try:
                    compile("\n".join(source_lines), f"{path.name}:cell-{cell_index}", "exec")
                except SyntaxError as error:
                    syntax_error_cells.add(cell_index)
                    findings.append(
                        _fail(
                            content_dir.name,
                            f"{path.name} cell {cell_index}: syntax error: {error.msg}",
                        )
                    )
                for line in source_lines or [""]:
                    line_cells[len(lines) + 1] = cell_index
                    lines.append(line)
                lines.append("")
            if not lines:
                continue
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".py", encoding="utf-8", delete=False
            ) as temporary:
                temporary.write("\n".join(lines))
                temporary_path = Path(temporary.name)
            try:
                result = subprocess.run(
                    _ruff_command() + [str(temporary_path)],
                    text=True,
                    capture_output=True,
                    env={**os.environ, "UV_NO_SYNC": "1"},
                    check=False,
                    cwd=Path(__file__).resolve().parents[1],
                )
            finally:
                temporary_path.unlink(missing_ok=True)
            parsed = 0
            pending = None
            for line in result.stdout.splitlines():
                if re.match(r"^[A-Z]\d{3}\s+", line):
                    pending = line
                    continue
                pretty = re.search(r"-->\s+.*:(\d+):(\d+)$", line.strip())
                concise = re.search(r":(\d+):(\d+):\s+([A-Z]\d{3}.*)$", line)
                if pretty and pending:
                    source_line = int(pretty.group(1))
                    detail = pending
                elif concise:
                    source_line = int(concise.group(1))
                    detail = concise.group(3)
                else:
                    continue
                cell_index = line_cells.get(source_line, -1)
                parsed += 1
                if cell_index not in syntax_error_cells:
                    findings.append(
                        _fail(content_dir.name, f"{path.name} cell {cell_index}: {detail}")
                    )
                pending = None
            if result.returncode != 0 and parsed == 0:
                detail = result.stderr.strip() or result.stdout.strip()
                findings.append(
                    _fail(content_dir.name, f"ruff failed for {path.name}: {detail}")
                )
    return findings
