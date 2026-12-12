"""The test-case module shared by the exporter and the browser runner (design 015 D2-D3;
plan cases-001 Phase A).

Standard library only: it runs under CPython (the exporter loads it with ``importlib`` under a
unique module name, so it can never shadow ``tools/cases.py``) and inside Pyodide (the worker
writes it beside ``harness.py`` and ``fake_turtle.py``). One module, two runtimes, so the export
and the browser can never disagree on how a case is built or observed.

It provides:

- **givens** (D2): ``split_given`` splits a starter into its locked Given block and the editor
  body, line by line, so a debug starter that does not parse still splits; ``replace_given``
  puts a case's values in place of a solution's leading given assignments;
- **source transformations** (D3): ``strip_top_level_asserts`` and ``definitions_only``. Both
  keep every line number: removed statements become blank lines (or ``pass`` when they share a
  line with a kept statement), so tracebacks and coverage map onto the original source;
- **values** (D3): ``canonical``, the canonical text of an observed value;
- **the case namespace**: ``input_override``, ``turtle_binding``, ``case_seed`` and
  ``CASE_PRELUDE``;
- **stdin** (plan acsl-cases-001): ``stdin_text`` and ``stdin_lines`` (a case's lines to the
  stream text and back, losslessly), ``canonical_stdin_problem`` (fixture rule 8) and
  ``stdin_binding`` (``input`` and ``open(0)`` reading the one ``sys.stdin`` stream);
- **the ``lines`` normal form** (plan acsl-cases-001): ``output_lines`` and ``lines_text``, a
  verbatim copy of the contest judge's ``_output_lines`` (``tools/judge.py``);
- **analysis**: ``redefines`` (the redefinition detector) and ``globals_read``;
- **the observation encoding**: ``frame_observation``, the length-framed text that
  ``case_hash`` (``tools/export/normalise.py``, ``site/src/lib/normalise.ts``) hashes.
"""

from __future__ import annotations

import ast
import builtins
import math
import re
from collections.abc import Callable, Iterable, Mapping

__all__ = [
    "CASE_PRELUDE",
    "CaseError",
    "canonical",
    "canonical_stdin_problem",
    "case_prelude",
    "case_seed",
    "definitions_only",
    "frame_observation",
    "given_values",
    "globals_bound",
    "globals_read",
    "input_override",
    "lines_text",
    "output_lines",
    "redefines",
    "replace_given",
    "split_given",
    "stdin_binding",
    "stdin_lines",
    "stdin_stream",
    "stdin_text",
    "strip_top_level_asserts",
    "turtle_binding",
]

FLOAT_DIGITS = 9
FRAME_VERSION = "o1"


class CaseError(ValueError):
    """A case cannot be built or observed (bad givens, a non-literal value, a default repr)."""


# --- givens (D2) -------------------------------------------------------------------------------


def _literal(node: ast.expr, name: str) -> object:
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError) as error:
        raise CaseError(f"the given {name!r} is not a Python literal") from error


def _given_lines(source: str, names: list[str]) -> tuple[int, dict[str, object]]:
    """(the number of lines the Given block spans, the given values) of a starter.

    Line based, so the rest of the starter never has to parse: each declared name, in order, is
    a column-0 ``name = <literal>`` statement (a literal may span lines, and a trailing comment
    is allowed). Blank and comment lines may sit before and between the givens.
    """
    lines = source.split("\n")
    values: dict[str, object] = {}
    i = 0
    for name in names:
        while i < len(lines) and (not lines[i].strip() or lines[i].lstrip().startswith("#")):
            i += 1
        if i >= len(lines) or not re.match(rf"{re.escape(name)}\s*=(?!=)", lines[i]):
            raise CaseError(f"the given {name!r} is not the next leading assignment")
        for j in range(i + 1, len(lines) + 1):
            try:
                tree = ast.parse("\n".join(lines[i:j]))
            except SyntaxError:
                continue
            stmt = tree.body[0] if len(tree.body) == 1 else None
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == name):
                raise CaseError(f"the given {name!r} is not a single `{name} = value` line")
            values[name] = _literal(stmt.value, name)
            i = j
            break
        else:
            raise CaseError(f"the given {name!r} does not parse")
    return i, values


def split_given(source: str, names: list[str]) -> tuple[str, str]:
    """``(block, body)`` of a starter: the declared givens' lines, and the code below them.

    ``block`` ends with a newline (empty when ``names`` is empty); ``body`` is everything after
    the block, without its leading blank lines. Raises ``CaseError`` when a declared name is not
    the next leading assignment or its value is not a literal.
    """
    if not names:
        return "", source
    end, _values = _given_lines(source, list(names))
    lines = source.split("\n")
    block = "\n".join(lines[:end]) + "\n"
    rest = lines[end:]
    while rest and not rest[0].strip():
        rest.pop(0)
    return block, "\n".join(rest)


def given_values(source: str, names: list[str]) -> dict[str, object]:
    """The literal values of a starter's declared givens (its worked sample, case 1)."""
    return _given_lines(source, list(names))[1] if names else {}


def _literal_repr(name: str, value: object) -> str:
    text = repr(value)
    try:
        back = ast.literal_eval(text)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError) as error:
        raise CaseError(f"the value of {name!r} has no literal form: {text}") from error
    if canonical(back) != canonical(value):
        raise CaseError(f"the value of {name!r} does not round-trip: {text}")
    return text


def _parse(source: str, what: str) -> ast.Module:
    try:
        return ast.parse(source)
    except SyntaxError as error:
        raise CaseError(f"the {what} does not parse: {error.msg} (line {error.lineno})") from error


def replace_given(source: str, names: list[str], values: Mapping[str, object]) -> str:
    """A solution with its leading given assignments set to a case's values.

    The declared names must be the solution's first top-level statements, in the starter's
    order, each a single ``name = <literal>`` on lines of its own. Statements after them
    (accumulators such as ``total = 0``) stay. Every line number is kept: a given that spanned
    several lines becomes one line followed by blank ones.
    """
    names = list(names)
    if set(values) != set(names):
        raise CaseError(f"the case gives {sorted(values)}, the entry declares {sorted(names)}")
    tree = _parse(source, "solution")
    body = tree.body
    if len(body) < len(names):
        raise CaseError("the solution has fewer statements than declared givens")
    lines = source.split("\n")
    for k, name in enumerate(names):
        stmt = body[k]
        if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name) and stmt.targets[0].id == name):
            raise CaseError(f"the solution's statement {k + 1} is not the given `{name} = ...`")
        _literal(stmt.value, name)
        start, end = stmt.lineno, stmt.end_lineno or stmt.lineno
        if _shares_lines(stmt, body):
            raise CaseError(f"the given {name!r} shares a line with another statement")
        replacement = f"{name} = {_literal_repr(name, values[name])}"
        lines[start - 1:end] = [replacement] + [""] * (end - start)
    return "\n".join(lines)


# --- source transformations (D3) ---------------------------------------------------------------


def _span(stmt: ast.stmt) -> tuple[int, int]:
    first = min([stmt.lineno] + [d.lineno for d in getattr(stmt, "decorator_list", [])])
    return first, stmt.end_lineno or stmt.lineno


def _shares_lines(stmt: ast.stmt, body: list[ast.stmt]) -> bool:
    start, end = _span(stmt)
    for other in body:
        if other is stmt:
            continue
        o_start, o_end = _span(other)
        if o_start <= end and start <= o_end:
            return True
    return False


def _remove_statements(source: str, tree: ast.Module, drop: list[ast.stmt]) -> str:
    """``source`` without the top-level statements ``drop``, keeping every line number.

    A statement on lines of its own becomes blank lines; one that shares a line with another
    statement (``x = 1; assert x``) has its exact span replaced by ``pass``.
    """
    lines = source.split("\n")
    shared = [s for s in drop if _shares_lines(s, tree.body)]
    for stmt in sorted(shared, key=lambda s: (s.lineno, s.col_offset), reverse=True):
        start, end = stmt.lineno, stmt.end_lineno or stmt.lineno
        first = lines[start - 1].encode("utf-8")
        last = lines[end - 1].encode("utf-8")
        head = first[: stmt.col_offset].decode("utf-8")
        tail = last[stmt.end_col_offset:].decode("utf-8")
        lines[start - 1:end] = [head + "pass" + tail] + [""] * (end - start)
    for stmt in drop:
        if stmt in shared:
            continue
        start, end = _span(stmt)
        lines[start - 1:end] = [""] * (end - start + 1)
    return "\n".join(lines)


def strip_top_level_asserts(source: str) -> str:
    """``source`` with every top-level ``assert`` removed (exact ``ast`` line spans)."""
    tree = _parse(source, "solution")
    return _remove_statements(source, tree, [s for s in tree.body if isinstance(s, ast.Assert)])


def _is_constant_assignment(stmt: ast.stmt) -> bool:
    def names_only(target: ast.expr) -> bool:
        if isinstance(target, ast.Name):
            return True
        return isinstance(target, (ast.Tuple, ast.List)) and all(map(names_only, target.elts))

    if isinstance(stmt, ast.Assign):
        targets, value = stmt.targets, stmt.value
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        targets, value = [stmt.target], stmt.value
    else:
        return False
    if not all(names_only(t) for t in targets):
        return False
    try:
        ast.literal_eval(value)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False
    return True


DEFINITIONS = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def definitions_only(source: str) -> str:
    """The expression form's prefix: only the top-level imports, ``def``s, ``class``es and
    constant (literal) assignments of ``source``; every other statement (sample calls, prints,
    asserts) is removed, keeping every line number."""
    tree = _parse(source, "solution")
    drop = [s for s in tree.body
            if not (isinstance(s, DEFINITIONS) or _is_constant_assignment(s))]
    return _remove_statements(source, tree, drop)


# --- values (D3) -------------------------------------------------------------------------------

_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+>")


def _float(value: float) -> str:
    if not math.isfinite(value):
        return repr(value)
    return repr(float(f"{value:.{FLOAT_DIGITS}g}"))


def canonical(value: object) -> str:
    """The canonical text of an observed value (D3).

    ``repr``, except that floats are rounded to 9 significant digits (inside containers too),
    and dict and set entries are sorted by the canonical text of their keys (so mixed-type keys
    never raise). An object without a value-based ``repr`` (the default ``<X object at 0x...>``,
    or any repr carrying a memory address) raises ``CaseError``: observe it through a predicate
    or an attribute instead.
    """
    return _canonical(value, set())


def _canonical(value: object, active: set[int]) -> str:
    kind = type(value)
    if value is None or kind in (bool, int, str, bytes):
        return repr(value)
    if kind is float:
        return _float(value)  # type: ignore[arg-type]
    if kind is complex:
        return repr(complex(float(_float(value.real)), float(_float(value.imag))))  # type: ignore[union-attr]
    if kind in (list, tuple, dict, set, frozenset):
        if id(value) in active:
            return "[...]" if kind is list else "{...}"
        active.add(id(value))
        try:
            return _container(value, active)
        finally:
            active.discard(id(value))
    if kind.__repr__ is object.__repr__:
        raise CaseError(f"a {kind.__name__} object has no value-based repr; observe an attribute")
    text = repr(value)
    if _ADDRESS.search(text):
        raise CaseError(f"the repr of a {kind.__name__} carries a memory address: {text}")
    return text


def _container(value: object, active: set[int]) -> str:
    if isinstance(value, list):
        return "[" + ", ".join(_canonical(v, active) for v in value) + "]"
    if isinstance(value, tuple):
        parts = [_canonical(v, active) for v in value]
        return "(" + parts[0] + ",)" if len(parts) == 1 else "(" + ", ".join(parts) + ")"
    if isinstance(value, dict):
        items = sorted((_canonical(k, active), _canonical(v, active)) for k, v in value.items())
        return "{" + ", ".join(f"{k}: {v}" for k, v in items) + "}"
    parts = sorted(_canonical(v, active) for v in value)  # type: ignore[union-attr]
    if isinstance(value, frozenset):
        return "frozenset({" + ", ".join(parts) + "})" if parts else "frozenset()"
    return "{" + ", ".join(parts) + "}" if parts else "set()"


# --- the case namespace ------------------------------------------------------------------------


def input_override(lines: Iterable[str]) -> Callable[..., str]:
    """An ``input`` that returns the case's lines in order and writes no prompt (D3).

    Past the last line it raises ``EOFError`` as CPython does at end of input. Bind it as
    ``input`` in the case namespace.
    """
    queue = list(lines)
    for line in queue:
        if not isinstance(line, str) or "\n" in line or "\r" in line:
            raise CaseError(f"a stdin line must be one line of text: {line!r}")

    def input(prompt: object = "") -> str:  # replaces the builtin on purpose
        del prompt  # the prompt is not part of the observed output
        if not queue:
            raise EOFError("EOF when reading a line")
        return queue.pop(0)

    return input


# --- stdin (plan acsl-cases-001) -----------------------------------------------------------------


def _check_lines(lines: Iterable[str]) -> list[str]:
    queue = list(lines)
    for line in queue:
        if not isinstance(line, str) or "\n" in line or "\r" in line:
            raise CaseError(f"a stdin line must be one line of text: {line!r}")
    return queue


def stdin_text(lines: Iterable[str]) -> str:
    """The stdin stream of a case's input lines: ``"\n".join(lines) + "\n"`` when there is at
    least one line, else ``""`` (the program sees end of input at once). The inverse of
    ``stdin_lines`` on canonical text, byte for byte."""
    queue = _check_lines(lines)
    return "\n".join(queue) + "\n" if queue else ""


def stdin_lines(text: str) -> list[str]:
    """A canonical stdin text as its input lines: split on ``\n``, dropping the one final empty
    string the terminal newline gives. Inner blank lines and leading spaces are kept; ``""`` is
    ``[]`` and ``"\n"`` is ``[""]``. Raises ``CaseError`` on non-canonical text
    (``canonical_stdin_problem``)."""
    problem = canonical_stdin_problem(text)
    if problem is not None:
        raise CaseError(problem)
    return text.split("\n")[:-1] if text else []


def canonical_stdin_problem(text: str) -> str | None:
    """Why ``text`` is not canonical stdin text, or None: canonical text is empty or ends with
    ``\n``, and holds no ``\r`` (fixture rule 8; the caller reads the file as bytes, before any
    newline translation)."""
    if "\r" in text:
        return "holds a carriage return (\\r); save it with LF line endings"
    if text and not text.endswith("\n"):
        return "does not end with a newline (its last line is unterminated)"
    return None


class _SharedStdin:
    """``open(0)``: the case's ``sys.stdin`` stream, read in place, whose ``close`` (and a
    ``with`` block's exit) leaves that stream open for later ``input()`` calls."""

    def __init__(self, stream):
        self._stream = stream

    def __getattr__(self, name):
        return getattr(self._stream, name)

    def __iter__(self):
        return iter(self._stream)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None

    def close(self) -> None:
        return None


def stdin_binding(real_open=None) -> dict[str, Callable[..., object]]:
    """The case-namespace binding of a stdin case: ``input`` and ``open``, both reading the one
    ``sys.stdin`` stream (the runtime binds it to ``stdin_text`` of the case's lines).

    ``input`` reads one line from ``sys.stdin`` at call time, without its newline, writes no
    prompt (the prompt is not part of the observed output, D3) and raises ``EOFError`` at end of
    input as CPython does; mixed ``input()`` and ``sys.stdin.readline()`` calls share the stream.
    ``open(0)`` (file descriptor 0) returns that stream, and ``open(0, "rb")`` its binary
    ``buffer`` (``stdin_stream``); every other ``open`` is the builtin.
    """
    import builtins as _builtins
    import sys as _sys

    opener = real_open if real_open is not None else _builtins.open

    def input(prompt: object = "") -> str:  # replaces the builtin on purpose
        del prompt  # the prompt is not part of the observed output
        line = _sys.stdin.readline()
        if line == "":
            raise EOFError("EOF when reading a line")
        return line.removesuffix("\n")

    def open(file, *args, **kwargs):  # replaces the builtin on purpose
        if type(file) is int and file == 0:
            mode = args[0] if args else kwargs.get("mode", "r")
            if isinstance(mode, str) and "b" in mode:
                buffer = getattr(_sys.stdin, "buffer", None)
                if buffer is None:
                    raise OSError("stdin has no binary buffer")
                return _SharedStdin(buffer)
            return _SharedStdin(_sys.stdin)
        return opener(file, *args, **kwargs)

    return {"input": input, "open": open}


def stdin_stream(text: str):
    """The ``sys.stdin`` of a run: ``text`` as CPython's own stdin holds a piped file, a UTF-8
    ``io.TextIOWrapper`` (universal newlines, as a ``subprocess`` child's stdin, so the judge's
    view) over an ``io.BytesIO``, so ``sys.stdin.buffer`` reads the same bytes in binary
    (``sys.stdin.buffer.read()``, ``readline()``). Text and binary reads share the input as they
    do in CPython: the text layer reads ahead in chunks."""
    import io as _io

    return _io.TextIOWrapper(_io.BytesIO(text.encode("utf-8")), encoding="utf-8")


# --- the ``lines`` normal form (plan acsl-cases-001) ----------------------------------------------
# ``output_lines`` is ``tools/judge.py``'s ``_output_lines``, copied verbatim (a parity test
# compares the source): Python's ``str.splitlines`` and ``str.rstrip``, trailing empty lines
# dropped. ``lines_text`` joins it with ``\n``: the ``lines`` whitespace mode.


def output_lines(text: str) -> list[str]:
    lines = [line.rstrip() for line in text.splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    return lines


def lines_text(text: str) -> str:
    """The ``lines`` normal form: ``output_lines(text)`` joined with ``\n``. Two outputs match
    under the judge's ``outputs_match(line_exact=True)`` exactly when their normal forms are
    equal."""
    return "\n".join(output_lines(text))


def _sibling_fake_turtle():
    import fake_turtle  # runner/py: beside this module, in Pyodide and on the runner's path

    return fake_turtle


def turtle_binding(module=None) -> dict[str, Callable[[], list]]:
    """The case-namespace binding ``turtle_segments`` -> ``fake_turtle.segments()``.

    ``module`` is the recording turtle in use (the export host passes its own); by default the
    ``fake_turtle`` beside this module. The recorder is module-level, so callers run
    ``fake_turtle.reset()`` before every case.
    """
    recorder = module if module is not None else _sibling_fake_turtle()

    def turtle_segments() -> list:
        return recorder.segments()

    return {"turtle_segments": turtle_segments}


def case_seed(n: int) -> int:
    """The fixed ``random`` seed of case ``n`` (1-based), the same in the export and the browser."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise CaseError(f"a case number is a positive integer, not {n!r}")
    return n


# One line, so it shifts nothing when prepended, and it binds no name in the case namespace.
CASE_PRELUDE = '__import__("random").seed({seed})\n'


def case_prelude(n: int) -> str:
    """``CASE_PRELUDE`` for case ``n``."""
    return CASE_PRELUDE.format(seed=case_seed(n))


# --- analysis ----------------------------------------------------------------------------------


class _FirstUse(ast.NodeVisitor):
    """The first event (``"read"`` or ``"write"``) of each watched name at module level, in
    evaluation order. Function and class bodies do not run at definition time, so only their
    decorators, defaults and bases are visited (and the definition writes its name)."""

    def __init__(self, names: set[str]):
        self.names = names
        self.first: dict[str, str] = {}
        self.scopes: list[set[str]] = []

    def _event(self, name: str, kind: str) -> None:
        if name in self.names and name not in self.first and not any(name in s for s in self.scopes):
            self.first[name] = kind

    def visit_Name(self, node: ast.Name) -> None:
        self._event(node.id, "write" if isinstance(node.ctx, (ast.Store, ast.Del)) else "read")

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for target in node.targets:
            self.visit(target)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Name):
            self._event(node.target.id, "read")
        else:
            self.visit(node.target)
        self.visit(node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(node.value)
            self.visit(node.target)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        self.visit(node.target)

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        self.visit(node.iter)
        self.visit(node.target)
        for stmt in node.body + node.orelse:
            self.visit(stmt)

    visit_AsyncFor = visit_For

    def _definition(self, node, name: str) -> None:
        for decorator in getattr(node, "decorator_list", []):
            self.visit(decorator)
        if isinstance(node, ast.ClassDef):
            for base in node.bases + [k.value for k in node.keywords]:
                self.visit(base)
        else:
            for default in node.args.defaults + [d for d in node.args.kw_defaults if d]:
                self.visit(default)
        self._event(name, "write")

    def visit_FunctionDef(self, node) -> None:
        self._definition(node, node.name)

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults + [d for d in node.args.kw_defaults if d]:
            self.visit(default)

    def visit_Import(self, node: ast.Import | ast.ImportFrom) -> None:
        for alias in node.names:
            self._event((alias.asname or alias.name).split(".")[0], "write")

    visit_ImportFrom = visit_Import

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is not None:
            self.visit(node.type)
        if node.name:
            self._event(node.name, "write")
        for stmt in node.body:
            self.visit(stmt)

    def _comprehension(self, node, elements: list[ast.expr]) -> None:
        generators = node.generators
        self.visit(generators[0].iter)  # evaluated in the enclosing scope
        bound: set[str] = set()
        for gen in generators:
            bound |= {n.id for n in ast.walk(gen.target) if isinstance(n, ast.Name)}
        self.scopes.append(bound)
        for k, gen in enumerate(generators):
            if k:
                self.visit(gen.iter)
            for cond in gen.ifs:
                self.visit(cond)
        for element in elements:
            self.visit(element)
        self.scopes.pop()

    def visit_ListComp(self, node) -> None:
        self._comprehension(node, [node.elt])

    visit_SetComp = visit_ListComp
    visit_GeneratorExp = visit_ListComp

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._comprehension(node, [node.key, node.value])


def redefines(student_source: str, names: list[str]) -> list[str]:
    """The declared givens the student's code assigns before reading (D2), in declared order.

    Evaluation order counts: the right side of an assignment runs first, so ``n = n // 10`` and
    ``n += 1`` are reads. A source that does not parse redefines nothing (it fails when run).
    """
    try:
        tree = ast.parse(student_source)
    except SyntaxError:
        return []
    visitor = _FirstUse(set(names))
    for stmt in tree.body:
        visitor.visit(stmt)
    return [name for name in names if visitor.first.get(name) == "write"]


class _Free(ast.NodeVisitor):
    """Names an expression loads from the enclosing (module) scope."""

    def __init__(self):
        self.free: set[str] = set()
        self.scopes: list[set[str]] = []

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and not any(node.id in s for s in self.scopes):
            self.free.add(node.id)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        for default in node.args.defaults + [d for d in node.args.kw_defaults if d]:
            self.visit(default)
        args = node.args
        params = args.posonlyargs + args.args + args.kwonlyargs
        params += [a for a in (args.vararg, args.kwarg) if a]
        self.scopes.append({a.arg for a in params})
        self.visit(node.body)
        self.scopes.pop()

    def _comprehension(self, node, elements: list[ast.expr]) -> None:
        self.visit(node.generators[0].iter)
        bound: set[str] = set()
        for gen in node.generators:
            bound |= {n.id for n in ast.walk(gen.target) if isinstance(n, ast.Name)}
        self.scopes.append(bound)
        for k, gen in enumerate(node.generators):
            if k:
                self.visit(gen.iter)
            for cond in gen.ifs:
                self.visit(cond)
        for element in elements:
            self.visit(element)
        self.scopes.pop()

    def visit_ListComp(self, node) -> None:
        self._comprehension(node, [node.elt])

    visit_SetComp = visit_ListComp
    visit_GeneratorExp = visit_ListComp

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._comprehension(node, [node.key, node.value])


_BUILTINS = frozenset(dir(builtins))


def globals_read(expr: str) -> list[str]:
    """The global names an ``expr`` reads (sorted), builtins excluded.

    Names bound inside the expression itself (lambda parameters, comprehension targets) are not
    globals. Phase B's rule 8 checks that an expression entry's ``setup`` rebinds the ones that
    are not the solution's own definitions.
    """
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as error:
        raise CaseError(f"the expression does not parse: {error.msg}") from error
    visitor = _Free()
    visitor.visit(tree)
    return sorted(visitor.free - _BUILTINS)


def globals_bound(source: str) -> list[str]:
    """The module-level names a ``setup`` (or any source) binds, sorted."""
    tree = _parse(source, "setup")
    bound: set[str] = set()
    for stmt in tree.body:
        targets: list[ast.AST] = []
        if isinstance(stmt, ast.Assign):
            targets = list(stmt.targets)
        elif isinstance(stmt, (ast.AugAssign, ast.AnnAssign, ast.For, ast.AsyncFor)):
            targets = [stmt.target]
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(stmt.name)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            bound |= {(a.asname or a.name).split(".")[0] for a in stmt.names}
        for target in targets:
            bound |= {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
        for node in ast.walk(stmt):
            if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
                bound.add(node.target.id)
    return sorted(bound)


# --- the observation encoding ------------------------------------------------------------------


def frame_observation(stdout_normalised: str, observed: bool, canonical: str | None) -> str:
    """The length-framed observation that ``case_hash`` hashes (plan cases-001).

    ``"o1\\n" + len(stdout) + "\\n" + stdout + "\\n" + ("1\\n" + canonical if observed else "0")``,
    where ``stdout`` is already normalised with the item's ``answer_format`` and ``len`` counts
    code points (``[...s].length`` in TypeScript, never UTF-16 units). The length frame makes
    the text unambiguous whatever stdout holds, and an observed ``None`` (``"1\\nNone"``)
    differs from no observation (``"0"``).
    """
    if observed and canonical is None:
        raise CaseError("an observed case needs its canonical value")
    if not observed and canonical is not None:
        raise CaseError("an unobserved case has no canonical value")
    head = f"{FRAME_VERSION}\n{len(stdout_normalised)}\n{stdout_normalised}\n"
    return head + ("1\n" + canonical if observed else "0")  # type: ignore[operator]
