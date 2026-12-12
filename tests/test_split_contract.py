"""The one-book repository's contract with py4kids (design 016 D2, D3, D8).

The prerequisite baseline of `depends_on: [python-projects]` is a frozen copy of python-projects'
coverage map and concept catalog; python-projects itself is not registered here. The standing
D8 test keeps every local concept id out of that frozen catalog: a reused id would be seeded as
already known by prereq-check and could be required or practiced before it is taught.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tools.books import book_entries, dependency_baseline, introduced_concepts

REPO = Path(__file__).resolve().parents[1]
FROZEN = "python-projects"


def _registry() -> list[dict]:
    return yaml.safe_load((REPO / "books.yaml").read_text(encoding="utf-8"))["books"]


def _concept_ids(path: Path) -> set[str]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {concept["id"] for concept in data["concepts"]}


def test_registry_holds_only_this_repository_books_and_not_the_frozen_baseline():
    books = _registry()
    assert books, "books.yaml registers no book"
    assert FROZEN not in {book["id"] for book in books}
    for book in books:
        assert book["root"] == book["id"] and (REPO / book["root"]).is_dir()
        assert book.get("depends_on") == [FROZEN]
        assert isinstance(book.get("dependency_group"), str)


@pytest.mark.parametrize("book", [book["id"] for book in _registry()])
def test_book_concepts_are_disjoint_from_the_frozen_python_projects_concepts(book):
    frozen = _concept_ids(REPO / FROZEN / "curriculum" / "concepts.yaml")
    local = _concept_ids(REPO / book / "curriculum" / "concepts.yaml")
    assert frozen and local
    assert sorted(local & frozen) == []


@pytest.mark.parametrize("book", [book["id"] for book in _registry()])
def test_dependency_baseline_resolves_from_the_frozen_coverage_map(book):
    assert FROZEN not in book_entries(REPO)
    baseline = dependency_baseline(REPO, book)
    assert baseline and baseline == introduced_concepts(REPO, FROZEN)
    assert baseline <= _concept_ids(REPO / FROZEN / "curriculum" / "concepts.yaml")


def _step1_registry_script() -> str:
    text = (REPO / "scripts/ci-local.sh").read_text(encoding="utf-8")
    match = re.search(r'step "1/6 registry \+ lint".*?<<\'PY\'\n(.*?)\nPY\n', text, re.DOTALL)
    assert match, "ci-local step 1 registry script not found"
    return match.group(1)


def _run_step1(root: Path, books: list[dict]) -> subprocess.CompletedProcess:
    for book in books:
        book.setdefault("root", book["id"])
        (root / book["root"]).mkdir(parents=True, exist_ok=True)
    (root / "books.yaml").write_text(
        yaml.safe_dump({"books_version": 2, "books": books}), encoding="utf-8"
    )
    return subprocess.run([sys.executable, "-c", _step1_registry_script()], cwd=root,
                          capture_output=True, text=True, check=False)


def test_ci_local_step1_accepts_the_real_registry():
    result = subprocess.run([sys.executable, "-c", _step1_registry_script()], cwd=REPO,
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert [line.split()[0] for line in result.stdout.splitlines()] == [
        book["id"] for book in _registry()
    ]


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"content_model": "aio", "aio_round": 1}, "only content_model: py4kids books"),
        ({"aio_round": 1}, "only content_model: py4kids books"),
        ({"publication": True}, "flags this gate does not run: publication"),
        ({"judge": True}, "flags this gate does not run: judge"),
        ({"site": True}, "flags this gate does not run: site"),
        ({"test_cases": False}, "flags this gate does not run: test_cases"),
    ],
)
def test_ci_local_step1_rejects_what_the_reduced_gate_does_not_run(tmp_path, entry, message):
    result = _run_step1(tmp_path, [{"id": "ok"}, {"id": "bad", **entry}])
    assert result.returncode != 0
    assert "FAIL: book 'bad':" in result.stderr and message in result.stderr
