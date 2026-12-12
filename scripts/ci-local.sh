#!/usr/bin/env bash
# Authoritative local gate for this repository (split from py4kids, design 016 D3).
# It is py4kids' ci-local reduced to the steps this book uses: the aio, site, runner and
# publication-edition steps, and the judge, patterns, acsl, teaching-marker and test-case checks,
# stay in py4kids. Step 1 rejects any registry flag this reduced gate does not run.
set -euo pipefail
script_repo_root=$(cd "$(dirname "$0")/.." && pwd)
export PY4KIDS_CI=1

# --all-books is accepted for parity with py4kids' gate; every step here already covers every book.
usage="usage: scripts/ci-local.sh [--all-books]"
while (($#)); do
  case "$1" in
    --all-books) ;;
    *) echo "$usage" >&2; exit 2 ;;
  esac
  shift
done

cd "$script_repo_root"

step() { echo; echo "=== $1 ==="; }

step "1/6 registry + lint"
# The book list and each book's feature flags come from books.yaml (design 008); nothing here pins
# a book id. One line per book: "<id> <flag> <flag> ...".
books="$(uv run python - <<'PY'
import sys
from pathlib import Path

import yaml

# The flags this gate runs; every other py4kids flag needs its steps restored from py4kids first.
SUPPORTED = ()
UNSUPPORTED = ("publication", "judge", "patterns", "acsl", "site", "labs", "teaching_markers",
               "test_cases", "try_its_complete")

catalog = yaml.safe_load(open("books.yaml", encoding="utf-8"))
if catalog.get("books_version") != 2:
    sys.exit("FAIL: books.yaml books_version must be 2")
for book in catalog["books"]:
    if book.get("root") != book["id"] or not Path(book["root"]).is_dir():
        sys.exit(f"FAIL: book {book['id']!r}: root must equal the id and exist")
    if book.get("content_model", "py4kids") != "py4kids" or "aio_round" in book:
        sys.exit(f"FAIL: book {book['id']!r}: only content_model: py4kids books are supported here")
    unsupported = [flag for flag in UNSUPPORTED if flag in book and flag not in SUPPORTED]
    if unsupported:
        sys.exit(f"FAIL: book {book['id']!r}: flags this gate does not run: {', '.join(unsupported)}")
    flags = [flag for flag in SUPPORTED if book.get(flag) is True]
    print(book["id"], *flags)
PY
)"
echo "registry: $(cut -d' ' -f1 <<< "$books" | paste -sd' ')"
uv run ruff check tools/ tests/ scripts/ recsys/projects/bookrec recsys/data

# Committed GloVe subset (design 011 §6): a REAL, executed integrity check (never a skip) --
# the tracked .npy must match its sidecar sha256 and stay under the 1 MB publish-safe cap.
# (tools.glove_integrity discovers the artifact itself; no book id is pinned here.)
uv run python -m tools.glove_integrity

# `dependency_group` is a routing VALUE (design 011 §7), read as a SEPARATE line from the boolean
# feature flags above: "<id> <group-or-empty>". A book with a group runs its heavy notebook/exec
# and test commands under `uv run --group <group>`; a group-free book runs plain `uv run`.
groups="$(uv run python - <<'PY'
import yaml

catalog = yaml.safe_load(open("books.yaml", encoding="utf-8"))
for book in catalog["books"]:
    print(book["id"], book.get("dependency_group") or "")
PY
)"
declare -A GROUP
while read -r gid ggrp; do GROUP["$gid"]="$ggrp"; done <<< "$groups"

# Run a py4kids-tools check for a book, routed through its dependency group when it declares one.
book_run() {
  local book="$1"; shift
  local grp="${GROUP[$book]:-}"
  if [[ -n "$grp" ]]; then
    uv run --group "$grp" py4kids-tools --book "$book" "$@"
  else
    uv run py4kids-tools --book "$book" "$@"
  fi
}

step "2/6 unit tests"
# The global suite stays GROUP-FREE: it must not require any book's dependency group (design 011
# §7). A routed book's own tests live OUTSIDE tests/ (under its <root>/**/tests/) precisely so this
# run does not import that book's heavy stack.
uv run pytest -q

# Routed per-book suites: a book with a dependency_group runs its own tests under that group. For a
# book that ships a data/ generator substrate (design 011 §6/§9), CI first REGENERATES the seeded
# catalog + interactions (nothing is committed — output is gitignored), then runs the invariant +
# package tests against fresh output, so the substrate is verified every run without tracked data.
# PYTHONHASHSEED pins hash-dependent iteration for the routed (heavy/ML) commands (design 011 §7
# determinism contract); the seeded generators already thread one numpy rng and normalise gzip mtime.
while read -r book grp <&3; do
  [[ -n "$grp" ]] || continue
  echo "routed suite: $book (uv run --group $grp)"
  if [[ -f "$book/data/gen_catalog.py" && -f "$book/data/gen_interactions.py" ]]; then
    PYTHONHASHSEED=0 uv run --group "$grp" python "$book/data/gen_catalog.py"
    PYTHONHASHSEED=0 uv run --group "$grp" python "$book/data/gen_interactions.py"
  fi
  # A book's seeded model cache (design 011 §9; the U14 plan): regenerated-only like the data and
  # rebuilt from that fresh data every run, BEFORE the suite whose required check validates it.
  for build_models in "$book"/projects/*/scripts/build_models.py; do
    if [[ -f "$build_models" ]]; then
      PYTHONHASHSEED=0 uv run --group "$grp" python "$build_models"
    fi
  done
  PYTHONHASHSEED=0 uv run --group "$grp" pytest -q "$book"
done 3<<< "$groups"

step "3/6 notebook structure + execution"
while read -r book flags <&3; do
  for check in hygiene-check structure-check noexec-check cell-lint milestone-check exec-solutions exec-lessons; do
    book_run "$book" "$check"
  done
done 3<<< "$books"

step "4/6 curriculum + assets"
# Per-entry checks iterate existing dirs, so they cover authored entries and are inert for
# unauthored ones. Fastforward relaxation keys on prereq_policy. The prerequisite baseline of
# `depends_on: [python-projects]` is the frozen contract in python-projects/curriculum/ (design 016 D8).
while read -r book flags <&3; do
  for check in manifest-check prereq-check coverage-check concept-scan stretch-check turtle-check turtle-real-check; do
    book_run "$book" "$check"
  done
done 3<<< "$books"

step "5/6 PDF build"
# Handouts and the syllabus for every book (design 010 D5); build-pdf.sh fails on a missing glyph.
while read -r book flags <&3; do
  bash scripts/build-pdf.sh --book "$book"
done 3<<< "$books"

step "6/6 pre-merge guard"
bash scripts/pre-merge-guard.sh

echo
echo "ci-local: ALL GREEN"
