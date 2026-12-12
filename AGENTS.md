# Project Instructions

py4kids. A multi-year, project-first Python course for middle school students,
taught by the author to a small class.
Content-as-code: notebooks are the source of truth, PDFs are built artifacts,
and correctness is enforced by executable verification.
Full design: `docs/designs/000-project-design.md`.

It adopts the usaaio development workflow (plan-driven lifecycle, multi-model review
gates, autopilot through merge) tailored for course-content development.

## CRITICAL RULES (never skip)

- **Autopilot is the DEFAULT operating mode.** For design, plans, and fixes, run the full
  lifecycle autonomously through merge — design → 2-way plan-review gate → phase-by-phase
  implementation → verification (`scripts/ci-local.sh`) → 2-way content-review gate →
  post-execution report → PR → `scripts/pre-merge-guard.sh --pr` → squash-merge — without
  per-step approval. **Pause only for:**
  - **Genuine judgment forks** (scope / curriculum-direction / trust decisions) via `AskUserQuestion`.
  - **Hard safeguards** (always stop): committing secrets (`.gh-token`, `.env*`, `*token*`,
    `*secret*`, `*credential*`); committing student data — names, rosters, grades, work
    (**the repo is PUBLIC**); committing raw past-test papers, verbatim past-problem text,
    or a hidden test set (design 014); `git push --force`/`reset --hard` on shared history;
    a direct commit to `main`; edits to this file / `docs/development-workflow.md` /
    `docs/content-review-gate.md` / `docs/architecture/decisions.md` (governance —
    human-reviewed, except when the user explicitly asks); plan-scope expansion beyond the
    plan file's phases; unresolved `[OPEN]` blockers at the gate round-cap; a failing
    `pre-merge-guard --pr` / `ci-local.sh`.
  - The user can redirect at any time. Gates are conducted by autopilot, never skipped by it.
- **Branch BEFORE drafting a plan.** `git checkout -b feature/plan-NNN-description` first;
  the plan file and all review verdicts live on that branch. Never commit directly to `main`.
- **Run the 2-way plan-review gate before any implementation** (see `## Plan-review gate`).
- **Run the 2-way content-review gate before opening a PR** (see `docs/content-review-gate.md`).
- **Self-containedness is law.** The **default** student baseline is ZERO programming experience plus
  typical middle-school math. **A book MAY declare its own baseline in its design doc** — its audience,
  its assumed mathematics, and permission to use named external libraries (e.g. design 011 for `recsys`);
  a declared baseline overrides ONLY those three things. **Every other law is retained for every book,
  whatever its baseline:** prereq closure, practice coverage, taught-before-assessed, project-first
  delivery, student-notebook hygiene, a stretch exercise per unit, teacher-notes, and checkpoints.
  An assumed-baseline concept is declared (earning no teaching or practice credit) and is legal to use;
  a library API a student must write is taught-before-assessed like any concept.
  Nothing may be used before it is taught (prereq closure), nothing taught without practice
  (coverage), nothing **assessed** that was not taught.
  **Narrow exception (design 004):** a future concept may appear as a marked, *given*
  **"borrowed tool"** — code the student reads or calls but never writes or is assessed on —
  earning no teaching credit and never advancing teach order; **checkpoints and projects stay
  strict** (no borrowed tools). **Taught-before-assessed is never relaxed.**
  These are CI checks; reviewers enforce the judgment calls (which tool is safe as a black box).
- **Project-first is law.** Every unit opens with its project/problem hook;
  a unit that opens with concept drill is a gate-blocking finding.
- **Content models (design 014, D-006).** A book registered `content_model: aio` (the AI Olympiad
  books `aio-ml`/`aio-dl`) is bound **instead** by the aio laws of design 014 §2 D5:
  a Calculus AB + basic Python baseline, units of lessons + A/B/C practice sets, and mock tests.
  The project-first, stretch, teacher-notes, checkpoint and 60–90 min laws above do not apply to it.
  **Every gate, the problem-notebook hygiene law, prereq closure, coverage and taught-before-assessed
  still apply to it**, enforced by its own checks in `tools/aio/`.
- **Always run `scripts/ci-local.sh` before merge — local is the gate.**
- **Always write a post-execution report** in the plan file before shipping.

## Project Structure

See `docs/designs/000-project-design.md §1` for the full tree. Top level:
`books.yaml` registers each book by id (= its folder) with a title, subtitle and feature flags
(design 008): `python-projects/` (*Python by Projects*), `python-concepts/`
(*Python, Concept by Concept*, a variant of it) and `usaco-bronze/` (*Contest Python: USACO Bronze*;
design 008 plans its split into `usaco-bronze/` and `acsl/`, *Contest Python: ACSL*).
`aio-ml/` and `aio-dl/` (*Machine Learning* / *Deep Learning for the AI Olympiad*, design 014)
use the `aio` content model: units hold `lessons/`, `practice/` and `review.ipynb`, and each book has `mocktests/`.
Each book owns its `syllabus.md`, `curriculum/`, `units/`, `projects/`, `checkpoints/`,
`reference/`, and learner-facing `docs/`;
a contest book imports Python-book prerequisites only through qualified registry contracts.
`tools/` (Python verification package), `scripts/` (ci-local, pre-merge-guard),
and top-level `docs/` (shared lifecycle, design, plan, and review records).

## Content Conventions

- Student-facing notebooks (exercises, checkpoints) contain NO solutions and no executed
  outputs; solutions live in separate notebooks that run top-to-bottom clean with fixed seeds.
- Every unit, project, and checkpoint carries a `manifest.yaml`
  (concept tags `introduces:`/`requires:`/`practices:`, prerequisites, provenance,
  blueprint version).
- Every unit's `exercises.ipynb` has at least one exercise cell-tagged `stretch`
  (rendered heading "Challenge"); core content never depends on stretch content.
- Every unit ships `teacher-notes.md`: learning goals, 60–90 min pacing plan, project hook,
  common mistakes, discussion prompts, differentiation guidance.
- Datasets come from seeded generation scripts, never opaque blobs.
- Provenance: original content by default; adaptations carry `adapted-from: <reference id>`.
- Docs use semantic line breaks (one sentence per line).

## Verification (the "test suite")

`scripts/ci-local.sh` is authoritative (design §4): registry + lint, unit tests,
notebook execution + hygiene, manifest/prereq/coverage/stretch checks, PDF build,
pre-merge guard.
Checks whose tools don't exist yet print `SKIP (plan NNN)` — a skip is only acceptable
while the named plan is unshipped.
One declared standing skip (design 014 D4): the aio past-paper overlap scan without a local corpus.
It is fail-closed (`overlap --require-corpus`) for `ci-local.sh --all-books` and for any plan
that changes aio content; a skip in such a plan is gate-blocking.

## Git

- Origin is `git@github-weiboz0:weiboz0/py4kids.git` (SSH alias `github-weiboz0` →
  `~/.ssh/id_ed25519_weiboz0`). Do NOT switch to HTTPS or plain `github.com` SSH —
  this machine's default credentials map to a different account.
- Every `gh` command needs `GH_TOKEN=$(cat .gh-token)` (file is gitignored).
- Git identity: Weibo Zhou <weibo.zhou6fe@gmail.com>.
- Never commit directly to `main`; feature branch + PR via `gh pr create`.
- Before any merge: `bash scripts/pre-merge-guard.sh --pr` — catches plan-number and
  unit/project/checkpoint-ID collisions from parallel sessions.
- Commit messages: what changed and why. Batch related small fixes into one logical commit.

## Plan-review gate (mandatory — 2-way)

| # | Reviewer | Dispatch | Model |
|---|----------|----------|-------|
| 1 | Codex | `codex exec -s read-only -m gpt-6.2-sol` (fresh, read-only; Node v20 on `PATH`, see below) | gpt-6.2-sol |
| 2 | Independent Opus | `Agent` general-purpose, fresh context, read-only, `model: opus` | Opus 5.5 |

Dispatch both in parallel (one message). Design reviews use the same gate.
Consensus is full blocking: both APPROVE / APPROVE WITH NITS, no open blockers.
Verdicts use tags `[codex]` / `[opus]`; each verdict line names the model it ran on.
The author still self-reviews before dispatch and folds what it finds, but that is not a gate verdict.

**GPT model is pinned per job** (user directive, 2026-12-06, adopting the oddslab roster):
`gpt-6.2-sol` for plan and design review, audits and errata diagnosis; `gpt-6.1-terra` for the
content-review gate (this repo's code-review equivalent). Always pass `-m` explicitly: an omitted
model silently runs on the default, which the verdict text does not reveal.
The Codex CLI on this machine runs under Node v20: `export PATH=$HOME/.nvm/versions/node/v20.20.1/bin:$PATH`
before `codex exec`. If the `codex:codex-rescue` subagent is used as the wrapper, its prompt must
give the same PATH and model.
(History: GLM removed 2026-10-05; on 2026-12-06 the user moved the gates from 3-way
[self]/[sol]/[fable] to this 2-way roster.)
Reviewers MUST REJECT a plan shipping units/projects/checkpoints without a named
verification phase (docs-only and tooling-only plans state the exemption in `## Out of scope`).

## Content-review gate (mandatory — 2-way, pre-PR)

Same roster and tags as the plan-review gate, with Codex on `gpt-6.1-terra`.
Duties and format: `docs/content-review-gate.md`.
Findings use `[OPEN]` / `[FIXED]` / `[WONTFIX]` in the plan file's `## Content Review`;
all `[OPEN]` resolve before merge.

## Agent dispatch

| Work | Dispatch |
|------|----------|
| Planning, review orchestration, curriculum architecture | Active session inline |
| Lesson content + exercise/checkpoint STATEMENTS | Opus subagent (`Agent`, `model: opus`) |
| SOLUTIONS to exercises + checkpoints | Opus subagent (`Agent`, `model: opus`) — SEPARATE fresh session, never reads statements' outlines; cross-model verification lives in the gates |
| Blind independent solving (content gate) | Gate roster (both reviewers solve blind) |
| Tooling code (`tools/`, `scripts/`) | Opus subagent (`Agent`, `model: opus`) |
| Teacher notes | Active session inline (pedagogy judgment) |
| Trivially-scoped edits | Inline |

## Errata

Post-merge content bugs (wrong answer, broken exercise): 2-way diagnosis
(Claude inline + Codex `codex exec -s read-only -m gpt-6.2-sol`) → fix plan → gates → merge, plus an
`ERRATA.md` entry in the affected unit/project/checkpoint directory. Typos skip diagnosis.

## Session Handoff

- Commit before ending a session (`WIP:` prefix fine); uncommitted work is invisible.
- Check `git status` at session start; ask before discarding leftovers.
- Verify prior work via plan files' post-execution reports + `git log`, not summaries.
