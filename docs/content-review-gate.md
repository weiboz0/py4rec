# Content-Review Gate

The pre-PR quality gate for course content
(the tailored equivalent of a code-review gate). 2-way, full-blocking consensus.

## Roster

| # | Reviewer | Dispatch | Model |
|---|----------|----------|-------|
| 1 | Codex | `codex exec -s read-only -m gpt-6.1-terra` (fresh, read-only; Node v20 on `PATH`, AGENTS.md) | gpt-6.1-terra |
| 2 | Independent Opus | `Agent` general-purpose, fresh context, read-only, `model: opus` | Opus 5.5 |

(GLM removed 2026-10-05; on 2026-12-06 the user moved this gate from 3-way [self]/[sol]/[fable]
to this 2-way roster, adopting the oddslab model pins. Always pass the model explicitly.)

Dispatch both in parallel. The author self-reviews before dispatch, but that is not a verdict.
Tooling code changes (`tools/`, `scripts/`) in the same plan get conventional code review
by the same roster in the same round.

## Reviewer duties (content)

1. **Solve blind first.** Attempt each exercise and checkpoint from the student-facing
   materials alone, BEFORE reading the solution. Report your answer, then compare.
2. **Correctness.** Verify solutions against your independent solve.
3. **Clarity.** Flag ambiguous wording, underspecified inputs, unstated assumptions.
4. **Engagement (project-first law).** The unit must open with its project/problem hook;
   opening with concept drill is a blocking finding.
   Judge whether the book's declared audience would care about the project.
5. **Audience-appropriateness.** Reading level, cultural references, and content suit
   the book's declared audience — design 000's middle-school default, or a book's own
   declared baseline per its design doc (e.g. design 011 for an advanced book).
6. **Difficulty + pacing.** Judge against the 60–90 min lesson budget and the declared
   position in the concept progression; stretch exercises stretch without gatekeeping core.
7. **Accessibility.** Read as the target student
   (ZERO programming experience + middle-school math + declared prerequisites only);
   flag any silently-assumed concept.
8. **Provenance.** `adapted-from` tags present where content resembles a known source;
   note any resemblance the tags miss.

### `content_model: aio` books (design 014, D-006)

Duties 1–3, 5 and 8 apply unchanged. The others read:

- **4 → Set-ladder integrity.** Sets A/B/C are honestly graded (fundamentals → exam register →
  integration and challenge); the unit overview motivates the unit. There is no project-first duty.
- **6 → Pacing** against the manifest's `estimated_minutes`; there is no stretch duty.
  Mock tests match their `mocktests/blueprint.yaml` (points, sections, difficulty).
- **7 → Accessibility** against the aio baseline: Calculus AB + basic Python + declared prerequisites.
- **9 (added) → No past papers.** The overlap scan ran with `--require-corpus` on the changed
  content, and nothing reproduces past-test text.

## Format

Findings append to the plan file's `## Content Review`, one review round per reviewer pass:

    ### Review N — <reviewer> (YYYY-MM-DD)
    - **Verdict**: APPROVE / APPROVE WITH NITS / REJECT
    1. `[OPEN]` Finding with file/section reference. Priority: Must Fix / Should Fix / Nice to Have.

Authors respond inline with `→ Response:` and retag `[FIXED]` / `[WONTFIX]` (with reason).
Source tags: `[codex]` / `[opus]`.

## Acceptance

Both reviewers APPROVE or APPROVE WITH NITS and every `[OPEN]` item is resolved.
One REJECT blocks. Iterate fix → re-review to consensus.
