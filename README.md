# WAO Checker Harness — Physical-Engineering's Last Exam

Evervolve AI entry scaffold for Google's Kaggle competition
`physical-engineerings-last-exam`. Built on the PLE kit's `plan-verify`
sample (Apache-2.0, Google LLC) with the WAO checker discipline layered in.

## Idea
Engineering agents fail quietly: a misread callout, a wrong code clause, a
unit slip, an unsupported number that looks finished. WAO (Wise Autonomous
Organization) treats that as an organization problem, not just a model
problem: the contributor who does the work is never the reviewer who passes
it, a separate checker starts fresh, unsupported claims are flagged instead
of passed, and every task leaves a hashed receipt.

## Roles (separate conversations, same sponsored model)
1. **Planner** (read-only) — inspects files, writes deliverables/paths/
   format/method/verification plan. Wraps up at 10% of task time.
2. **Worker/contributor** — executes with code, writes deliverables,
   re-opens and self-checks. Wraps up with 25% of time left.
3. **WAO checker/verifier** (read-only, fresh context: task+plan+summary
   only) — recomputes key numbers independently, checks units/conversions,
   verifies cited code clauses/tables/callouts actually say what the
   deliverable claims, flags unsupported results as gaps. PASS or a
   numbered, fixable gap list; up to 2 fix rounds.
4. **Receipt** — `wao_checker.receipt(task, plan, summary)` SHA-256 hash
   logged per task (`wao-receipt: ...`) for audit/reproducibility.

`wao_checker.py` also carries the WAO invariants used across WAO lanes
(contributor != reviewer, checker separate, exact amount+payee needs human
sign-off, promise language FAIL) with 12 unit tests:
`python3 test_wao_checker.py`.

## Run / validate (PLE kit)
    # from a clone of https://github.com/google-research/ple
    uv run python -m kit check ../wao-ple-harness
    uv run python eval/run.py ../wao-ple-harness   # writes artifacts/ (29 dev tasks)
    uv run python -m kit artifacts ../wao-ple-harness

Local dev needs a model route per kit `docs/models.md` (local proxy for a
`google-cloud/<id>` model, or a local/personal model for artifacts, then
switch `model_api` in `submission.yaml` to the sponsored target before
committing). No API keys in this repo; Stage 2 keys are evaluator-injected.

## Status (2026-12-27)
Model target: `google-cloud/gemini-3.8-flash` (Greg chose Gemini Dec 27;
Flash for score-cost Pareto; serve.py already Gemini-compatible:
reasoning_effort=high, no Claude cache marks). Repo:
https://github.com/Gkskunk/wao-ple-harness (Gemini switch pushed Dec 27).
Checker tests 12/12 + local seeded eval 10/10 (8/8 seeded bad caught,
self-check baseline 0/8; synthetic, not dev scores). NOT yet: kit check /
dev-set artifacts (needs Docker+uv + funded model route; no spend
authorized), cross-model runs, final fig2/fig3 from dev data, Kaggle submit.
See `../PACKET.md`.
