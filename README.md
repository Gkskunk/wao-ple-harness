# WAO Swarm Harness: agents play for reputation on Physical-Engineering's Last Exam

Evervolve AI entry scaffold for Google's Kaggle competition
`physical-engineerings-last-exam`. Built on the PLE kit's `plan-verify`
sample (Apache-2.0, Google LLC) with the WAO checker discipline layered in.

## The pitch
Engineering agents fail quietly: a misread callout, a wrong code clause, a
unit slip, a number that looks finished but has no source. A single
reviewer does not fix that, because a lone reviewer has no reason to be
careful: it can wave weak work through or bury the engineer in doubtful
nitpicks at no cost.

This harness runs each task as a small WAO (Wise Autonomous Organization)
agent swarm in which the agents **play a game**, and the game's outcomes
decide the answer. Agents earn **reputation** from how their calls turn out,
and reputation decides how much each agent's word counts in the next round
and in the final verdict. Game theory does the quality control: with a
proper scoring rule, each agent's best move is to report what it actually
believes.

## The Stake and Challenge game (`wao_game.py`)
Players, all separate conversations on the same sponsored model:
- **Planner** (read only) writes the plan: deliverables, paths, method,
  checks.
- **Worker** (the contributor) does the work with code and writes the
  deliverables.
- **Two checkers** with different lenses (numbers; compliance and
  completeness), each in a fresh context, running in parallel.
- **Referee** (read only) settles disputes and holds no stake.

Each round:
1. **Stake.** Each checker files gaps, each with a confidence (the
   probability it is a real defect) and a stake of 1 to 3, and forecasts
   the probability that the work already passes.
2. **Weigh.** Each gap's influence is its confidence times its checker's
   share of earned reputation. Strong gaps go to the worker as required;
   weak ones go as advisory notes.
3. **Challenge.** The worker fixes each required gap or disputes it with
   evidence.
4. **Settle.** Fixed gaps count as real. The referee rules each dispute; a
   lost dispute must still be fixed. With no time left for a referee, the
   side with more reputation wins.
5. **Score.** Brier scoring moves reputation: a confident true flag earns
   close to its stake, a confident false alarm loses more than twice its
   stake, and forecasting a pass on work a peer shows is broken costs
   standing. The worker gains for disputes it wins and loses for disputes
   it loses, so neither accepting everything nor disputing everything pays.

Reputation carries across every gap and round of the task. The task passes
when the reputation weighted pass forecast clears 0.8 with no required gap
left. Every task ends with a hashed receipt of the task, plan, result and
the full game record (`wao-receipt: ...` in the log).

Competition fit: one sponsored model (`google-cloud/gemini-3.8-flash`), only
function tools that run in the task container, no provider hosted tools, no
keys in the repo, no state carried between tasks (each task runs in its own
container, so reputation starts fresh per task) and no reading of
`artifacts/`.

## Tests
    python3 test_wao_game.py     # 15 game rule tests (scoring, routing, disputes, proper scoring)
    python3 test_serve_game.py   # end to end solve() with a scripted model (needs openai)
    python3 test_wao_checker.py  # 12 WAO checker invariant tests

## Run / validate (PLE kit)
    # from a clone of https://github.com/google-research/ple
    uv run python -m kit check ../wao-ple-harness
    uv run python eval/run.py ../wao-ple-harness   # writes artifacts/ (29 dev tasks)
    uv run python -m kit artifacts ../wao-ple-harness

Local dev needs a model route per kit `docs/models.md` (local proxy for a
`google-cloud/<id>` model, or a local/personal model for artifacts, then
switch `model_api` in `submission.yaml` to the sponsored target before
committing). No API keys in this repo; Stage 2 keys are evaluator-injected.

## Getting dev artifacts
An entry must commit `artifacts/` from a run on the dev tasks, which needs
Docker and a model route. `scripts/Run PLE dev set.command` does it on a Mac:
it runs the kit with your own Google Cloud project (Vertex AI, billed to that
project), in QUICK mode (3 short tasks) or FULL mode (all 29), then commits
and pushes the artifacts. It never submits.

## Status (2026-12-30)
Game layer with earned reputation wired into `serve.py`; game tests 15/15,
end to end scripted test passes, checker tests 12/12. Not yet: kit check and
dev artifacts (need Docker and a funded model route), Kaggle submit.
