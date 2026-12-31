"""WAO game layer: the Stake and Challenge game with earned reputation.

Evervolve AI, Apache-2.0. Pure Python, no I/O, so every rule here is unit
tested (`python3 test_wao_game.py`) and the harness only feeds it text.

Why a game. A single reviewer has no reason to be careful: it can pass weak
work (free ride) or flood the engineer with doubtful gaps (cheap talk). In
the WAO, agents earn standing only from outcomes. Each round of review is a
small game with a proper scoring rule, so an agent's best move is to report
what it actually believes:

Players
  Checkers (two or more, each with its own lens, fresh context, read only).
  The worker (the contributor who did the work).
  A referee (fresh context, read only) who settles disputes and holds no
  stake, so it has nothing to win.

One round
  1. Stake. Each checker files gaps, each with a confidence (a probability
     that the gap is a real defect) and a stake of 1 to 3, and forecasts the
     probability that the deliverable already passes (`p_pass`).
  2. Weigh. A gap's influence is its checker's confidence times the
     checker's share of reputation. Gaps at or over `FIX_THRESHOLD` go to the
     worker as required; the rest go as advisory notes. The consensus pass
     forecast is the reputation weighted mean of the `p_pass` forecasts.
  3. Challenge. For each required gap the worker either fixes it or disputes
     it with evidence.
  4. Settle. Fixed gaps count as real. The referee rules each dispute VALID
     (the gap was real, so it must still be fixed) or INVALID. With no time
     left for the referee, the side with more reputation wins the dispute.
  5. Score. Each gap pays its checker `stake * 4 * (0.25 - brier)`, where
     brier is (confidence - outcome) squared. A confident true flag earns
     close to its stake; a confident false alarm loses more than twice its
     stake. Each `p_pass` forecast is scored the same way against whether any
     gap in the round proved real, so passing work that a peer shows is
     broken costs reputation. The worker gains 1 for each dispute it wins and
     loses 1 for each it loses, so neither accepting everything nor
     disputing everything pays.

Reputation carries across every gap and every round of the task and decides
how much each agent moves the next round and the final verdict. The task
passes when the reputation weighted consensus `p_pass` reaches
`PASS_THRESHOLD` and no required gap is left.

Scope. In the competition each task runs in its own container with no state
and no network beyond the model, so reputation starts fresh on each task and
carries across the questions inside it. It is never read from outside the
task.
"""

import dataclasses
import hashlib
import json
import re

START_REP = 10.0
MIN_REP = 1.0  # a player is never silenced completely
MAX_STAKE = 3
CONF_RANGE = (0.05, 0.95)
FIX_THRESHOLD = 0.5
PASS_THRESHOLD = 0.8
MAX_GAPS = 12  # required gaps sent to the worker in one round
MAX_REVIEW_GAPS = 20  # gaps read from one checker in one round
FALLBACK_CONF = 0.6  # a gap written as plain text, with no confidence given
WORKER = "worker"
RESPONSES_HEADING = "## Gap responses"


@dataclasses.dataclass
class Gap:
  id: str
  agent: str
  issue: str
  confidence: float
  stake: int
  influence: float = 0.0


@dataclasses.dataclass
class Review:
  agent: str
  p_pass: float
  gaps: list


def _clamp(value, low, high):
  return max(low, min(high, value))


def _number(value, default):
  try:
    out = float(value)
  except (TypeError, ValueError):
    return default
  return default if out != out else out  # NaN


def _json_object(text):
  """Returns the last JSON object in `text` that has a `gaps` or `p_pass` key."""
  fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
  candidates = fenced[::-1]
  start = text.find("{")
  if start >= 0:
    candidates.append(text[start : text.rfind("}") + 1])
  for blob in candidates:
    try:
      obj = json.loads(blob)
    except ValueError:
      continue
    if isinstance(obj, dict) and ("gaps" in obj or "p_pass" in obj):
      return obj
  return None


def parse_review(agent, text, prefix="R1A"):
  """Reads one checker's reply into a `Review`, tolerating plain text.

  Gap ids are `prefix` plus a two digit number (R1A01), so no id is a prefix
  of another.
  """
  text = text or ""
  obj = _json_object(text)
  gaps = []
  if obj is not None:
    p_pass = _clamp(_number(obj.get("p_pass"), 0.5), *CONF_RANGE)
    for raw in obj.get("gaps") or []:
      if isinstance(raw, str):
        raw = {"issue": raw}
      if not isinstance(raw, dict) or not str(raw.get("issue", "")).strip():
        continue
      gaps.append(
          Gap(
              id="",
              agent=agent,
              issue=str(raw["issue"]).strip(),
              confidence=_clamp(
                  _number(raw.get("confidence"), FALLBACK_CONF), *CONF_RANGE
              ),
              stake=int(_clamp(round(_number(raw.get("stake"), 1)), 1, MAX_STAKE)),
          )
      )
  elif text.strip("*_. \r\n\t").upper() in ("", "PASS"):
    p_pass = CONF_RANGE[1]
  else:
    items = re.split(r"(?m)^\s*(?:\d+[.)]|[-*])\s+", text)
    issues = [i.strip() for i in items if i.strip()] or [text.strip()]
    gaps = [
        Gap("", agent, issue, FALLBACK_CONF, 1) for issue in issues
    ]
    p_pass = 0.3
  gaps = gaps[:MAX_REVIEW_GAPS]
  for n, gap in enumerate(gaps, 1):
    gap.id = f"{prefix}{n:02d}"
  return Review(agent, p_pass, gaps)


class Ledger:
  """Reputation for the task's players; carries across rounds and gaps."""

  def __init__(self, checkers, worker=WORKER):
    self.checkers = list(checkers)
    self.worker = worker
    self.rep = {a: START_REP for a in [*self.checkers, worker]}
    self.events = []

  def influence(self, agent):
    """The checker's reputation share, scaled so equal standing gives 1.0."""
    total = sum(self.rep[a] for a in self.checkers)
    return self.rep[agent] * len(self.checkers) / total

  def credit(self, agent, delta, why):
    self.rep[agent] = max(MIN_REP, self.rep[agent] + delta)
    self.events.append((agent, round(delta, 3), why))

  def snapshot(self):
    return {a: round(r, 2) for a, r in self.rep.items()}


def weigh(reviews, ledger):
  """Stage 2: returns (consensus p_pass, required gaps, advisory gaps)."""
  total = sum(ledger.influence(r.agent) for r in reviews) or 1.0
  consensus = sum(ledger.influence(r.agent) * r.p_pass for r in reviews) / total
  gaps = [g for r in reviews for g in r.gaps]
  for gap in gaps:
    gap.influence = ledger.influence(gap.agent) * gap.confidence
  gaps.sort(key=lambda g: (-g.influence, -g.stake, g.id))
  required = [g for g in gaps if g.influence >= FIX_THRESHOLD][:MAX_GAPS]
  advisory = [g for g in gaps if g not in required]
  return consensus, required, advisory


def passes(consensus, required):
  return consensus >= PASS_THRESHOLD and not required


def gap_brief(required, advisory):
  """The text the worker gets: required gaps first, each with its id."""
  lines = ["Required (fix each, or dispute it with evidence):"]
  lines += [f"- {g.id}: {g.issue}" for g in required] or ["- none"]
  if advisory:
    lines.append("Advisory (lower confidence or standing; fix if real):")
    lines += [f"- {g.id}: {g.issue}" for g in advisory]
  return "\n".join(lines)


def _answers(text, ids, words):
  """Maps each id in `ids` to the first of `words` written after it."""
  found = {}
  for line in (text or "").splitlines():
    for gid in ids:
      if gid in line and gid not in found:
        tail = line.split(gid, 1)[1].upper()
        hits = [(tail.find(w), w) for w in words if w in tail]
        if hits:
          found[gid] = min(hits)[1]
  return found


def split_answer(text):
  """Splits the worker's reply into (summary, gap responses)."""
  text = text or ""
  head, sep, tail = text.partition(RESPONSES_HEADING)
  return (head.strip(), tail) if sep else (text.strip(), text)


def parse_responses(text, gaps):
  """Stage 3: the worker's answers. Unanswered gaps count as fixed."""
  found = _answers(text, [g.id for g in gaps], ("DISPUTE", "FIXED"))
  return {g.id: found.get(g.id, "FIXED") for g in gaps}


def parse_rulings(text, gap_ids):
  """Stage 4: referee rulings. An unruled dispute leaves the gap standing."""
  found = _answers(text, gap_ids, ("INVALID", "VALID"))
  return {gid: found.get(gid, "VALID") == "VALID" for gid in gap_ids}


def default_rulings(ledger, gaps, disputed):
  """Stage 4 without a referee: the side with more reputation wins."""
  by_id = {g.id: g for g in gaps}
  return {
      gid: ledger.rep[by_id[gid].agent] >= ledger.rep[ledger.worker]
      for gid in disputed
  }


def settle(ledger, reviews, required, responses, rulings):
  """Stage 5: scores every gap and forecast; returns gap outcomes (1 = real).

  Required gaps are settled by the worker's answer and the rulings. Advisory
  gaps were not tested, so they move no reputation.
  """
  outcomes = {}
  for gap in required:
    if responses.get(gap.id) == "DISPUTE":
      real = bool(rulings.get(gap.id, True))
      ledger.credit(
          ledger.worker,
          -1.0 if real else 1.0,
          f"dispute {'lost' if real else 'won'} {gap.id}",
      )
    else:
      real = True
    outcomes[gap.id] = 1 if real else 0
    brier = (gap.confidence - outcomes[gap.id]) ** 2
    ledger.credit(
        gap.agent,
        gap.stake * 4 * (0.25 - brier),
        f"gap {gap.id} {'real' if real else 'false alarm'}",
    )
  any_real = 1 if any(outcomes.values()) else 0
  for review in reviews:
    brier = (review.p_pass - (1 - any_real)) ** 2
    ledger.credit(review.agent, 4 * (0.25 - brier) / 2, "pass forecast")
  return outcomes


def to_fix(required, responses, rulings):
  """Gaps the worker must still fix: disputes it lost."""
  return [
      g
      for g in required
      if responses.get(g.id) == "DISPUTE" and rulings.get(g.id, True)
  ]


def receipt(task, plan, summary, ledger):
  """Hashed audit receipt: the task, the plan, the result and the game record."""
  payload = {
      "task": task,
      "plan": plan,
      "summary": summary,
      "reputation": ledger.snapshot(),
      "events": ledger.events,
  }
  return hashlib.sha256(
      json.dumps(payload, sort_keys=True).encode()
  ).hexdigest()[:16]
