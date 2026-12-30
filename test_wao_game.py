"""Unit tests for the WAO game layer (python3 test_wao_game.py)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wao_game as g

A, B = "checker-numbers", "checker-compliance"

JSON_REVIEW = """I recomputed the beam check.
```json
{"p_pass": 0.2, "gaps": [
  {"issue": "calc.xlsx B12 uses kN where the load is in kips", "confidence": 0.9, "stake": 3},
  {"issue": "memo cites ASCE 7-22 12.8.6 but the table is 12.8-2", "confidence": 0.4, "stake": 1}
]}
```"""


def ledger():
  return g.Ledger([A, B])


def test_parse_json_review():
  r = g.parse_review(A, JSON_REVIEW, "R1A")
  assert r.p_pass == 0.2
  assert [x.id for x in r.gaps] == ["R1A01", "R1A02"]
  assert r.gaps[0].confidence == 0.9 and r.gaps[0].stake == 3


def test_parse_clamps_bad_numbers():
  r = g.parse_review(A, '{"p_pass": 7, "gaps": [{"issue": "x", "confidence": "high", "stake": 99}]}')
  assert r.p_pass == 0.95
  assert r.gaps[0].confidence == g.FALLBACK_CONF and r.gaps[0].stake == 3


def test_parse_plain_pass_and_plain_list():
  assert g.parse_review(A, "**PASS.**").gaps == []
  assert g.parse_review(A, "**PASS.**").p_pass == 0.95
  r = g.parse_review(A, "1. Missing sheet 2\n2. Wrong units in C4")
  assert [x.issue for x in r.gaps] == ["Missing sheet 2", "Wrong units in C4"]
  assert r.p_pass == 0.3


def test_ids_never_prefix_each_other():
  text = '{"p_pass": 0.1, "gaps": [' + ",".join(['{"issue": "g"}'] * 30) + "]}"
  ids = [x.id for x in g.parse_review(A, text, "R2B").gaps]
  assert len(ids) == g.MAX_REVIEW_GAPS
  assert not any(a != b and b.startswith(a) for a in ids for b in ids)


def test_equal_reputation_routes_by_confidence():
  lg = ledger()
  ra = g.parse_review(A, JSON_REVIEW, "R1A")
  rb = g.parse_review(B, '{"p_pass": 0.9, "gaps": []}', "R1B")
  consensus, required, advisory = g.weigh([ra, rb], lg)
  assert abs(consensus - 0.55) < 1e-9
  assert [x.id for x in required] == ["R1A01"]
  assert [x.id for x in advisory] == ["R1A02"]
  assert not g.passes(consensus, required)


def test_reputation_moves_influence():
  lg = ledger()
  lg.rep[A] = 4.0  # earned a poor record earlier in the task
  r = g.parse_review(A, '{"p_pass": 0.1, "gaps": [{"issue": "x", "confidence": 0.8}]}', "R2A")
  consensus, required, advisory = g.weigh([r, g.Review(B, 0.95, [])], lg)
  assert not required and len(advisory) == 1  # 0.8 * 8/14 < 0.5
  assert consensus > 0.7  # B's forecast now dominates


def test_settle_rewards_true_flags_and_punishes_false_alarms():
  lg = ledger()
  ra = g.parse_review(A, JSON_REVIEW, "R1A")
  rb = g.Review(B, 0.9, [])
  _, required, _ = g.weigh([ra, rb], lg)
  out = g.settle(lg, [ra, rb], required, {"R1A01": "FIXED"}, {})
  assert out == {"R1A01": 1}
  assert lg.rep[A] > g.START_REP  # confident true flag + right forecast
  assert lg.rep[B] < g.START_REP  # forecast pass on broken work


def test_lost_dispute_costs_worker_and_must_be_fixed():
  lg = ledger()
  gap = g.Gap("R1A01", A, "x", 0.9, 2, 0.9)
  rev = g.Review(A, 0.1, [gap])
  resp = {"R1A01": "DISPUTE"}
  rulings = {"R1A01": True}
  g.settle(lg, [rev], [gap], resp, rulings)
  assert lg.rep[g.WORKER] == g.START_REP - 1
  assert g.to_fix([gap], resp, rulings) == [gap]


def test_won_dispute_pays_worker_and_costs_checker_more_than_stake():
  lg = ledger()
  gap = g.Gap("R1A01", A, "x", 0.95, 2, 0.95)
  rev = g.Review(A, 0.5, [gap])
  g.settle(lg, [rev], [gap], {"R1A01": "DISPUTE"}, {"R1A01": False})
  assert lg.rep[g.WORKER] == g.START_REP + 1
  assert g.START_REP - lg.rep[A] > 2 * gap.stake


def test_truthful_report_beats_bluffing():
  # Proper scoring: for a gap that is real with probability 0.7, reporting 0.7
  # earns more on average than overclaiming 0.95 or underclaiming 0.3.
  def expected(conf, p=0.7):
    pay = lambda o: 4 * (0.25 - (conf - o) ** 2)
    return p * pay(1) + (1 - p) * pay(0)
  assert expected(0.7) > expected(0.95) and expected(0.7) > expected(0.3)


def test_reputation_floor():
  lg = ledger()
  lg.credit(A, -100, "test")
  assert lg.rep[A] == g.MIN_REP


def test_parse_responses_and_rulings():
  gaps = [g.Gap("R1A01", A, "x", 0.9, 1), g.Gap("R1A02", A, "y", 0.9, 1), g.Gap("R1B01", B, "z", 0.9, 1)]
  resp = g.parse_responses(
      "R1A01: FIXED, units corrected\nR1A02: DISPUTE - the table value is 0.044, see calc row 9", gaps
  )
  assert resp == {"R1A01": "FIXED", "R1A02": "DISPUTE", "R1B01": "FIXED"}
  rul = g.parse_rulings("R1A02: INVALID, the deliverable is right", ["R1A02", "R1B01"])
  assert rul == {"R1A02": False, "R1B01": True}
  assert g.parse_rulings("R1A02: VALID", ["R1A02"]) == {"R1A02": True}


def test_default_rulings_follow_reputation():
  lg = ledger()
  gap = g.Gap("R1A01", A, "x", 0.9, 1)
  assert g.default_rulings(lg, [gap], ["R1A01"]) == {"R1A01": True}
  lg.rep[g.WORKER] = 15.0
  assert g.default_rulings(lg, [gap], ["R1A01"]) == {"R1A01": False}


def test_passes_needs_consensus_and_no_required_gap():
  assert g.passes(0.85, [])
  assert not g.passes(0.75, [])
  assert not g.passes(0.9, [g.Gap("x", A, "y", 0.9, 1)])


def test_receipt_changes_with_game_record():
  lg = ledger()
  first = g.receipt("t", "p", "s", lg)
  lg.credit(A, 1, "x")
  assert g.receipt("t", "p", "s", lg) != first


if __name__ == "__main__":
  tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
  failed = 0
  for name, fn in tests:
    try:
      fn()
      print(f"PASS {name}")
    except AssertionError as e:
      failed += 1
      print(f"FAIL {name}: {e}")
  print(f"{len(tests) - failed}/{len(tests)} passed")
  sys.exit(1 if failed else 0)
