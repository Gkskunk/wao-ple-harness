"""End to end test of serve.solve() with a scripted model and a fake task.

No network and no model spend: the OpenAI client is replaced by a script
that plays each role, and the session is an in-memory stand-in for the task
container. Run: python3 test_serve_game.py (needs the `openai` package).
"""
import asyncio
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MODEL_NAME", "gemini-3.8-flash")
os.environ.setdefault("OPENAI_API_KEY", "test-only")
import serve  # noqa: E402

WRONG = "beam moment 120 kN*m"
RIGHT = "beam moment 135 kN*m"


class FakeSession:
  instruction = "Check the beam and write /app/out/calc.md"
  workdir = "/app"

  def __init__(self):
    self.files = {}
    self.logs = []
    self.final_message = ""

  def time_left(self):
    return 3600.0

  async def exec(self, command, timeout_sec=120):
    return {"exit_code": 0, "output": "ok"}

  async def read_file(self, path):
    return self.files.get(path, "").encode()

  async def write_file(self, path, content):
    self.files[path] = content
    return path

  async def log(self, text):
    self.logs.append(text)

  async def usage(self, *args):
    pass


def reply(content=None, tool=None):
  calls = None
  if tool:
    calls = [types.SimpleNamespace(
        id="c1", type="function",
        function=types.SimpleNamespace(name=tool[0], arguments=tool[1]))]
  message = types.SimpleNamespace(content=content, tool_calls=calls)

  def dump(exclude_none=True):
    out = {"role": "assistant"}
    if content is not None:
      out["content"] = content
    if calls:
      out["tool_calls"] = [{"id": "c1", "type": "function", "function": {
          "name": tool[0], "arguments": tool[1]}}]
    return out
  message.model_dump = dump
  return types.SimpleNamespace(
      choices=[types.SimpleNamespace(message=message, finish_reason="stop")],
      usage=None)


def make_model(session, numbers_bluffs=False):
  """Plays the roles by reading each request's system prompt."""

  async def create(model, messages, tools, **kw):
    system, last = messages[0]["content"], messages[-1]
    if system.startswith("You plan"):
      return reply("Plan: write /app/out/calc.md with the moment.")
    if system.startswith("You are <NAME>") or "a WAO checker" in system:
      done = RIGHT in session.files.get("/app/out/calc.md", "")
      if "checker-numbers" in system:
        if done:
          return reply('```json\n{"p_pass": 0.9, "gaps": []}\n```')
        return reply('```json\n{"p_pass": 0.1, "gaps": [{"issue": '
                     '"calc.md moment should be 135", "confidence": 0.9, '
                     '"stake": 3}]}\n```')
      gaps = '[{"issue": "calc.md lacks a title block", "confidence": 0.8, "stake": 2}]'
      if done or not numbers_bluffs:
        gaps = "[]" if done else gaps
      return reply(f'```json\n{{"p_pass": {0.9 if done else 0.4}, "gaps": {gaps}}}\n```')
    if system.startswith("You are the WAO referee"):
      return reply("R1B01: INVALID, the title block is present.")
    # the worker
    if last["role"] == "user" and "staked on these gaps" in last["content"]:
      return reply(
          None, ("write_file", '{"path": "/app/out/calc.md", "content": "'
                 + RIGHT + ' | title block"}'))
    if last["role"] == "tool" and RIGHT in session.files.get("/app/out/calc.md", ""):
      return reply(
          "calc.md now gives 135 kN*m.\n## Gap responses\n"
          "R1A01: FIXED moment recomputed\nR1B01: DISPUTE the title block is on line 1")
    if last["role"] == "tool":
      return reply("calc.md written: " + WRONG)
    return reply(None, ("write_file", '{"path": "/app/out/calc.md", "content": "'
                        + WRONG + '"}'))

  return create


def run(numbers_bluffs=False):
  session = FakeSession()
  serve.client = types.SimpleNamespace(chat=types.SimpleNamespace(
      completions=types.SimpleNamespace(create=make_model(session, numbers_bluffs))))
  summary = asyncio.run(serve.solve(session))
  return session, summary


def test_game_fixes_work_and_moves_reputation():
  session, summary = run()
  assert RIGHT in session.files["/app/out/calc.md"]
  assert "135" in summary and "Gap responses" not in session.final_message
  logs = "\n".join(session.logs)
  assert "game round 1" in logs and "game settle 1" in logs and "wao-receipt" in logs
  assert "'R1A01': 1" in logs  # the true flag was settled as real
  assert "'R1B01': 0" in logs  # the referee threw out the false alarm
  assert "game round 2" in logs  # round 2 ran with the earned reputation


if __name__ == "__main__":
  test_game_fixes_work_and_moves_reputation()
  print("PASS test_game_fixes_work_and_moves_reputation")
  print("\n".join(l[:300] for l in run()[0].logs if l.startswith(("game", "wao"))))
