"""One episode of the code interface: replies in, their code into the sandbox, observations out.

    session = Session(env)                       # the trusted side: chip, clock, budget, commits, score
    with Sandbox(provider()) as sandbox:         # the untrusted side: the interpreter the code runs in
        episode = Episode(session, sandbox)
        observation = episode.start()
        while not episode.over:
            observation = episode.step(model(observation))
    score = session.score()

A turn is one model reply. Its last fenced ``python`` block is run; what the code printed comes back with one
status line. Whatever goes wrong on the untrusted side (no code, a syntax error, an exception, a limit, a dead
interpreter) costs that turn and nothing else. The episode ends as the JSON interface's does: a stop, the turn
cap or the budget, always in a scored stop; and also when the sandbox cannot be restarted, which scores the
chip as it stands.

``Episode.resume`` rebuilds an interrupted episode from its two logs. The trusted side is replayed from the
request log, which is exact. The interpreter is rebuilt by running again the code of the turns since its last
restart; if that code does not send the requests it sent the first time, the interpreter starts empty instead
and the model is told, as after a crash.
"""
from __future__ import annotations

import re

from chipcal.schedule import events as ev
from chipcal.schedule import sandbox as sandboxmod
from chipcal.schedule.session import Session, replay

CODE_CHARS = 20_000
FENCE = re.compile(r"```[ \t]*(?:python|py)[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)
NO_CODE = "No code was run: the reply holds no fenced ```python block."
TOO_LONG = "No code was run: the code block is longer than {limit} characters."
TRUNCATED = "\n... (output cut at {limit} characters)"
OVER = "The episode is over ({reason})."


def visible(reply: str) -> str:
    """A reply without its thinking."""
    return THINKING.sub("", reply or "").strip()


def extract_code(reply: str) -> str | None:
    """The code of a reply: its last fenced ``python`` block, or None."""
    blocks = FENCE.findall(visible(reply))
    return blocks[-1] if blocks else None


class Episode:
    def __init__(self, session: Session, sandbox, *, code_chars: int = CODE_CHARS, sink=None):
        """``sink(record)`` receives each turn's transcript record; without it they collect in ``self.turns``."""
        self.session, self.sandbox, self.code_chars = session, sandbox, int(code_chars)
        self.turns, self._sink = [], sink
        self._note = None                         # a line the next observation starts with

    @property
    def over(self) -> bool:
        return self.session.over

    def status_line(self) -> str:
        session = self.session
        if session.over:
            return "[lab] " + OVER.format(reason=session.end_reason)
        ce = session.chain_env
        return (f"[lab] reply {session.turn} of {session.max_turns} | requests {session.counters['requests']} of "
                f"{session.max_requests} | lab time {ce.total_time:.1f} s used, {ce.tau:.1f} s left")

    def start(self) -> str:
        """Start the interpreter and return the first message for the model."""
        from chipcal.schedule.prompt import first_message
        text = first_message(self.session.state())
        if not self.sandbox.start(self.session.state()):
            text += "\n\n" + self._lost()
        return text

    def _lost(self) -> str:
        """The sandbox cannot be started: the episode ends in a scored stop, as one more (empty) turn."""
        session = self.session
        session.begin_turn()
        session.end_turn("lost")
        output = self.sandbox.limits.message("lost")
        observation = output + "\n" + self.status_line()
        (self._sink or self.turns.append)({"turn": session.turn, "code": None, "status": "lost", "output": output,
                                           "observation": observation, "requests": session.counters["requests"],
                                           "lab_time_s": float(session.chain_env.total_time)})
        return observation

    def step(self, reply: str, **extra) -> str:
        """One model reply to the next observation. ``extra`` is kept in the turn's transcript record."""
        if self.over:
            return self.status_line()
        code = extract_code(reply)
        observation, record = self._run(code)
        record.update(reply=reply, **extra)
        (self._sink or self.turns.append)(record)
        return observation

    def run_code(self, code: str) -> str:
        """One turn from its code alone (a scripted policy)."""
        if self.over:
            return self.status_line()
        observation, record = self._run(code)
        (self._sink or self.turns.append)(record)
        return observation

    def _run(self, code):
        session = self.session
        session.begin_turn()
        if code is None:
            status, output = "no_code", NO_CODE
        elif len(code) > self.code_chars:
            status, output = "no_code", TOO_LONG.format(limit=self.code_chars)
        else:
            execution = self.sandbox.execute(code, session.handle, session.state)
            status = execution.status
            output = execution.output or (sandboxmod.NO_OUTPUT if status == "ok" else "")
            if execution.truncated:
                output += TRUNCATED.format(limit=self.sandbox.limits.output_chars)
        session.end_turn(status)
        note, self._note = self._note, None
        observation = "\n".join(part for part in (note, output.rstrip("\n"), self.status_line()) if part)
        record = {"turn": session.turn, "code": code, "status": status, "output": output, "observation": observation,
                  "requests": session.counters["requests"], "lab_time_s": float(session.chain_env.total_time)}
        return observation, record

    # ------------------------------------------------------------------ an interrupted episode
    @classmethod
    def resume(cls, make_env, sandbox, requests: list, turns: list, *, request_sink=None, **options) -> "Episode":
        """The episode whose logs are ``requests`` (the session's records) and ``turns`` (the transcript's).

        ``make_env()`` returns a freshly reset environment on the episode's chip. The logs may differ in length
        by the turn that was being written when the episode was interrupted; the shorter one counts.
        ``request_sink`` receives the session's records from here on."""
        count = min(len(requests), len(turns))
        requests, turns = requests[:count], turns[:count]
        session = None
        if not (count and "end" in requests[-1]):      # the logs of a finished episode need no interpreter
            restarts = [n for n, turn in enumerate(turns) if turn["status"] in ("timeout", "crashed")]
            first = restarts[-1] + 1 if restarts else 0
            session = replay(make_env(), requests[:first])
            same = not session.over and sandbox.start(session.state())
            for position in range(first, count):
                if not same or session.over:
                    break
                session.begin_turn()
                code, status = turns[position]["code"], turns[position]["status"]
                if code is not None and status != "no_code":
                    status = sandbox.execute(code, session.handle, session.state).status
                session.end_turn(status)
                same = ev.dumps(session.log[-1]) == ev.dumps(requests[position])
            if not same or len(session.log) != count:
                session = None
        note, lost = None, False
        if session is None:
            # Nothing is left to run, or the code did not repeat itself: keep the lab's exact state and give up
            # the interpreter's.
            session = replay(make_env(), requests)
            if not session.over:
                lost = not sandbox.start(session.state())
                note = None if lost else sandboxmod.RESTARTED
        session.log, session._sink = [], request_sink
        episode = cls(session, sandbox, **options)
        episode._note = note
        if lost:
            episode._lost()
        return episode


__all__ = ["CODE_CHARS", "Episode", "extract_code", "visible"]
