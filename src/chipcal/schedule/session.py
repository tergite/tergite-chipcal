"""The trusted side of one schedule-protocol episode.

A ``Session`` wraps a reset environment and answers protocol requests, one JSON object each:

    {"op": "run", "events": {...}}                                   an event list (chipcal.schedule.events)
    {"op": "commit_frequency", "qubit": "q0", "transition": "f01", "frequency_hz": 4.85e9}
    {"op": "commit", "coupler": "c0", "param": "cz_pulse_frequency", "value": 4.1e8}
    {"op": "benchmark", "coupler": "c0"}                             the environment's interleaved RB
    {"op": "state"}                                                  the public lab state, free
    {"op": "stop"}                                                   end the episode and score it

Every reply is a JSON object with ``ok``. A request is *rejected* (``ok`` false, ``rejected`` true) when the lab
cannot do what it asks: nothing happens, no lab time passes, no random number is drawn, and the message describes
the request, never the chip. A measurement can also *fail* (``failed`` true): the lab ran it and got no data; it
is charged in full, draws no random number, and its message is one fixed sentence.

The session keeps what the JSON interface keeps in ``ChainCalibrationEnv``: the chip, the lab clock, the
budget, the commits and the score. Commits, the benchmark and the stop go through ``ChainCalibrationEnv.step``
unchanged, so they mean what they mean there. It adds the LO of every output, the turn and request counters,
and the log of requests an episode is replayed from. It imports nothing from the untrusted side and evaluates
nothing it receives: a request is data, checked key by key.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from copy import deepcopy

from chipcal.core.actions import COMMITTABLE
from chipcal.schedule import events as ev
from chipcal.schedule import executor
from chipcal.schedule import plan as planmod
from chipcal.schedule.events import Rejected
from chipcal.schedule.plan import initial_lo, lab_of

TRANSITIONS = ("readout", "f01", "f12")
OPS = ("run", "commit_frequency", "commit", "benchmark", "state", "stop")
REQUESTS_PER_TURN = 32            # priced or rejected, in one execution of the model's code
REJECTIONS_PER_TURN = 16
REQUESTS_PER_TURN_CAP = 4         # episode cap on requests = this many times the turn cap
TURN_LIMIT = "this turn's request limit is reached; the rest of this code's requests are refused"
OVER = "the episode is over"
NO_TURN = "no turn is open"
NO_TIME = "the request does not fit the remaining lab time"
INTERNAL = "the environment could not process this request"
REFUSED = "this request was refused when the episode ran; its log does not hold the reason"


def _fields(request, required):
    extra = [key for key in request if key not in required and key != "op"]
    missing = [key for key in required if key not in request]
    if extra or missing:
        problem = f"unknown key {str(extra[0])[:40]!r}" if extra else f"missing key {missing[0]!r}"
        raise Rejected(f"{request['op']}: {problem}; it takes {list(required)}")


def _real(value, what):
    if type(value) not in (int, float) or isinstance(value, bool) or not math.isfinite(value) or abs(value) > 1e30:
        raise Rejected(f"{what} must be a finite number")
    return float(value)


class Session:
    def __init__(self, env, sink=None):
        """``env`` is a ``ChainAgentEnv`` after ``reset``, built with discovery and without guardrails.
        ``sink(record)`` receives each turn's log record; without it the records collect in ``self.log``."""
        self.env, self.chain_env = env, env._env
        if self.chain_env.discovery is None:
            raise ValueError("the schedule protocol needs an environment with discovery")
        if self.chain_env.guardrails:
            raise ValueError("the schedule protocol needs an environment without guardrails: it rejects, it does not repair")
        self.lo = initial_lo(self.chain_env)
        self._lo_start = set(self.lo)         # the outputs no request has named yet (plan.LO_START_HZ)
        self.max_turns = int(env.max_turns)
        self.max_requests = REQUESTS_PER_TURN_CAP*self.max_turns
        self.turn = 0
        self.counters = {"requests": 0, "rejected": 0, "failed": 0, "sandbox_failures": 0, "internal": 0}
        self.terminated = self.truncated = False
        self.terminal_reward = None
        self.end_reason = None
        self.log, self._sink = [], sink
        # A listener: on_reply(turn, k, logged, reply) is told every reply as it is given, the values of a run
        # included; k counts the turn's requests from 1, logged is the request as the log keeps it. What it
        # raises is dropped. chipcal.schedule.runner keeps the replies of an episode with it.
        self.on_reply = None
        self._record = None
        self._turn_requests = self._turn_rejected = 0
        self._settled = None                  # the wall clock after this turn's last charged request, without the
                                              # agent's latency (realism)

    # ------------------------------------------------------------------ public state
    @property
    def over(self) -> bool:
        return self.terminated or self.truncated

    def lab(self) -> planmod.Lab:
        return lab_of(self.chain_env, self.lo, lo_start=self._lo_start)

    def state(self) -> dict:
        """Everything the agent may know about the lab now. The reset observation holds the same facts."""
        ce, discovery = self.chain_env, self.chain_env.discovery
        labels = ce.qubit_labels()
        low, high = planmod.LIMITS["dc_current"]
        return {
            "qubits": labels,
            "couplers": [{"label": label, "control": pair[0], "target": pair[1]}
                         for label, pair in self.lab().couplers.items()],
            "design_frequencies_hz": deepcopy(discovery.design),
            "design_uncertainty_hz": float(discovery.settings.design_bound_hz),
            "committed_frequencies_hz": deepcopy(discovery.committed),
            "discovery_complete": bool(discovery.ready),
            "lo_hz": dict(self.lo),
            "if_limit_hz": float(discovery.settings.max_if_hz),
            "committed": {label: config.as_dict() for label, config in zip(ce.coupler_labels(), ce.configs)},
            "bias_limits_a": [float(low), float(high)],
            "f_star": float(ce.f_star),
            "budget_s": float(ce.budget_seconds),
            "remaining_s": float(ce.tau),
            "lab_time_s": float(ce.total_time),
            "turn": self.turn, "max_turns": self.max_turns,
            "requests": self.counters["requests"], "max_requests": self.max_requests,
        }

    # ------------------------------------------------------------------ turns
    def begin_turn(self) -> None:
        """A model reply arrived. Call before running its code."""
        self.turn += 1
        self._turn_requests = self._turn_rejected = 0
        self._settled = None
        self._record = {"turn": self.turn, "requests": []}

    def end_turn(self, sandbox: str = "ok") -> None:
        """The reply's code has finished (``sandbox``: ok, error, timeout, crashed, lost). Ends the episode in a
        scored stop when the turn cap is reached, or when the sandbox is lost for good."""
        record, self._record = self._record or {"turn": self.turn, "requests": []}, None
        record["sandbox"] = sandbox
        if sandbox in ("timeout", "crashed", "lost"):
            self.counters["sandbox_failures"] += 1
        if not self.over and sandbox == "lost":
            self._force_stop("sandbox lost")
        if not self.over and self.turn >= self.max_turns:
            self._force_stop("turn cap")
        if self.over:
            record["end"] = self.end_reason
        (self._sink or self.log.append)(record)

    def finish(self) -> None:
        """End an episode that nothing will continue (the model's side of the conversation is gone, or a log ends
        before its episode did): one last turn that holds a stop request, so the chip is scored as it stands."""
        if not self.over:
            self.begin_turn()
            self.handle({"op": "stop"})
            self.end_turn()

    def _force_stop(self, reason):
        result = self.chain_env.step({"stop": True})
        self._finish(result, reason)

    def _finish(self, result, reason):
        self.terminated, self.truncated = bool(result.terminated), bool(result.truncated)
        self.terminal_reward = float(result.reward)
        self.end_reason = reason
        self.env._terminated = True
        self.env.transcript.terminated, self.env.transcript.truncated = self.terminated, self.truncated
        self.env.transcript.terminal_reward = self.terminal_reward
        self.env.transcript.total_reward = self.terminal_reward
        self.env.transcript.final_config = [config.as_dict() for config in self.chain_env.configs]

    def score(self) -> dict:
        """The benchmark score of the episode (``ChainAgentEnv.score``) and the protocol's counters."""
        if not self.over:
            raise RuntimeError("the episode is not over; an episode is scored after its stop")
        self.env.turn = self.turn
        self.env._n_invalid = self.counters["rejected"]
        score = self.env.score()
        score.update(interface="schedule", n_protocol_requests=self.counters["requests"],
                     n_rejected_requests=self.counters["rejected"],
                     n_failed_measurements=self.counters["failed"],
                     n_sandbox_failures=self.counters["sandbox_failures"], end_reason=self.end_reason)
        return score

    # ------------------------------------------------------------------ requests
    def handle_line(self, line) -> str:
        """One line from the untrusted side to the reply line. Never raises."""
        try:
            request, problem = ev.loads(line), None
        except Rejected as exc:
            request, problem = None, str(exc)
        return ev.dumps(self.handle(request, problem))

    def handle(self, request, problem=None, marker=None) -> dict:
        """One request to its reply. Never raises: an error inside the environment becomes a fixed message.
        ``problem`` says why the request could not even be read; it is then refused like any other bad request.
        ``marker`` is a replay's: what the log kept of a request that was refused, which is refused again."""
        if self.over:
            return {"ok": False, "ended": True, "error": OVER}
        if self._record is None:
            return {"ok": False, "rejected": True, "error": NO_TURN}
        if self._turn_requests >= REQUESTS_PER_TURN or self._turn_rejected >= REJECTIONS_PER_TURN:
            return {"ok": False, "rejected": True, "error": TURN_LIMIT}
        self.counters["requests"] += 1
        self._turn_requests += 1
        # What the log keeps of a refused request: its op and the reason it was given, so that a replay refuses it
        # again with the reply it had. A refused request changed nothing, so its event list is not kept.
        logged, refusal = {"op": "malformed"}, None
        if marker is not None:
            logged = marker
            refusal = marker["error"] if type(marker.get("error")) is str else REFUSED
            if refusal == INTERNAL:
                self.counters["internal"] += 1
        else:
            try:
                if problem is not None:
                    raise Rejected(problem)
                if type(request) is not dict or type(request.get("op")) is not str or request["op"] not in OPS:
                    raise Rejected(f"a request is an object with \"op\", one of {list(OPS)}")
                logged = {"op": request["op"]}
                if request["op"] == "run":
                    _fields(request, ("events",))
                    doc = ev.validate(request["events"])
                    reply = self._run(doc)
                    logged = {"op": "run", "events": doc}
                else:
                    reply, logged = self._act(request)
            except Rejected as exc:
                refusal = str(exc)
            except Exception:                 # noqa: BLE001 - nothing of the environment's state may reach the reply
                self.counters["internal"] += 1
                refusal = INTERNAL
            if refusal is not None:
                logged = {"op": logged["op"], "refused": True, "error": refusal}
        if refusal is not None:
            self.counters["rejected"] += 1
            self._turn_rejected += 1
            reply = {"ok": False, "rejected": True, "error": refusal}
        self._record["requests"].append(logged)
        if not self.over and self.counters["requests"] >= self.max_requests:
            self._force_stop("request cap")
        if self.over:
            reply = {**reply, "ended": True, "end_reason": self.end_reason}
        if self.on_reply is not None:
            try:
                self.on_reply(self.turn, self._turn_requests, logged, reply)
            except Exception:                 # noqa: BLE001 - a listener never disturbs the episode
                pass
        return reply

    def _spent(self, result, reply):
        """Fill in the time of a charged request, and end the episode when the budget ran out."""
        reply.update(lab_time_s=float(result.cost_seconds), remaining_s=float(self.chain_env.tau))
        if result.terminated or result.truncated:
            self._finish(result, "budget" if result.truncated else "stop")
        return reply

    @contextmanager
    def _charging(self):
        """The wall clock of one charged request. With realism the environment lets the agent's latency pass after
        every charged action, once per JSON action. A turn of this interface may hold several requests and the
        agent thinks once, so the latency passes once per turn, after the turn's last charged request: inside
        this block the clock stands where the previous request of the turn left the lab. A refused request
        leaves the clock as it was. Put the request's result in the yielded dict under "result"."""
        ce = self.chain_env
        original = ce.wall_clock
        if self._settled is not None:
            ce.wall_clock = self._settled
        start, box = ce.wall_clock, {}
        try:
            yield box
        except BaseException:
            ce.wall_clock = original
            raise
        result = box["result"]
        if not (result.terminated or result.truncated) and getattr(ce, "_realism", None) is not None:
            self._settled = start + float(result.cost_seconds)

    def _step(self, action):
        """A trusted action through ``ChainCalibrationEnv.step``, which is never allowed to charge for an invalid
        one: the action is checked first, and the clocks are restored if the environment still refuses it."""
        ce = self.chain_env
        errors = ce.action_errors(action)
        if errors:
            raise Rejected("; ".join(str(e) for e in errors))
        with self._charging() as charged:
            before = (ce.tau, ce.total_time)
            result = ce.step(action)
            if result.info.get("invalid"):
                ce.tau, ce.total_time = before
                raise Rejected("; ".join(str(e) for e in result.info["invalid"]))
            charged["result"] = result
        return result

    def _act(self, request):
        op, ce = request["op"], self.chain_env
        if op == "state":
            _fields(request, ())
            return {"ok": True, "op": op, **self.state()}, {"op": op}
        if op == "stop":
            _fields(request, ())
            result = ce.step({"stop": True})
            self._finish(result, "stop")
            return {"ok": True, "op": op}, {"op": op}
        if op == "commit_frequency":
            _fields(request, ("qubit", "transition", "frequency_hz"))
            if type(request["qubit"]) is not str or request["qubit"] not in ce.qubit_labels():
                raise Rejected(f"commit_frequency: qubit must be one of {ce.qubit_labels()}")
            if type(request["transition"]) is not str or request["transition"] not in TRANSITIONS:
                raise Rejected(f"commit_frequency: transition must be one of {list(TRANSITIONS)}")
            logged = {"op": op, "qubit": request["qubit"], "transition": request["transition"],
                      "frequency_hz": _real(request["frequency_hz"], "frequency_hz")}
            result = self._step({"qubit": logged["qubit"], "commit_frequency": {
                "transition": logged["transition"], "frequency_hz": logged["frequency_hz"]}})
            reply = {"ok": True, "op": op, "committed": {logged["transition"]: logged["frequency_hz"]},
                     "qubit": logged["qubit"], "changed": bool(result.info.get("frequency_changed")),
                     "benchmarks_invalidated": list(result.info.get("benchmarks_invalidated", []))}
            return self._spent(result, reply), logged
        if type(request.get("coupler")) is not str or request["coupler"] not in ce.coupler_labels():
            raise Rejected(f"{op}: coupler must be one of {ce.coupler_labels()}")
        coupler = request["coupler"]
        if not ce.discovery.ready:
            raise Rejected("complete resonator, f01 and f12 discovery for all qubits before coupler requests")
        if op == "commit":
            _fields(request, ("coupler", "param", "value"))
            if type(request["param"]) is not str or request["param"] not in COMMITTABLE:
                raise Rejected(f"commit: param must be one of {list(COMMITTABLE)}")
            logged = {"op": op, "coupler": coupler, "param": request["param"], "value": _real(request["value"], "value")}
            result = self._step({"coupler": coupler, "commit": {"param": logged["param"], "value": logged["value"]}})
            reply = {"ok": True, "op": op, "coupler": coupler, "committed": dict(result.info.get("committed", {})),
                     "qubits_retuned": list(result.info.get("qubits_retuned", [])),
                     "benchmarks_invalidated": list(result.info.get("benchmarks_invalidated", []))}
            return self._spent(result, reply), logged
        _fields(request, ("coupler",))                    # benchmark
        logged = {"op": op, "coupler": coupler}
        index = ce.coupler_labels().index(coupler)
        if not ce.configs[index].is_complete():
            missing = [key for key in ("parking_current", "cz_pulse_frequency", "cz_pulse_amplitude", "cz_pulse_duration")
                       if getattr(ce.configs[index], key) is None]
            raise Rejected(f"benchmark needs a complete gate; commit {', '.join(missing)} first")
        result = self._step({"coupler": coupler, "benchmark": True})
        reply = {"ok": True, "op": op, "coupler": coupler}
        for key in ("F_hat", "F_sigma", "F_lcb", "fit_reliable", "reference_decay", "passed"):
            if key in result.info:
                reply[key] = result.info[key]
        return self._spent(result, reply), logged

    def _run(self, doc):
        ce = self.chain_env
        plan = planmod.build(doc, self.lab())
        with self._charging() as charged:
            reply = self._measure(plan, doc, charged)
        return self._spent(charged["result"], reply)

    def _measure(self, plan, doc, charged):
        """Run a plan and charge it. Sets ``charged["result"]`` and returns the reply without its time fields."""
        ce = self.chain_env
        late = {"ok": False, "error": NO_TIME}
        done = {"ok": True, "op": "run", "kind": plan.kind, "note": plan.receipt()}
        if plan.kind == "discovery":
            # On a copy, as ChainCalibrationEnv.step does: a request that does not fit the budget changes nothing.
            candidate = deepcopy(ce.discovery)
            values = executor.run_discovery(plan, candidate, {**self.lo, **doc["settings"]["lo_hz"]})
            if ce._would_exhaust(plan.seconds):
                charged["result"] = ce._timeout(plan.seconds)
                return late
            ce.discovery = candidate
        else:
            if ce._would_exhaust(plan.seconds):
                charged["result"] = ce._timeout(plan.seconds)
                return late
            index = ce.coupler_labels().index(plan.cell)
            theta = ce._theta(index)
            try:
                pops, cells = executor.populations(plan, theta, ce.configs[index].parking_current)
                values = executor.acquire(plan, pops, cells, theta, ce._rng, noise=ce.noise)
            except executor.Failed as exc:
                self.counters["failed"] += 1
                done, values = {"ok": False, "failed": True, "error": str(exc)}, None
        charged["result"] = ce._result(None, plan.seconds, {})
        self.lo.update(doc["settings"]["lo_hz"])         # every LO the request names, moved or not (plan._outputs)
        self._lo_start.difference_update(doc["settings"]["lo_hz"])
        if values is not None:
            done["bins"] = executor.bins_json(plan, values)
        return done


def was_refused(request) -> bool:
    """Whether a logged request is the mark of one that was refused when the episode ran."""
    return (type(request) is dict and type(request.get("op")) is str
            and (request.get("refused") is True or request["op"] == "malformed"))


def replay(env, turns, sink=None, on_reply=None) -> Session:
    """Run logged turns on a reset environment: the requests again, in order, and nothing else. ``on_reply``
    listens to the replies (``Session.on_reply``): the simulator is deterministic, so they are the episode's own.
    A request the log marks as refused is refused again with the reason on record; a log from before the reason
    was kept gives it one fixed sentence (``REFUSED``)."""
    session = Session(env, sink)
    session.on_reply = on_reply
    for record in turns:
        if session.over:
            break
        session.begin_turn()
        for request in record["requests"]:
            session.handle(request, marker=request if was_refused(request) else None)
        session.end_turn(record.get("sandbox", "ok"))
    return session
