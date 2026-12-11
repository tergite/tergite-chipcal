"""One episode of the schedule protocol on the trusted side: the same lab as the JSON interface, the same score,
and every request priced, refused or failed without leaving a trace it should not."""
import copy
import gzip
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from chipcal import tiers
from chipcal.schedule import events as ev
from chipcal.schedule import executor, node_events
from chipcal.schedule import plan as planmod
from chipcal.schedule import session as sessionmod
from chipcal.schedule.session import Session, replay
from chipcal.sim.realism import RealismProfile

from schedule_episodes import commit_gate, discover, found, node_request, scan_request, session, turn
from schedule_helpers import chip, frozen_seeds
from test_env import assert_no_hidden_values
from test_schedule_executor import S, node_actions

SEED = 3_000_000


def ready(seed=SEED, tier="2q1c", **overrides):
    """A session with every frequency committed."""
    current = session(tier, seed, **overrides)
    discover(current)
    return current


def mirror_of(seed=SEED, tier="2q1c"):
    """The JSON interface's environment on the same chip."""
    return chip(tier, seed, guardrails=False)._env


def lab_state(current):
    ce = current.chain_env
    return (ce.tau, ce.total_time, ce.wall_clock, json.dumps(ce._rng.bit_generator.state, sort_keys=True, default=int),
            json.dumps(ce.discovery.rng.bit_generator.state, sort_keys=True, default=int), dict(current.lo),
            copy.deepcopy(ce.discovery.committed), [k.as_dict() for k in ce.configs], current.turn)


# ---------------------------------------------------------------------------------------------------------------
# The same lab as the JSON interface.
@pytest.mark.parametrize("tier,seed", [("2q1c", s) for s in frozen_seeds("2q1c")] + [("3q2c", frozen_seeds("3q2c")[0]),
                                                                                    ("5q4c", frozen_seeds("5q4c")[0])])
def test_first_light_scans_match_the_json_interface(tier, seed):
    current, mirror, scans = session(tier, seed), mirror_of(seed, tier), []

    def check(reply, listing, result, lo_moves):
        qubit = listing.qubits[0]
        mine = listing.arrays(reply["bins"])[qubit]
        theirs = np.asarray(result.dataset.signal.values)
        assert np.array_equal(mine.real, theirs) and not mine.imag.any()
        assert reply["lab_time_s"] == pytest.approx(result.cost_seconds + planmod.LO_CHANGE_S*lo_moves, rel=1e-12)
        scans.append(listing.node)

    discover(current, mirror, check)
    assert len(scans) == 3*len(current.chain_env.qubit_labels())
    assert current.chain_env.discovery.committed == mirror.discovery.committed
    assert current.chain_env.discovery.evidence.keys() == mirror.discovery.evidence.keys()


def test_an_lo_has_moved_when_a_request_names_another_value_than_the_one_it_stood_at():
    """An LO takes the value a request names, and any other value than the one it stood at is a move, charged: one
    last digit is enough, because both values are in the request log. The one comparison that is not exact is the
    first. A drive LO starts at the design frequency, whose last digits depend on the machine that computed it; the
    state shows it and the code sends it back, so a request replayed on another machine names an LO a few
    microhertz from where it stands there. That is no move: nothing is charged, the reply is the same, and the LO
    takes the value of the request."""
    here, there, fresh = session(), session(), session()
    there.lo["drive:q0"] += 3e-6                                              # another machine's last digits
    assert there.lo["drive:q0"] != here.lo["drive:q0"] and here.lo["drive:q0"] != round(here.lo["drive:q0"])
    truth = here.chain_env.discovery._truth["q0"]
    _, _, readout = scan_request(here, "q0", "readout", round(float(truth["readout"])/1e6)*1e6 + 2e6)
    value = None
    for current in (here, there, fresh):
        assert turn(current, json.loads(ev.dumps(readout)))[0]["ok"]
        value = found(current.chain_env, "q0", "readout")
        assert turn(current, {"op": "commit_frequency", "qubit": "q0", "transition": "readout", "frequency_hz": value})[0]["ok"]
    _, listing, request = scan_request(here, "q0", "f01", round(float(truth["f01"])/1e6)*1e6 + 2e6)
    request["events"]["settings"]["lo_hz"]["drive:q0"] = here.lo["drive:q0"]   # the LO as the state shows it
    named = dict(request["events"]["settings"]["lo_hz"])
    mine, theirs = turn(here, request)[0], turn(there, json.loads(ev.dumps(request)))[0]
    assert mine["ok"] and "LO moved" not in mine["note"] and ev.dumps(theirs) == ev.dumps(mine)
    assert {output: there.lo[output] for output in named} == named
    assert there.chain_env.total_time == here.chain_env.total_time and there.state() == here.state()

    def with_drive_lo(hz):
        other = copy.deepcopy(request)
        other["events"]["settings"]["lo_hz"]["drive:q0"] = hz
        return other

    def is_a_move(reply):
        assert reply["ok"] and "1 LO moved" in reply["note"]
        assert reply["lab_time_s"] == pytest.approx(mine["lab_time_s"] + planmod.LO_CHANGE_S, rel=1e-12)

    # A first value the code chose itself is a move, however close: here the starting LO rounded to a tenth of a hertz.
    rounded = round(named["drive:q0"], 1)
    assert planmod.LO_START_HZ < abs(rounded - named["drive:q0"]) < 0.06
    is_a_move(turn(fresh, with_drive_lo(rounded))[0])
    assert fresh.lo["drive:q0"] == rounded
    # Once a request has named an LO it stands at a value the log holds, and the comparison is exact on every
    # machine: the same value again is no move, the next float is one.
    for current in (here, there):
        again = turn(current, json.loads(ev.dumps(request)))[0]
        assert again["ok"] and "LO moved" not in again["note"] and again["lab_time_s"] == mine["lab_time_s"]
        is_a_move(turn(current, with_drive_lo(math.nextafter(named["drive:q0"], math.inf)))[0])
    assert there.chain_env.total_time == here.chain_env.total_time and there.state() == here.state()


def test_the_largest_first_light_scan_is_accepted_and_answered_promptly():
    """1001 frequencies at five drive amplitudes: 25 000 events. The node answers in milliseconds; the event list
    must not take minutes (planning it once looked at every event for every point)."""
    import time
    current, mirror = session(), mirror_of()
    ce = current.chain_env
    qubit = ce.qubit_labels()[0]
    centre = round(float(ce.discovery._truth[qubit]["readout"])/1e6)*1e6 + 2e6
    action, listing, request = scan_request(current, qubit, "readout", centre)
    assert turn(current, request)[0]["ok"]
    value = found(ce, qubit, "readout")
    assert turn(current, {"op": "commit_frequency", "qubit": qubit, "transition": "readout", "frequency_hz": value})[0]["ok"]
    for name, hz in listing.doc["settings"]["lo_hz"].items():
        channel = mirror.discovery.feedline[qubit] if name.startswith("readout:") else name
        if mirror.discovery.lo[channel] != hz:
            mirror.step({"configure_lo": {"channel": channel, "frequency_hz": hz}})
    mirror.step(action)
    mirror.step({"qubit": qubit, "commit_frequency": {"transition": "readout", "frequency_hz": value}})
    centre = round(float(ce.discovery._truth[qubit]["f01"])/1e6)*1e6 + 2e6
    action, listing, request = scan_request(current, qubit, "f01", centre, span=4e8, count=1001, shots=512)
    line = ev.dumps(request)
    current.begin_turn()
    start = time.perf_counter()
    reply = json.loads(current.handle_line(line))
    taken = time.perf_counter() - start
    current.end_turn()
    assert reply["ok"] and len(reply["bins"][0]) == 5005
    assert taken < 20, f"{taken:.1f} s for the largest first-light scan"
    for name, hz in listing.doc["settings"]["lo_hz"].items():
        if not name.startswith("readout:") and mirror.discovery.lo[name] != hz:
            mirror.step({"configure_lo": {"channel": name, "frequency_hz": hz}})
    result = mirror.step(action)                                              # and it is the node's scan
    assert not result.info.get("invalid")
    assert np.array_equal(listing.arrays(reply["bins"])[qubit].real, np.asarray(result.dataset.signal.values))


def test_cell_requests_match_the_json_interface_shot_for_shot():
    """After the same history a node and its event list return the same IQ data: the same populations, the same
    random numbers in the same order, the same lab time."""
    current, mirror = session(), mirror_of()
    discover(current, mirror)
    commit_gate(current, mirror=mirror)
    ce = current.chain_env
    # The two labs differ only by the LO moves the JSON interface does not model on a shared feedline.
    mirror.tau, mirror.total_time, mirror.wall_clock = ce.tau, ce.total_time, ce.wall_clock
    k = ce.configs[0]
    control, target = current.lab().couplers["c0"]
    checked = set()
    for action in node_actions(ce._theta(0), k):
        if action["node"] == "qubit_t1":
            action = {**action, "sweeps": {"delays": [0.0, 1e-5, 2e-5, 4e-5]}}       # delays that fit the node's shot
        listing, request = node_request(current, action)
        lo_moves = sum(current.lo[name] != hz for name, hz in listing.doc["settings"]["lo_hz"].items())
        reply = turn(current, request)[0]
        assert reply["ok"], reply
        result = mirror.step({**action, "coupler": "c0"})
        assert not result.info.get("invalid"), result.info
        mine = listing.arrays(reply["bins"])
        for qubit in (control, target):
            theirs = np.asarray(result.dataset[f"iq_{qubit}"].values)
            assert np.array_equal(mine[qubit].real, theirs[..., 0]) and np.array_equal(mine[qubit].imag, theirs[..., 1]), action["node"]
        assert ce._rng.bit_generator.state == mirror._rng.bit_generator.state, action["node"]
        if action["node"] in ("qubit_ramsey", "readout_calibration"):
            assert reply["lab_time_s"] > result.cost_seconds          # the node charges less than its schedule takes
        else:
            assert reply["lab_time_s"] == pytest.approx(result.cost_seconds + planmod.LO_CHANGE_S*lo_moves, rel=1e-12)
        mirror.tau, mirror.total_time, mirror.wall_clock = ce.tau, ce.total_time, ce.wall_clock
        checked.add(action["node"])
    assert checked == set(node_events.CELL_NODES)


def test_the_score_is_the_json_interfaces_score_of_the_same_commits():
    current, mirror_env = session(), chip("2q1c", SEED, guardrails=False)
    mirror = mirror_env._env
    discover(current, mirror)
    ce = current.chain_env
    mirror.tau, mirror.total_time, mirror.wall_clock = ce.tau, ce.total_time, ce.wall_clock
    commit_gate(current, mirror=mirror)
    listing, request = node_request(current, {"node": "cz_chevron", "sweeps": {"cz_pulse_frequencies": [4.1e8, 2e7, 5],
                                                                              "cz_pulse_durations": [8e-8, 1.2e-7]}, "shots": S})
    assert turn(current, request)[0]["ok"]
    assert not mirror.step({"coupler": "c0", "node": "cz_chevron", "sweeps": {"cz_pulse_frequencies": [4.1e8, 2e7, 5],
                                                                             "cz_pulse_durations": [8e-8, 1.2e-7]}, "shots": S}).info.get("invalid")
    reply = turn(current, {"op": "stop"})[0]
    assert reply["ok"] and reply["ended"] and current.terminated and not current.truncated
    mirror.step({"stop": True})
    mine, theirs = current.score(), mirror_env.score()
    for key in ("score", "final_rb_fidelity_per_coupler", "final_rb_details", "min_true_fidelity", "success", "lab_time_s",
                "discovery_fraction", "metric_revision", "f_star"):
        assert mine[key] == theirs[key], key
    # ... which is chipcal.scoring's final RB of the committed values on its own random stream.
    from chipcal.scoring import episode_score, final_rb_fidelity
    again = final_rb_fidelity(ce._theta(0), ce.configs[0], np.random.default_rng([SEED, 991, 0]))[0]
    assert mine["score"] == episode_score([again])
    assert mine["interface"] == "schedule" and mine["end_reason"] == "stop"
    assert mine["n_protocol_requests"] == current.counters["requests"] and mine["n_rejected_requests"] == 0
    assert mine["n_turns"] == current.turn


# ---------------------------------------------------------------------------------------------------------------
# Determinism and replay.
def _episode(current, replies):
    """A short episode: discovery, a gate, measurements, refused requests, a benchmark, a stop."""
    def go(*requests, sandbox="ok"):
        replies.extend(ev.dumps(reply) for reply in turn(current, *requests, sandbox=sandbox))

    go({"op": "state"})
    go({"op": "benchmark", "coupler": "c0"})                                   # refused: discovery first
    discover(current)
    go({"op": "commit", "coupler": "c0", "param": "parking_current", "value": 1e-4},
       {"op": "commit", "coupler": "c0", "param": "cz_pulse_frequency", "value": 4.1e8},
       {"op": "commit", "coupler": "c0", "param": "cz_pulse_amplitude", "value": 7.0},     # refused: out of range
       {"op": "commit", "coupler": "c0", "param": "cz_pulse_amplitude", "value": 0.21},
       {"op": "commit", "coupler": "c0", "param": "cz_pulse_duration", "value": 1.2e-7})
    ce = current.chain_env
    actions = node_actions(ce._theta(0), ce.configs[0])
    requests = [node_request(current, action)[1] for action in (actions[0], actions[3], actions[7])]
    broken = copy.deepcopy(requests[0])
    broken["events"]["events"][0]["duration_ns"] = 10                          # refused: a 10 ns reset
    go(requests[0], broken, {"op": "run"}, "nonsense", requests[1])
    go(sandbox="timeout")
    go(requests[2], {"op": "benchmark", "coupler": "c0"}, {"op": "state"})
    go({"op": "stop"}, {"op": "state"})


def test_the_same_requests_give_the_same_bytes_and_replay_gives_the_same_episode():
    first, second = session(), session()
    one, two = [], []
    _episode(first, one)
    _episode(second, two)
    assert one == two and first.over
    assert ev.dumps(first.log) == ev.dumps(second.log)
    log = json.loads(json.dumps(first.log))                                   # the log is plain JSON
    again = replay(chip("2q1c", SEED, guardrails=False), log)
    assert again.score() == first.score()
    assert ev.dumps(again.log) == ev.dumps(first.log)
    assert again.state() == first.state()
    assert first.counters["rejected"] == 5 and first.counters["sandbox_failures"] == 1 and first.counters["internal"] == 0
    # A refused request keeps no event list in the log; a run request keeps exactly what was executed.
    kept = [r for record in first.log for r in record["requests"]]
    assert sum(r.get("refused", False) or r["op"] == "malformed" for r in kept) == 5
    assert all("events" in r for r in kept if r["op"] == "run" and not r.get("refused"))


def _hear(into):
    return lambda turn_number, k, logged, reply: into.append((turn_number, k, ev.dumps(logged), ev.dumps(reply)))


def test_a_replay_answers_as_the_lab_did_refusals_included(tmp_path):
    """The log keeps the reason of every refusal, so a replay gives every reply of the episode again, and
    chipcal.schedule.runner.keep_replies writes the files a listener wrote while the episode ran."""
    from chipcal.schedule import runner
    first, live, kept = session(), [], []
    keeper = runner.reply_keeper(tmp_path / "live", kept.append)

    def listener(*told):
        _hear(live)(*told)
        keeper(*told)
    first.on_reply = listener
    (tmp_path / "live").mkdir()
    _episode(first, [])
    log, replayed = json.loads(json.dumps(first.log)), []
    again = replay(chip("2q1c", SEED, guardrails=False), log, on_reply=_hear(replayed))
    assert replayed == live and again.counters == first.counters
    reasons = [json.loads(reply)["error"] for _, _, _, reply in live if json.loads(reply).get("rejected")]
    marks = [r for record in log for r in record["requests"] if r.get("refused")]
    assert [mark["op"] for mark in marks] == ["benchmark", "commit", "run", "run", "malformed"]
    assert [mark["error"] for mark in marks] == reasons and all(set(mark) == {"op", "refused", "error"} for mark in marks)
    assert "discovery" in reasons[0] and "200" in reasons[2] and reasons[3] == "run: missing key 'events'; it takes ['events']"
    # The files of the replay are the files of the episode.
    assert runner.keep_replies("2q1c", SEED, log, tmp_path / "again") == first.score()
    lines = gzip.open(tmp_path / "again" / "replies.jsonl.gz", "rt").read().splitlines()
    assert lines == [ev.dumps(record) for record in kept] and len(lines) == first.counters["requests"]
    names = sorted(path.name for path in (tmp_path / "live" / "measurements").iterdir())
    assert names == sorted(path.name for path in (tmp_path / "again" / "measurements").iterdir()) and len(names) == 9
    for name in names:
        assert (tmp_path / "again" / "measurements" / name).read_bytes() == (tmp_path / "live" / "measurements" / name).read_bytes()


def test_a_log_without_reasons_replays_to_the_same_episode():
    """A log written before the reason was kept marks a refused request by its op alone. It replays to the same
    score, counters, state and log; the replies of its refused requests say that the reason is not on record."""
    first = session()
    _episode(first, [])
    old = json.loads(json.dumps(first.log))
    for record in old:
        record["requests"] = [request if not request.get("refused") else {"op": "malformed"} if request["op"] == "malformed"
                              else {"op": request["op"], "refused": True} for request in record["requests"]]
    assert ev.dumps(old) != ev.dumps(first.log)
    heard = []
    again = replay(chip("2q1c", SEED, guardrails=False), json.loads(json.dumps(old)),
                   on_reply=lambda turn_number, k, logged, reply: heard.append(reply))
    assert again.score() == first.score() and again.counters == first.counters and again.state() == first.state()
    assert ev.dumps(again.log) == ev.dumps(old)
    refused = [reply for reply in heard if reply.get("rejected")]
    assert refused == [{"ok": False, "rejected": True, "error": sessionmod.REFUSED}]*5


def test_an_error_inside_the_environment_is_refused_and_replayed_as_one(monkeypatch):
    """Nothing of an unexpected error reaches the reply or the log; the replay counts it again."""
    current = session()
    request = scan_request(current, "q0", "readout", 6.6e9)[2]

    def broken(*args, **kwargs):
        raise RuntimeError("a path, a seed, a hidden value")
    with monkeypatch.context() as patched:
        patched.setattr(planmod, "build", broken)
        (lost,) = turn(current, request)
    (fine,) = turn(current, request)
    assert lost == {"ok": False, "rejected": True, "error": sessionmod.INTERNAL} and fine["ok"]
    assert current.log[0]["requests"] == [{"op": "run", "refused": True, "error": sessionmod.INTERNAL}]
    assert current.counters["internal"] == 1 and current.counters["rejected"] == 1
    heard = []
    again = replay(chip("2q1c", SEED, guardrails=False), json.loads(json.dumps(current.log)),
                   on_reply=lambda turn_number, k, logged, reply: heard.append(ev.dumps(reply)))
    assert heard == [ev.dumps(lost), ev.dumps(fine)] and again.counters == current.counters
    assert ev.dumps(again.log) == ev.dumps(current.log)


def test_nothing_in_a_reply_or_the_log_depends_on_the_clock_or_the_process():
    current, replies = session(), []
    _episode(current, replies)
    text = "\n".join(replies) + ev.dumps(current.log)
    for word in ("pid", "uuid", "timestamp", "hostname", "Traceback", "0x", "/home", "site-packages"):
        assert word not in text, word


def test_replies_do_not_depend_on_the_worker_count(monkeypatch):
    from chipcal.envs import multimode_nodes
    serial, pooled = [], []
    _episode(session(), serial)
    monkeypatch.setenv("CHIPCAL_SIM_WORKERS", "2")
    try:
        _episode(session(), pooled)
    finally:
        multimode_nodes._close_pool()
        multimode_nodes._POOL = None
    assert serial == pooled


def test_a_refused_request_changes_nothing():
    current = ready()
    commit_gate(current)
    ce = current.chain_env
    listing, good = node_request(current, node_actions(ce._theta(0), ce.configs[0])[0])
    short = copy.deepcopy(good)
    short["events"]["events"][0]["duration_ns"] = 10
    detuned = copy.deepcopy(good)
    detuned["events"]["clocks_hz"]["q0.01"] += 5e6
    huge = copy.deepcopy(good)
    huge["events"]["repetitions"] = 10**9
    refused = [short, detuned, huge, {"op": "run"}, {"op": "run", "events": []}, {"op": "fly"}, [], "x", None, 3.5,
               {"op": "commit", "coupler": "c0", "param": "cz_pulse_amplitude", "value": 7.0},
               {"op": "commit", "coupler": "c9", "param": "cz_pulse_amplitude", "value": 0.2},
               {"op": "commit", "coupler": "c0", "param": "f01", "value": 4e9},
               {"op": "commit", "coupler": "c0", "param": "cz_pulse_amplitude", "value": float("nan")},
               {"op": "commit_frequency", "qubit": "q0", "transition": "f01", "frequency_hz": 4.2e9},   # no evidence there
               {"op": "commit_frequency", "qubit": "q0", "transition": "f02", "frequency_hz": 4.2e9},
               {"op": "benchmark", "coupler": ["c0"]}, {"op": "stop", "now": True}, {"op": "state", "verbose": 1}]
    before = lab_state(current)
    for start in range(0, len(refused), 8):
        for reply in turn(current, *refused[start:start + 8]):
            assert reply == {"ok": False, "rejected": True, "error": reply["error"]} and reply["error"]
            assert "lab_time_s" not in reply
    after = lab_state(current)
    assert before[:-1] == after[:-1] and not current.over
    assert current.counters["rejected"] == len(refused) and current.counters["internal"] == 0
    # ... and the next measurement is the one that would have been made without them.
    untouched = ready()
    commit_gate(untouched)
    assert ev.dumps(turn(current, good)[0]) == ev.dumps(turn(untouched, good)[0])


def test_a_failed_measurement_is_charged_in_full_and_draws_nothing(monkeypatch):
    current = ready()
    commit_gate(current)
    ce = current.chain_env
    listing, request = node_request(current, node_actions(ce._theta(0), ce.configs[0])[0])
    price = planmod.build(listing.doc, current.lab()).seconds

    def collide(cell, qubit):
        raise ValueError("readout resonator collision requires an explicit resonator mode at 6.512345 GHz")
    monkeypatch.setattr(executor, "_iq_centers", collide)
    before = lab_state(current)
    reply = turn(current, request)[0]
    after = lab_state(current)
    assert reply == {"ok": False, "failed": True, "error": executor.FAILED, "lab_time_s": price, "remaining_s": ce.tau}
    assert after[0] == pytest.approx(before[0] - price) and before[3:5] == after[3:5]
    assert current.counters["failed"] == 1 and current.counters["rejected"] == 0


# ---------------------------------------------------------------------------------------------------------------
# No hidden state leaves.
def test_no_byte_that_crosses_the_boundary_holds_a_hidden_value():
    current, replies = session(), []
    chain = current.chain_env.chain
    _episode(current, replies)
    for text in replies:
        assert_no_hidden_values(text, chain)
    assert_no_hidden_values(ev.dumps(current.log), chain)
    assert_no_hidden_values(ev.dumps(current.state()), chain)


def test_the_first_state_holds_what_the_reset_observation_holds():
    env = chip("2q1c", SEED, guardrails=False)
    observation = env.reset(seed=SEED, chain=tiers.sample("2q1c", SEED).chain)
    state = Session(env).state()
    assert_no_hidden_values(ev.dumps(state), env._env.chain)
    shown = observation.context["discovery"]
    assert state["design_frequencies_hz"] == shown["design_frequencies_hz"]
    assert state["committed_frequencies_hz"] == {q: {} for q in state["qubits"]}
    assert state["committed"] == {"c0": {key: None for key in state["committed"]["c0"]}}
    # No frequency the client could start from is closer to the truth than the design values every agent sees.
    numbers = {value for value in _numbers(state) if 1e9 < abs(value) < 2e10}
    public = {v for q in shown["design_frequencies_hz"].values() for v in q.values()} | set(shown["lo_frequencies_hz"].values()) \
        | {planmod.FLUX_LO_HZ}
    assert numbers <= public


def _numbers(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from _numbers(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _numbers(item)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield float(value)


def test_a_refusal_describes_the_request_and_not_the_chip():
    current = ready()
    commit_gate(current)
    ce = current.chain_env
    chain = ce.chain
    truth = [value for found in ce.discovery._truth.values() for value in found.values()]
    listing, good = node_request(current, node_actions(ce._theta(0), ce.configs[0])[0])
    rng = random.Random(4)
    messages = []
    for _ in range(60):
        request = copy.deepcopy(good)
        _damage(request["events"], rng)
        messages += [reply["error"] for reply in turn(current, request) if not reply["ok"]]
    for qubit, transition, center in (("q0", "readout", 8.9e9), ("q0", "f01", 2.1e9), ("q1", "f12", 4.4e9)):
        action, listing, request = scan_request(current, qubit, transition, center, span=4e8, count=11)
        request["events"]["settings"]["lo_hz"][f"drive:{qubit}"] = 3.0e9
        messages += [reply["error"] for reply in turn(current, request) if not reply["ok"]]
    assert len(messages) > 30
    for message in messages:
        assert_no_hidden_values(message, chain)
        shown = [float(x) for x in __import__("re").findall(r"\d+\.?\d*(?:e[-+]?\d+)?", message)]
        assert not any(abs(x - value) < 1e3 for x in shown for value in truth), message


def _damage(doc, rng):
    """Change one thing in a valid event list, usually into something the lab refuses."""
    events = doc["events"]
    choice = rng.randrange(12)
    event = rng.choice(events)
    if choice == 0:
        event["t"] = rng.randrange(0, doc["duration_ns"])
    elif choice == 1 and "duration_ns" in event:
        event["duration_ns"] = rng.choice([1, 7, 20, 123, 4000])
    elif choice == 2 and "gain" in event:
        event["gain"] = rng.uniform(-2, 2)
    elif choice == 3 and "clock" in event:
        event["clock"] = rng.choice(["q0.01", "q1.01", "q0.12", "q0.ro", "c0.cz", "c1.cz", "q5.01"])
    elif choice == 4 and "port" in event:
        event["port"] = rng.choice(["q0:mw", "q1:mw", "q0:res", "q1:res", "c0:fl", "c1:fl", "q9:res"])
    elif choice == 5:
        doc["clocks_hz"][rng.choice(sorted(doc["clocks_hz"]))] *= rng.uniform(0.9, 1.1)
    elif choice == 6:
        doc["settings"]["lo_hz"][rng.choice(sorted(doc["settings"]["lo_hz"]))] = rng.uniform(1e9, 1e10)
    elif choice == 7:
        events.remove(event)
    elif choice == 8:
        events.append(dict(event, t=rng.randrange(0, doc["duration_ns"])))
    elif choice == 9:
        doc["repetitions"] = rng.choice([1, 2, 15, 5000, 9000])
    elif choice == 10:
        doc["settings"]["dc_a"] = {rng.choice(["c0", "c1"]): [rng.uniform(-4e-3, 4e-3) for _ in range(rng.randrange(1, 4))]}
    else:
        doc["experiment"] = rng.choice(["discovery", "spectroscopy", "relaxation", "gates"])


# ---------------------------------------------------------------------------------------------------------------
# Episode ends, turns and limits.
def test_a_stop_ends_in_a_score_and_nothing_follows():
    current = ready()
    reply = turn(current, {"op": "stop"}, {"op": "state"}, {"op": "commit", "coupler": "c0", "param": "parking_current", "value": 0.0})
    assert reply[0] == {"ok": True, "op": "stop", "ended": True, "end_reason": "stop"}
    assert reply[1] == reply[2] == {"ok": False, "ended": True, "error": sessionmod.OVER}
    assert current.terminated and not current.truncated
    assert current.score()["score"] == 0.0                   # no gate was committed
    assert current.log[-1]["end"] == "stop"


def test_the_turn_cap_forces_a_scored_stop():
    current = session(max_turns=5)
    for _ in range(4):
        turn(current, {"op": "state"})
        assert not current.over
    turn(current)                                            # a turn without a request is a turn
    assert current.terminated and not current.truncated and current.end_reason == "turn cap"
    score = current.score()
    assert score["score"] == 0.0 and score["n_turns"] == 5 and score["end_reason"] == "turn cap"
    assert turn(current, {"op": "state"})[0]["ended"]


def test_the_budget_ends_the_episode_as_truncated():
    current = session(budget_seconds=40.0)
    ce = current.chain_env
    center = round(float(ce.discovery._truth["q0"]["readout"])/1e6)*1e6
    first = turn(current, scan_request(current, "q0", "readout", center, shots=4096)[2])[0]
    assert first["ok"] and not current.over
    replies = turn(current, *[scan_request(current, "q0", "readout", center, shots=8192)[2]]*8)
    assert current.truncated and not current.terminated and current.end_reason == "budget"
    late = next(r for r in replies if not r["ok"])
    assert late["error"] == sessionmod.NO_TIME and late["ended"] and late["remaining_s"] == 0.0
    assert replies[-1] == {"ok": False, "ended": True, "error": sessionmod.OVER}
    assert current.score()["score"] == 0.0 and current.score()["end_reason"] == "budget"


def test_requests_are_counted_and_capped_apart_from_turns():
    assert session(max_turns=3).max_requests == sessionmod.REQUESTS_PER_TURN_CAP*3
    current = session()
    replies = turn(current, *[{"op": "state"}]*(sessionmod.REQUESTS_PER_TURN + 5))
    assert sum(r["ok"] for r in replies) == sessionmod.REQUESTS_PER_TURN
    assert all(r == {"ok": False, "rejected": True, "error": sessionmod.TURN_LIMIT} for r in replies[sessionmod.REQUESTS_PER_TURN:])
    assert current.counters["requests"] == sessionmod.REQUESTS_PER_TURN and current.counters["rejected"] == 0
    # Refused requests are limited more tightly, so a loop of bad requests ends early.
    replies = turn(current, *[{"op": "fly"}]*(sessionmod.REJECTIONS_PER_TURN + 5))
    assert [r["error"] for r in replies].count(sessionmod.TURN_LIMIT) == 5
    assert current.counters["rejected"] == sessionmod.REJECTIONS_PER_TURN and current.turn == 2 and not current.over
    # The episode's request cap is separate from the turn cap, and also ends in a scored stop.
    small = session(max_turns=3)
    small.max_requests = 6
    replies = turn(small, *[{"op": "state"}]*8)
    assert replies[5]["ended"] and replies[5]["end_reason"] == "request cap" and replies[5]["ok"]
    assert small.terminated and small.turn == 1 and small.score()["end_reason"] == "request cap"
    assert small.score()["n_protocol_requests"] == 6


def test_a_request_outside_a_turn_is_refused_and_a_lost_sandbox_is_scored():
    current = ready()
    assert current.handle({"op": "state"}) == {"ok": False, "rejected": True, "error": sessionmod.NO_TURN}
    assert current.counters["requests"] == 12            # the scans and commits of discovery, and not this one
    turn(current, sandbox="crashed")
    turn(current, sandbox="timeout")
    assert not current.over and current.counters["sandbox_failures"] == 2
    turn(current, sandbox="lost")
    assert current.terminated and current.end_reason == "sandbox lost"
    score = current.score()
    assert score["n_sandbox_failures"] == 3 and score["score"] == 0.0 and score["discovery_fraction"] == 1.0
    with pytest.raises(RuntimeError):
        session().score()


def test_the_agents_latency_passes_once_per_turn():
    seed, latency = SEED, 40.0
    profile = RealismProfile(turn_latency_s=latency)

    def build():
        env = tiers.make_env("2q1c", guardrails=False)
        env.reset(seed=seed, chain=tiers.sample("2q1c", seed, realism=profile).chain)
        return Session(env)

    together, apart = build(), build()
    assert together.chain_env._realism.turn_latency_s == latency
    ce = together.chain_env
    center = round(float(ce.discovery._truth["q0"]["readout"])/1e6)*1e6
    requests = [scan_request(together, "q0", "readout", center, shots=256)[2]]*3
    refused = {"op": "fly"}
    replies = turn(together, requests[0], refused, requests[1], refused, requests[2], refused)
    spent = sum(r["lab_time_s"] for r in replies if r["ok"])
    assert ce.wall_clock == pytest.approx(spent + latency, rel=1e-12)
    for request in requests:
        turn(apart, request)
    assert apart.chain_env.wall_clock == pytest.approx(spent + 3*latency, rel=1e-12)
    assert apart.chain_env.total_time == pytest.approx(ce.total_time, rel=1e-12)


# ---------------------------------------------------------------------------------------------------------------
# Fuzz: nothing a request holds can raise inside the trusted side.
def test_random_requests_are_answered_never_raised():
    current = ready(max_turns=10_000)
    commit_gate(current)
    current.max_requests = 10**9
    ce = current.chain_env
    actions = node_actions(ce._theta(0), ce.configs[0])
    scans = [scan_request(current, q, t, round(float(ce.discovery._truth[q][t])/1e6)*1e6, count=21)[2]
             for q in ("q0", "q1") for t in ("readout", "f01", "f12")]
    seeds = [node_request(current, action)[1] for action in actions] + scans
    rng = random.Random(11)
    outcomes = {"ok": 0, "rejected": 0, "failed": 0}
    for number in range(400):
        request = copy.deepcopy(rng.choice(seeds))
        for _ in range(rng.choice([0, 1, 1, 2, 3])):
            _damage(request["events"], rng)
        if number % 7 == 0:
            request = _garble(request, rng)
        line = ev.dumps(request) if number % 3 else json.dumps(request)
        current.begin_turn()
        reply = json.loads(current.handle_line(line))
        current.end_turn()
        assert set(reply) >= {"ok"} and (reply["ok"] or reply["error"]), reply
        outcomes["ok" if reply["ok"] else "failed" if reply.get("failed") else "rejected"] += 1
        if current.over:
            break
    assert current.counters["internal"] == 0
    assert outcomes["ok"] > 60 and outcomes["rejected"] > 100, outcomes


def _garble(value, rng, depth=0):
    """A structurally broken copy: wrong types, missing and extra keys, absurd numbers."""
    junk = [None, True, -1, 10**30, 1e308, "", "x"*50, [], {}, [[]], {"op": "run"}, 0.1]
    if isinstance(value, dict):
        out = {key: (_garble(item, rng, depth + 1) if rng.random() < 0.3 else item) for key, item in value.items()}
        if out and rng.random() < 0.2:
            out.pop(rng.choice(sorted(out)))
        if rng.random() < 0.1:
            out["extra"] = rng.choice(junk)
        return out
    if isinstance(value, list) and value:
        out = [(_garble(item, rng, depth + 1) if rng.random() < 0.05 else item) for item in value[:200]]
        return out if rng.random() < 0.9 else rng.choice(junk)
    return rng.choice(junk) if rng.random() < 0.5 else value


def test_garbage_lines_are_refused_with_a_message():
    current = session()
    lines = ["", "{", "[1,2", "nul", '{"op":"state"}{"op":"state"}', '{"op":"state","op":"stop"}', '{"op":NaN}', "[" * 100_000,
             '{"op":"run","events":' + "9" * 400 + "}", b"\xff\xfe", '"' + "a" * 5_000_000 + '"', '{"op":"run","events":{"schema":Infinity}}']
    current.begin_turn()
    for line in lines:
        reply = json.loads(current.handle_line(line))
        assert reply["ok"] is False and reply["rejected"] and reply["error"], line[:40]
    current.end_turn()
    assert current.counters == {"requests": len(lines), "rejected": len(lines), "failed": 0, "sandbox_failures": 0, "internal": 0}
    for request, line in zip(current.log[0]["requests"], lines):
        assert set(request) == {"op", "refused", "error"} and request["op"] in ("malformed", "run"), line[:40]
        assert request["refused"] is True and request["error"] and len(request["error"]) < 400, line[:40]


def test_the_trusted_package_imports_no_instrument_stack():
    """The environment's side never imports qblox-scheduler, QCoDeS or Qblox code: it only reads JSON. The client
    directory is the one place that does, and it is not a package of the environment."""
    import ast
    source = Path(ev.__file__).parents[1]
    banned = ("qblox_scheduler", "qblox_applications", "quantify_scheduler", "quantify_core", "qblox_instruments", "qcodes")
    modules = []
    for path in source.rglob("*.py"):
        parts = path.relative_to(source).parts
        if "client" in parts:
            assert not (path.parent / "__init__.py").exists()
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not [name for name in names if name.split(".")[0] in banned], f"{path} imports {names}"
        if parts[0] == "schedule" and path.name != "__init__.py":
            modules.append("chipcal.schedule." + path.stem)
    assert {"chipcal.schedule.session", "chipcal.schedule.executor", "chipcal.schedule.node_events"} <= set(modules)
    code = (f"import sys, {', '.join(sorted(modules))}\n"
            f"bad = [m for m in sys.modules if m.split('.')[0] in {banned!r}]\n"
            "assert not bad, bad\n")
    subprocess.run([sys.executable, "-c", code], check=True)
