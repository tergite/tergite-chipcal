"""The reference policy of the schedule protocol (``schedule_reference.py``) against the scripted baseline.

The policy is the scripted routine unchanged, standing on protocol requests alone. The quick tests check the two
things it adds to that routine: everything it does reaches the lab as request lines, and its own readout
calibration turns the I/Q it gets back into the counts the analysis reads. The slow test is the acceptance test
of the protocol: on ten frozen 2q1c chips the policy calibrates about as many as the scripted baseline does
through the JSON interface.

The two are not expected to agree chip by chip. Both decide on counts made the same way, but the two episodes draw
different random numbers, and one different decision changes the rest of an episode.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

from chipcal import tiers
from chipcal.baselines.discovery import ScriptedDiscovery
from chipcal.baselines.scripted import ScriptedChainAgent
from chipcal.schedule import events as ev
from chipcal.schedule import executor
from chipcal.schedule import plan as planmod
from chipcal.schedule.session import OPS
from chipcal.sim import readout

from schedule_episodes import discover, session
from schedule_helpers import frozen_seeds
from schedule_reference import ProtocolLab, lines, run_reference
from test_env import assert_no_hidden_values

SEED = 3_000_000
SHOTS = 4096
CHIPS = 10
ABOUT = 2                # "about as many": the policy may calibrate this many chips of the ten fewer


def recording(current):
    """(exchange, seen): the policy's only way to the lab, and every request and reply that went through it."""
    seen, inner = [], lines(current)

    def exchange(*requests):
        replies = inner(*requests)
        seen.extend(zip(requests, replies))
        return replies
    return exchange, seen


def test_the_reference_policy_finds_every_frequency_through_request_lines():
    current = session("2q1c", SEED)
    ce = current.chain_env
    exchange, seen = recording(current)
    lab = ProtocolLab(exchange, json.loads(ev.dumps(current.state())))
    ScriptedDiscovery(lab.step).run(lab.observation)
    assert ce.discovery.ready
    # What it sent: event lists, frequency commits and questions about the public state. Each a plain JSON object.
    assert {request["op"] for request, _ in seen} == {"run", "commit_frequency", "state"}
    assert all(request["op"] in OPS and ev.loads(ev.dumps(request)) == request for request, _ in seen)
    runs = [request["events"] for request, reply in seen if request["op"] == "run" and reply["ok"]]
    assert runs and all(doc["experiment"] == "discovery" and ev.validate(doc) == doc for doc in runs)
    # What it found is the chip's, to the resolution of its scans.
    for qubit, truth in ce.discovery._truth.items():
        for transition, hz in ce.discovery.committed[qubit].items():
            assert abs(hz - truth[transition]) < 2e6, (qubit, transition)
    # And nothing that came back holds a hidden value: the policy had only what a model would have.
    assert_no_hidden_values(ev.dumps([reply for _, reply in seen]), ce.chain)


def one_t1(shot_cap=None):
    """A T1 measurement through the policy: the dataset it hands to the scripted analysis, the event lists it
    sent, the populations the lab simulated for them ({qubit: (state, delay)}) and the session."""
    current = session("2q1c", SEED)
    ce = current.chain_env
    discover(current)
    exchange, seen = recording(current)
    lab = ProtocolLab(exchange, json.loads(ev.dumps(current.state())))
    if shot_cap is not None:
        lab.shot_cap = shot_cap
    out = lab.step({"coupler": "c0", "node": "qubit_t1", "sweeps": {"delays": [0.0, 2e-5, 5e-5, 8e-5]}, "shots": SHOTS})
    assert not out.info.get("invalid"), out.info
    sent = [request["events"] for request, reply in seen if request["op"] == "run"]
    assert len(sent) == 2 and ce.configs[0].parking_current is None        # its calibration first; nothing is parked yet
    plan = planmod.build(sent[-1], current.lab())
    simulated, _ = executor.populations(plan, ce._theta(0), ce.configs[0].parking_current)
    populations = {}
    for role, qubit in enumerate(current.lab().couplers["c0"]):
        populations[qubit] = np.array([simulated[0, item.shot, role] for item in sorted(
            (b for b in plan.bins if b.role == role), key=lambda b: b.index)]).T
        assert populations[qubit].shape == (3, 4)
        assert populations[qubit][1, 0] > 0.9 and populations[qubit][1, 3] < populations[qubit][1, 0] - 0.1     # it decays
    return lab.last_raw_result.dataset, sent, populations, current


def modes(doc):
    return {event["bin_mode"] for event in doc["events"] if event["op"] == "acquire"}


def test_its_own_readout_calibration_makes_the_counts_a_node_makes():
    """Single shots, each counted for the nearest of the three pointer positions the policy measured itself: the
    dataset it hands to the scripted analysis holds a node's counts, readout errors included, within shot noise."""
    dataset, sent, populations, current = one_t1()
    assert [modes(doc) for doc in sent] == [{"append"}, {"append"}]
    theta = current.chain_env._theta(0)
    assert current.chain_env.noise is None                                    # the readout channel is the confusion alone
    for qubit, confusion in zip(current.lab().couplers["c0"], (theta.confusion_c, theta.confusion_t)):
        mine = dataset[f"y_{qubit}"].values                                   # (state, delay)
        expected = readout.apply_confusion(populations[qubit].T, np.asarray(confusion)).T
        assert mine.shape == (3, 4) and mine.dtype.kind == "i" and (mine.sum(axis=0) == SHOTS).all()
        assert np.abs(mine/SHOTS - expected).max() < 0.03, (qubit, mine/SHOTS, expected)
        assert np.abs(expected - populations[qubit]).max() > 0.03             # and the readout errors are not small


def test_a_request_too_large_for_single_shots_is_averaged_and_unmixed():
    """The fallback: averaged I/Q, unmixed against the three pointer positions, gives the populations the lab
    simulated, with the readout errors taken out by the policy's own calibration."""
    room = 2*3*1024                                                           # its readout calibration fits, the T1 does not
    dataset, sent, populations, current = one_t1(shot_cap=room)
    assert [modes(doc) for doc in sent] == [{"append"}, {"average"}]
    for qubit in current.lab().couplers["c0"]:
        mine = dataset[f"y_{qubit}"].values/SHOTS
        assert mine.shape == (3, 4) and np.abs(mine.sum(axis=0) - 1).max() < 1e-9
        assert np.abs(mine - populations[qubit]).max() < 0.05, (qubit, mine, populations[qubit])


def _reference(seed):
    score = run_reference("2q1c", seed)
    return {key: score[key] for key in ("score", "success", "discovery_fraction", "n_turns", "n_rejected_requests")}


def _scripted(seed):
    env = tiers.make_env("2q1c")
    observation = env.reset(seed=int(seed), chain=tiers.sample("2q1c", seed).chain)
    score = ScriptedChainAgent(env).run(observation)
    return {key: score[key] for key in ("score", "success", "discovery_fraction", "n_turns")}


@pytest.mark.slow
def test_the_reference_policy_calibrates_about_as_many_chips_as_the_scripted_baseline():
    """Twenty whole episodes, in parallel where there are cores: about an hour of CPU time each for the slowest."""
    seeds = frozen_seeds("2q1c", CHIPS)
    with ProcessPoolExecutor(max_workers=min(2*CHIPS, os.cpu_count() or 1)) as pool:
        started = [pool.submit(_reference, seed) for seed in seeds], [pool.submit(_scripted, seed) for seed in seeds]
        reference, scripted = ([future.result() for future in futures] for futures in started)
    table = "\n".join(f"{seed}  reference {a['score']:.3f} ({a['n_turns']} turns)  scripted {b['score']:.3f} ({b['n_turns']} turns)"
                      for seed, a, b in zip(seeds, reference, scripted))
    assert all(row["discovery_fraction"] == 1.0 for row in reference), table
    calibrated = sum(row["success"] for row in reference), sum(row["success"] for row in scripted)
    assert calibrated[0] >= calibrated[1] - ABOUT, table
    # The same routine on the same chips: the protocol does not cost it its gates.
    assert np.mean([row["score"] for row in reference]) > np.mean([row["score"] for row in scripted]) - 0.1, table
    print("\n" + table + f"\ncalibrated: reference {calibrated[0]}, scripted {calibrated[1]} of {CHIPS}")
