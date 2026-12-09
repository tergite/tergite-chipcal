"""Whole episodes through the schedule protocol, for its tests."""
from chipcal.schedule import node_events
from chipcal.schedule import plan as planmod
from chipcal.schedule.session import Session

from schedule_helpers import chip


def session(tier="2q1c", seed=3_000_000, **overrides):
    return Session(chip(tier, seed, guardrails=False, **overrides))


def turn(session, *requests, sandbox="ok"):
    """One model turn holding ``requests``; returns the replies."""
    session.begin_turn()
    replies = [session.handle(request) for request in requests]
    session.end_turn(sandbox)
    return replies


def scan_request(session, qubit, transition, center, span=4e7, count=81, shots=1024):
    """(JSON-interface action, node list, protocol request) of one first-light scan."""
    action = {"qubit": qubit, "node": planmod.NODE_OF[transition],
              "sweeps": {"frequencies": [float(center), float(span), int(count)]}, "shots": int(shots)}
    listing = node_events.node_list(session.lab(), action)
    return action, listing, {"op": "run", "events": listing.doc}


def found(chain_env, qubit, transition):
    """What the environment's own analysis of the last scan found: the fitted centre, else the strongest peak."""
    evidence = chain_env.discovery.evidence[qubit, transition]
    if evidence.get("fit"):
        return float(evidence["fit"]["frequency_hz"])
    return float(max(evidence["candidates"], key=lambda c: c["contrast"])["frequency_hz"])


def discover(session, mirror=None, check=None):
    """Commit the three frequencies of every qubit through the protocol, one request per turn.

    The test aims each scan with the chip's true frequency and commits what the environment's analysis found.
    ``mirror`` is a JSON-interface ``ChainCalibrationEnv`` on the same chip: it gets the equivalent actions, and
    ``check(reply, listing, result)`` is called with each scan's reply and the JSON interface's result."""
    ce = session.chain_env
    for qubit in ce.qubit_labels():
        for transition in ("readout", "f01", "f12"):
            center = round(float(ce.discovery._truth[qubit][transition])/1e6)*1e6 + 2e6
            action, listing, request = scan_request(session, qubit, transition, center)
            moved = {name: hz for name, hz in listing.doc["settings"]["lo_hz"].items() if session.lo[name] != hz}
            reply = turn(session, request)[0]
            assert reply["ok"], reply
            if mirror is not None:
                for name, hz in listing.doc["settings"]["lo_hz"].items():
                    channel = mirror.discovery.feedline[qubit] if name.startswith("readout:") else name
                    if mirror.discovery.lo[channel] != hz:
                        assert not mirror.step({"configure_lo": {"channel": channel, "frequency_hz": hz}}).info.get("invalid")
                result = mirror.step(action)
                assert not result.info.get("invalid"), result.info
                if check:
                    check(reply, listing, result, len(moved))
            value = found(ce, qubit, transition)
            reply = turn(session, {"op": "commit_frequency", "qubit": qubit, "transition": transition, "frequency_hz": value})[0]
            assert reply["ok"], reply
            if mirror is not None:
                assert not mirror.step({"qubit": qubit, "commit_frequency": {"transition": transition, "frequency_hz": value}}).info.get("invalid")
    assert ce.discovery.ready


GATE = {"parking_current": 1e-4, "cz_pulse_frequency": 4.1e8, "cz_pulse_amplitude": 0.21, "cz_pulse_duration": 1.2e-7}


def commit_gate(session, coupler="c0", mirror=None, **values):
    """Commit a complete (arbitrary) gate on one coupler."""
    for param, value in {**GATE, **values}.items():
        reply = turn(session, {"op": "commit", "coupler": coupler, "param": param, "value": value})[0]
        assert reply["ok"], reply
        if mirror is not None:
            assert not mirror.step({"coupler": coupler, "commit": {"param": param, "value": value}}).info.get("invalid")


def node_request(session, action, coupler="c0"):
    """(node list, protocol request) of one cell node at the coupler's committed values."""
    ce = session.chain_env
    k = ce.configs[ce.coupler_labels().index(coupler)]
    listing = node_events.node_list(session.lab(), {**action, "coupler": coupler}, k.as_dict())
    return listing, {"op": "run", "events": listing.doc}
