"""The event list: what crosses the boundary is strict, bounded, canonical JSON."""
import copy
import json
import random

import pytest

from chipcal.schedule import events as ev
from chipcal.schedule.events import Rejected


def example():
    return {"schema": ev.SCHEMA, "experiment": "gates", "cell": "c0", "repetitions": 64, "duration_ns": 250000,
            "settings": {"lo_hz": {"readout:q0": 6.9e9, "drive:q0": 4.8e9, "flux:c0": 3.9e9}},
            "clocks_hz": {"q0.01": 4.85e9, "q0.ro": 6.95e9, "c0.cz": 4.0e9},
            "waveforms": [[1.0]*40, [0.5]*280, [1.0]*2000],
            "events": [
                {"t": 0, "op": "reset", "qubits": ["q0", "q1"], "duration_ns": 240000},
                {"t": 240000, "op": "play", "port": "q0:mw", "clock": "q0.01", "wf": 0, "gain": 0.1, "phase_deg": 0,
                 "duration_ns": 40, "gate": {"name": "rxy", "qubit": "q0", "theta_deg": 180, "phi_deg": 0}},
                {"t": 240040, "op": "set_freq", "clock": "c0.cz", "hz": 3.99e9},
                {"t": 240040, "op": "play", "port": "c0:fl", "clock": "c0.cz", "wf": 1, "gain": 0.2, "phase_deg": 0,
                 "duration_ns": 280},
                {"t": 240320, "op": "play", "port": "q0:res", "clock": "q0.ro", "wf": 2, "gain": 0.02, "phase_deg": 0,
                 "duration_ns": 2000},
                {"t": 240420, "op": "acquire", "port": "q0:res", "clock": "q0.ro", "duration_ns": 1500, "channel": 0,
                 "index": 0, "protocol": "ssb", "bin_mode": "average"}]}


def test_a_request_has_one_canonical_text():
    canon = ev.validate(example())
    text = ev.dumps(canon)
    assert ev.parse(text) == canon and ev.dumps(ev.parse(text)) == text
    shuffled = dict(reversed(list(example().items())))
    assert ev.dumps(ev.validate(shuffled)) == text
    # Integers and floats that mean the same number give the same bytes.
    as_float = example()
    as_float["events"][1]["gain"] = 0.10
    as_float["clocks_hz"]["q0.01"] = 4850000000
    assert ev.dumps(ev.validate(as_float)) == text


BAD = {
    "an unknown top-level key": lambda d: d.update(seed=1),
    "an unknown event key": lambda d: d["events"][1].update(note="x"),
    "an unknown event type": lambda d: d["events"][1].update(op="wait"),
    "an unknown schema": lambda d: d.update(schema="chipcal.events/0"),
    "an amplitude above 1": lambda d: d["events"][3].update(gain=1.5),
    "a boolean where a number belongs": lambda d: d["events"][3].update(gain=True),
    "a string where a number belongs": lambda d: d["events"][3].update(gain="0.2"),
    "an infinite frequency": lambda d: d["clocks_hz"].update({"q0.01": float("inf")}),
    "a NaN sample": lambda d: d["waveforms"][0].__setitem__(3, float("nan")),
    "a sample above 1": lambda d: d["waveforms"][0].__setitem__(3, 1.5),
    "a waveform shorter than its pulse": lambda d: d["events"][3].update(duration_ns=284),
    "a missing waveform": lambda d: d["events"][3].update(wf=7),
    "a negative time": lambda d: d["events"][0].update(t=-4),
    "a fractional time": lambda d: d["events"][0].update(t=0.5),
    "an event after the schedule": lambda d: d["events"][5].update(t=249000),
    "a zero-length schedule": lambda d: d.update(duration_ns=0),
    "zero repetitions": lambda d: d.update(repetitions=0),
    "too many repetitions": lambda d: d.update(repetitions=10**6),
    "a schedule longer than the cap": lambda d: d.update(duration_ns=10**12),
    "a port that is not a port": lambda d: d["events"][3].update(port="../../etc"),
    "a clock that is not a clock": lambda d: d["events"][3].update(clock="c0.01"),
    "an output that is not an output": lambda d: d["settings"]["lo_hz"].update({"oven": 4e9}),
    "a gate that is not a gate": lambda d: d["events"][1]["gate"].update(name="cz"),
    "a reset naming a qubit twice": lambda d: d["events"][0].update(qubits=["q0", "q0"]),
    "an unknown acquisition protocol": lambda d: d["events"][5].update(protocol="trace"),
    "an unknown bin mode": lambda d: d["events"][5].update(bin_mode="sum"),
    "a list where the request belongs": None,
}


@pytest.mark.parametrize("case", list(BAD))
def test_a_malformed_request_is_rejected_with_a_message(case):
    doc = example()
    if BAD[case] is None:
        doc = [doc]
    else:
        BAD[case](doc)
    with pytest.raises(Rejected) as error:
        ev.validate(doc)
    assert str(error.value) and len(str(error.value)) < 300


def test_json_is_read_strictly():
    for text in ('{"a": 1, "a": 2}', '{"a": NaN}', '{"a": Infinity}', '{"a": ', "", "[" * 200_000, b"\xff\xfe"):
        with pytest.raises(Rejected):
            ev.loads(text)
    with pytest.raises(Rejected, match="larger than"):
        ev.loads(" " * (ev.CAPS.request_bytes + 1))
    assert ev.loads('{"a": [1, 2.5, "x", null, true]}') == {"a": [1, 2.5, "x", None, True]}


def test_every_size_is_capped():
    small = ev.Caps(events=5, loop_depth=1, waveforms=2, waveform_samples=100, total_samples=120, bins=1, repetitions=100,
                    schedule_ns=10**6, dc_values=2, channels=2)
    doc = example()
    doc["waveforms"] = [[1.0]*40, [0.5]*40]
    doc["events"] = [e for e in doc["events"] if e.get("wf", 0) < 2 and e["op"] != "acquire"]
    doc["events"][3].update(duration_ns=40)
    doc["settings"]["lo_hz"] = {"flux:c0": 3.9e9}
    ev.validate(doc, small)
    grow = {
        "events": lambda d: d["events"].extend([dict(d["events"][2])]*4),
        "waveforms": lambda d: d["waveforms"].append([0.0]*10),
        "samples of one waveform": lambda d: (d["waveforms"].__setitem__(0, [1.0]*101), d["events"][1].update(duration_ns=101)),
        "samples in all": lambda d: d["waveforms"].__setitem__(1, [0.5]*90),
        "repetitions": lambda d: d.update(repetitions=101),
        "schedule length": lambda d: d.update(duration_ns=10**6 + 1),
        "dc values": lambda d: d["settings"].update(dc_a={"c0": [0.0, 1e-4, 2e-4]}),
        "loop depth": lambda d: d["events"].append({"t": 245000, "op": "loop", "repetitions": 2, "duration_ns": 100, "body": [
            {"t": 0, "op": "loop", "repetitions": 2, "duration_ns": 10, "body": []}]}),
    }
    for what, change in grow.items():
        bigger = copy.deepcopy(doc)
        change(bigger)
        with pytest.raises(Rejected):
            ev.validate(bigger, small)
    two_bins = copy.deepcopy(example())
    two_bins["events"].append(dict(two_bins["events"][5], index=1))
    with pytest.raises(Rejected, match="acquisitions"):
        ev.validate(two_bins, ev.Caps(bins=1))


def test_loops_are_entered_once_and_nothing_runs_beside_them():
    doc = example()
    body = doc["events"]
    doc.update(repetitions=4, duration_ns=250000*8 + 1000,
               events=[{"t": 1000, "op": "loop", "repetitions": 8, "duration_ns": 250000, "body": body}])
    flat = ev.flatten(ev.validate(doc))
    assert [e["t"] for e in flat] == [1000 + e["t"] for e in body]
    assert {e["shots"] for e in flat} == {32} and {e["scope"] for e in flat} == {(-1, 1)}
    # Clock operations come first among the events of one instant, the rest keep their order.
    assert [e["op"] for e in flat if e["t"] == 241040] == ["set_freq", "play"]
    beside = copy.deepcopy(doc)
    beside["events"].append({"t": 5000, "op": "set_freq", "clock": "c0.cz", "hz": 4e9})
    with pytest.raises(Rejected, match="overlaps a loop"):
        ev.validate(beside)
    twice = copy.deepcopy(doc)
    twice["duration_ns"] = 5_000_000
    twice["events"].append(dict(twice["events"][0], t=500000))
    with pytest.raises(Rejected, match="loops overlap"):
        ev.validate(twice)
    late = copy.deepcopy(doc)
    late["events"][0]["repetitions"] = 9
    with pytest.raises(Rejected, match="ends after"):
        ev.validate(late)


def _mutate(value, rng, depth=0):
    """A random change somewhere inside a JSON value."""
    junk = [None, True, -1, 0, 1, 2**70, 1e308, -0.0, 0.5, "", "q0", "c0:fl", [], {}, [[]], {"op": "play"}, "\u0000"]
    if isinstance(value, dict) and value and rng.random() < 0.85:
        key = rng.choice(sorted(value))
        roll = rng.random()
        if roll < 0.15:
            del value[key]
        elif roll < 0.25:
            value[rng.choice(["t", "op", "x", "wf", "gain", "body"])] = rng.choice(junk)
        else:
            value[key] = _mutate(value[key], rng, depth + 1)
        return value
    if isinstance(value, list) and value and rng.random() < 0.85:
        index = rng.randrange(len(value))
        roll = rng.random()
        if roll < 0.1:
            del value[index]
        elif roll < 0.2:
            value.append(copy.deepcopy(value[index]))
        else:
            value[index] = _mutate(value[index], rng, depth + 1)
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool) and rng.random() < 0.6:
        return rng.choice([value*2, -value, value + 1, float(value)*1e6, round(value) if abs(value) < 1e300 else 0, float(value)])
    return rng.choice(junk)


def test_random_requests_are_validated_or_rejected_and_never_raise_anything_else():
    rng = random.Random(20261209)
    accepted = 0
    for _ in range(3000):
        doc = example()
        for _ in range(rng.randint(1, 3)):
            doc = _mutate(doc, rng)
        try:
            canon = ev.validate(doc)
        except Rejected as error:
            assert str(error)
            continue
        accepted += 1
        assert ev.validate(json.loads(ev.dumps(canon))) == canon
        ev.flatten(canon)
    assert accepted > 50                       # the fuzz reaches valid requests too
    for _ in range(2000):
        text = "".join(rng.choice('{}[]",:0123456789.eE-+ntfaluN\\ "op"') for _ in range(rng.randint(0, 60)))
        try:
            ev.parse(text)
        except Rejected:
            pass
