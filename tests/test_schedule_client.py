"""The client: qblox-scheduler code compiled in the sandbox becomes the event list the environment executes.

These tests need the client's Python environment and a sandbox; they are skipped where there is none."""
import json
from pathlib import Path

import numpy as np
import pytest

from chipcal.schedule import events as ev
from chipcal.schedule import executor
from chipcal.schedule import plan as planmod
from chipcal.schedule.sandbox import Sandbox

from schedule_episodes import commit_gate, discover, found, node_request, scan_request, session, turn
from schedule_sandboxes import ROOMY, node_call, node_spec, provider, run
from test_env import assert_no_hidden_values
from test_schedule_executor import node_actions

FIXTURE = (Path(__file__).parent / "schedule_qblox_nodes.py").read_text()
IMPORTS = """
import numpy as np
from qblox_scheduler import (ClockResource, DType, IdlePulse, Measure, Reset, Rxy, Schedule, SetClockFrequency,
                             SoftSquarePulse, SquarePulse, X, X90, arange, linspace)
"""


def _by_bin(reply):
    return {(p, b[0], b[1]): (b[2], b[3]) for p, one in enumerate(reply["bins"]) for b in one}


def _populations(doc, lab, theta, parking):
    plan = planmod.build(doc, lab)
    pops, _ = executor.populations(plan, theta, parking)
    return {(b.channel, b.index, p): pops[p, b.shot, b.role] for b in plan.bins for p in range(len(plan.passes))}, plan


def _both(box, mine, twin, action, listing, request, config=None):
    """Run one node as Quantify code in the sandbox (session ``mine``) and as the hand-built list (``twin``)."""
    for output, hz in listing.doc["settings"]["lo_hz"].items():        # the LOs the hand-built list chose
        assert run(box, mine, f"lab.set_lo({output!r}, {hz!r})").status == "ok"
        turn(twin)
    lab, sent = mine.lab(), {}

    def handle(message, problem=None):
        reply = mine.handle(message, problem)
        if isinstance(message, dict) and message.get("op") == "run":
            sent.update(doc=message["events"], reply=reply)
        return reply
    mine.begin_turn()
    execution = box.execute(node_call(node_spec(lab, action, config or {})), handle, mine.state)
    mine.end_turn(execution.status)
    assert execution.status == "ok", execution.output
    hand = turn(twin, request)[0]
    assert hand["ok"], hand
    doc = ev.validate(sent["doc"])
    return doc, lab, sent["reply"], hand, json.loads(execution.output.strip().splitlines()[-1])


@pytest.mark.parametrize("seed", [3_000_000, pytest.param(3_000_001, marks=pytest.mark.slow),
                                  pytest.param(3_000_002, marks=pytest.mark.slow)])
def test_each_nodes_schedule_is_executed_like_its_hand_built_list(seed):
    """The acceptance test of the client: a node's schedule, written with qblox-scheduler the way
    tergite-autocalibration writes it and compiled by the real compiler in the sandbox, gives the bins, the lab
    time and the generator state of the hand-built event list; and the dummy Cluster hands those bins back to the
    code."""
    mine, twin = session("2q1c", seed), session("2q1c", seed)
    ce = mine.chain_env
    with Sandbox(provider(), ROOMY) as box:
        assert box.start(mine.state())
        assert run(box, mine, FIXTURE).status == "ok"
        turn(twin)
        for qubit in ce.qubit_labels():
            for transition in ("readout", "f01", "f12"):
                center = round(float(ce.discovery._truth[qubit][transition])/1e6)*1e6 + 2e6
                action, listing, request = scan_request(mine, qubit, transition, center)
                doc, lab, reply, hand, printed = _both(box, mine, twin, action, listing, request)
                assert _by_bin(reply) == _by_bin(hand), (qubit, transition)
                assert reply["lab_time_s"] == hand["lab_time_s"] and doc["duration_ns"] == listing.doc["duration_ns"]
                value = found(ce, qubit, transition)
                commit = {"op": "commit_frequency", "qubit": qubit, "transition": transition, "frequency_hz": value}
                assert turn(twin, commit)[0]["ok"]
                done = run(box, mine, f"lab.commit_frequency({qubit!r}, {transition!r}, {value!r})['ok']")
                assert done.status == "ok" and done.output.strip() == "True", done.output
        commit_gate(mine)
        commit_gate(twin)
        assert run(box, mine, "_ = lab.state()").status == "ok"
        turn(twin, {"op": "state"})
        theta, k = ce._theta(0), ce.configs[0]
        seen = set()
        for action in node_actions(theta, k):
            action = {**action, "coupler": "c0"}
            listing, request = node_request(mine, action)
            doc, lab, reply, hand, printed = _both(box, mine, twin, action, listing, request, k.as_dict())
            a, plan = _populations(doc, lab, theta, k.parking_current)
            b, expected = _populations(listing.doc, lab, theta, k.parking_current)
            assert a.keys() == b.keys() and max(np.abs(a[key] - b[key]).max() for key in a) < 1e-9, action["node"]
            assert plan.seconds == expected.seconds and reply["lab_time_s"] == hand["lab_time_s"], action["node"]
            assert _by_bin(reply) == _by_bin(hand), action["node"]
            # What the code read from the dummy Cluster is what the lab returned.
            for (p, channel, index), (i, q) in _by_bin(reply).items():
                assert abs(complex(*printed[p][str(channel)][index]) - complex(i, q)) < 1e-9
            seen.add(action["node"])
        assert len(seen) == 9
    assert mine.counters["rejected"] == twin.counters["rejected"] == 0
    assert mine.chain_env._rng.bit_generator.state == twin.chain_env._rng.bit_generator.state
    assert mine.chain_env.total_time == twin.chain_env.total_time


@pytest.fixture(scope="module")
def prepared():
    """A session with every frequency and an (arbitrary) gate committed, and a sandbox started on it."""
    current = session("2q1c", 3_000_000)
    discover(current)
    commit_gate(current)
    with Sandbox(provider(), ROOMY) as box:
        assert box.start(current.state())
        assert run(box, current, IMPORTS).status == "ok"
        yield current, box


def test_the_client_starts_from_what_the_reset_observation_shows():
    """The device and hardware configuration hold design values and the initial LOs: no true frequency."""
    current = session("2q1c", 3_000_000)
    state = current.state()
    with Sandbox(provider(), ROOMY) as box:
        assert box.start(state)
        dump = run(box, current, """
import json
elements = {q: {"readout": device.get_element(q).clock_freqs.readout, "f01": device.get_element(q).clock_freqs.f01,
                "f12": device.get_element(q).clock_freqs.f12} for q in lab.qubits}
print(json.dumps({"elements": elements, "hardware": lab.hardware_config(), "lo": lab.lo}))
print(device.to_json())
""")
    assert dump.status == "ok", dump.output
    first, snapshot = dump.output.strip().splitlines()
    shown = json.loads(first)
    assert shown["elements"] == state["design_frequencies_hz"]
    assert shown["lo"] == state["lo_hz"]
    modulation = shown["hardware"]["hardware_options"]["modulation_frequencies"]
    assert {entry["lo_freq"] for entry in modulation.values()} <= set(state["lo_hz"].values())
    chain = current.chain_env.chain
    assert_no_hidden_values(first, chain)
    assert_no_hidden_values(snapshot, chain)
    # Every number of the hello message is in the public state, and the state is the reset observation's.
    assert_no_hidden_values(ev.dumps(state), chain)


def test_single_shots_come_back_in_the_order_the_instrument_takes_them(prepared):
    """``average_segment_repetitions=False`` keeps every repetition: the dataset names each value by its coords and
    its repetition. A loop that only repeats is averaged by the instrument, once per repetition."""
    current, box = prepared
    out = run(box, current, """
s = Schedule("shots", repetitions=16)
for i in range(3):
    s.add(Reset("q0", "q1"))
    if i:
        s.add(X("q0"))
    s.add(Measure("q0", "q1", coords={"state": i}, average_segment_repetitions=False))
ds = lab.run(s, "gates", coupler="c0")
bins = {(b[0], b[1]): np.array(b[2]) + 1j*np.array(b[3]) for b in lab.last_reply["bins"][0]}
print(sorted(ds.data_vars), ds["q0"].shape, sorted(map(str, ds["q0"].coords)))
worst = 0.0
for channel, qubit in enumerate(("q0", "q1")):
    a = ds[qubit]
    for k in range(a.size):
        worst = max(worst, abs(complex(a.values[k]) - bins[channel, int(a["state"][k])][int(a["repetition"][k])]))
print(worst)

s = Schedule("loop", repetitions=4)
with s.repeat(8):
    s.add(Reset("q0", "q1"))
    s.add(X("q1"))
    s.add(Measure("q0", "q1", average_segment_repetitions=False))
ds = lab.run(s, "gates", coupler="c0")
bins = {(b[0], b[1]): np.array(b[2]) + 1j*np.array(b[3]) for b in lab.last_reply["bins"][0]}
print({key: value.shape for key, value in bins.items()}, ds["q0"].shape, ds["q0"]["repetition"].values.tolist())
print(max(float(np.abs(ds[q].values - bins[c, 0].reshape(4, 8).mean(axis=1)).max()) for c, q in enumerate(("q0", "q1"))))
document, _ = lab.events(s, "gates", coupler="c0")
print([event["op"] for event in document["events"]], document["repetitions"], document["events"][0]["repetitions"])
""")
    assert out.status == "ok", out.output
    shown, worst, shapes, worst_loop, events = out.output.strip().splitlines()
    assert shown.startswith("['q0', 'q1'] (48,)") and "'repetition'" in shown and "'state'" in shown
    assert float(worst) < 1e-8 and float(worst_loop) < 1e-8
    assert shapes == "{(0, 0): (32,), (1, 0): (32,)} (4,) [0, 1, 2, 3]"
    assert events == "['loop'] 4 8"


def test_a_real_time_loop_is_the_sweep_written_out(prepared):
    """``with schedule.loop(...)`` is how qblox-scheduler 1.x sweeps. The lab gets the same event list as for the
    same sweep written as a Python loop, nested loops included, and the dataset carries the swept values."""
    current, box = prepared
    out = run(box, current, """
import json

def grid(looped):
    s = Schedule("grid", repetitions=32)
    s.add_resource(ClockResource(name="c0.cz", freq=3.9e9))

    def point(f, a, p):
        s.add(Reset("q0", "q1"))
        s.add(X("q0"))
        s.add(SetClockFrequency(clock="c0.cz", frequency=f))
        s.add(SoftSquarePulse(amplitude=a, duration=200e-9, port="c0:fl", clock="c0.cz"))
        s.add(Rxy(90, p, "q1"))
        s.add(Measure("q0", "q1", coords={"frequency": f, "amplitude": a, "phase": p}))
    if looped:
        with s.loop(linspace(3.9e9, 3.91e9, 4, dtype=DType.FREQUENCY)) as f:
            with s.loop(linspace(0.05, 0.2, 3, dtype=DType.AMPLITUDE), linspace(0, 180, 3, dtype=DType.PHASE)) as (a, p):
                point(f, a, p)
    else:
        for f in np.linspace(3.9e9, 3.91e9, 4):
            for a, p in zip(np.linspace(0.05, 0.2, 3), np.linspace(0, 180, 3)):
                point(float(f), float(a), float(p))
    return s

written, _ = lab.events(grid(False), "gates", coupler="c0")
looped, _ = lab.events(grid(True), "gates", coupler="c0")
print(json.dumps(written, sort_keys=True) == json.dumps(looped, sort_keys=True), len(looped["events"]))
ds = lab.run(grid(True), "gates", coupler="c0")
bins = {(b[0], b[1]): complex(b[2], b[3]) for b in lab.last_reply["bins"][0]}
print(max(abs(complex(ds[q].values[k]) - bins[c, k]) for c, q in enumerate(("q0", "q1")) for k in range(12)))
print(np.allclose(ds["q0"]["frequency"].values, np.repeat(np.linspace(3.9e9, 3.91e9, 4), 3)),
      np.allclose(ds["q1"]["amplitude"].values, np.tile(np.linspace(0.05, 0.2, 3), 4)),
      np.allclose(ds["q1"]["phase"].values, np.tile(np.linspace(0, 180, 3), 4)))
""")
    assert out.status == "ok", out.output
    same, worst, coords = out.output.strip().splitlines()
    assert same.split()[0] == "True" and int(same.split()[1]) > 100
    assert float(worst) < 1e-8 and coords == "True True True"


def test_the_client_refuses_what_the_instrument_software_would_read_differently(prepared):
    """Where qblox-scheduler would hand back something other than what the code asks for, the client stops with
    the reason before the lab is asked: acquisitions it would average into one value, repetitions it would drop,
    arguments it would ignore, and gate pulses the lab does not play."""
    current, box = prepared
    before = current.counters["requests"]

    def refused(body, experiment="gates"):
        out = run(box, current, f"s = Schedule('s', repetitions=32)\n{body}\nlab.run(s, {experiment!r}, coupler='c0')")
        assert out.status == "error" and "chiplab.LabError" in out.output, out.output
        return out.output

    unnamed = refused("""
s.add_resource(ClockResource(name="c0.cz", freq=3.9e9))
with s.loop(linspace(3.9e9, 3.91e9, 5, dtype=DType.FREQUENCY)) as f:
    s.add(Reset("q0", "q1"))
    s.add(SetClockFrequency(clock="c0.cz", frequency=f))
    s.add(SoftSquarePulse(amplitude=0.1, duration=200e-9, port="c0:fl", clock="c0.cz"))
    s.add(Measure("q0", "q1"))""")
    assert "have the same coords {}" in unnamed and "coords={'frequency': f}" in unnamed
    twice = refused("""
for i in range(2):
    s.add(Reset("q0", "q1"))
    s.add(Measure("q0", "q1", coords={"point": 0}))""")
    assert "have the same coords {'point': 0}" in twice
    cut = refused("""
s.add(Reset("q0", "q1"))
s.add(Measure("q0", "q1", coords={"k": 0}))
s.add(Reset("q0", "q1"), rel_time=None)
s.add(Measure("q0", "q1", coords={"k": 1}))""")
    assert "32 repetitions but they do not reach the instrument" in cut and "rel_time=None" in cut
    old = refused("""
s.add(Reset("q0", "q1"))
s.add(Measure("q0", "q1", acq_index=0))""")
    assert "measure on q0 does not take acq_index" in old and "coords={'point': k}" in old
    mode = refused("""
s.add(Reset("q0", "q1"))
s.add(Measure("q0", "q1", bin_mode="append"))""")
    assert "does not take bin_mode" in mode and "average_segment_repetitions=False" in mode
    weak = refused("""
s.add(Reset("q0", "q1"))
s.add(X("q0", amp180=0.3))
s.add(Measure("q0", "q1"))""")
    assert "a gate on q0 with {'amp180': 0.3}" in weak and "Rxy(theta, phi, qubit)" in weak
    tone = refused("""
s.add(Reset("q0", "q1"))
s.add(SoftSquarePulse(amplitude=0.1, duration=200e-9, port="q0:mw", clock="q0.01", frequency=4.19e9))
s.add(Measure("q0", "q1"))""", "spectroscopy")
    assert "the frequency= argument of a pulse is not available" in tone and "SetClockFrequency" in tone
    assert current.counters["requests"] == before


def test_the_client_sends_nothing_it_cannot_express(prepared):
    """An operation the event list has no form for stops in the client with the reason; no request is sent."""
    current, box = prepared
    before = current.counters["requests"]
    trace = run(box, current, """
from qblox_scheduler import Trace
s = Schedule("trace", repetitions=1)
s.add(Reset("q0"))
s.add(Trace(duration=1e-6, port="q0:res", clock="q0.ro"))
lab.run(s, "gates", coupler="c0")
""")
    assert trace.status == "error" and "acquisition protocol 'Trace' is not available" in trace.output
    kind = run(box, current, "lab.run(Schedule('x'), 'tomography')")
    assert kind.status == "error" and "experiment must be one of" in kind.output
    assert current.counters["requests"] == before


def test_the_instrument_stack_refuses_what_the_instrument_would(prepared):
    """An amplitude above the output range and an NCO frequency out of range do not compile."""
    current, box = prepared
    before = current.counters["requests"]
    template = """
s = Schedule("pulse", repetitions=64)
s.add_resource(ClockResource(name="c0.cz", freq={clock}))
s.add(Reset("q0", "q1"))
s.add(SoftSquarePulse(amplitude={amp}, duration=100e-9, port="c0:fl", clock="c0.cz"))
s.add(Measure("q0", "q1"))
lab.run(s, "gates", coupler="c0")
"""
    loud = run(box, current, template.format(clock=4.0e9, amp=1.5))
    assert loud.status == "error" and "Waveform amplitude exceeds maximum of 1" in loud.output
    far = run(box, current, template.format(clock=3.2e9, amp=0.2))
    assert far.status == "error" and "outside the allowed NCO range of -500 MHz to 500 MHz" in far.output
    assert current.counters["requests"] == before
    fine = run(box, current, template.format(clock=4.0e9, amp=0.2) + "print(lab.last_reply['ok'])")
    assert fine.status == "ok" and fine.output.strip() == "True"


def test_a_refusal_reaches_the_code_as_an_exception_it_can_handle(prepared):
    current, box = prepared
    rejected, failed = current.counters["rejected"], current.chain_env.total_time
    out = run(box, current, """
s = Schedule("no reset", repetitions=64)
s.add(IdlePulse(1e-6))
s.add(X("q0"))
s.add(Measure("q0", "q1"))
try:
    lab.run(s, "gates", coupler="c0")
except lab.Rejected as problem:
    print("refused:", problem)
""")
    assert out.status == "ok" and out.output.startswith("refused: play at 1000 ns is repeated but no reset precedes it")
    assert current.counters["rejected"] == rejected + 1 and current.chain_env.total_time == failed


def test_a_failure_is_shown_with_the_exceptions_that_led_to_it(prepared):
    """As Python prints it: a library often says how to fix a failure in the exception it raised first."""
    current, box = prepared
    out = run(box, current, """
try:
    {}["missing"]
except KeyError as problem:
    raise ValueError("outer") from problem
""")
    assert out.status == "error"
    first, last = out.output.index("KeyError: 'missing'"), out.output.index("ValueError: outer")
    assert first < out.output.index("The above exception was the direct cause of the following exception:") < last
    hidden = run(box, current, """
try:
    {}["missing"]
except KeyError:
    raise ValueError("alone") from None
""")
    assert hidden.status == "error" and "KeyError" not in hidden.output and "ValueError: alone" in hidden.output


SWEEP = """
def sweep(points, repetitions):
    s = Schedule("sweep", repetitions=repetitions)
    s.add_resource(ClockResource(name="c0.cz", freq=3.9e9))
    for i in range(points):
        s.add(Reset("q0", "q1"))
        s.add(X("q0"))
        s.add(SetClockFrequency(clock="c0.cz", frequency=3.9e9 + 1e5*i))
        s.add(SoftSquarePulse(amplitude=0.1, duration=200e-9, port="c0:fl", clock="c0.cz"))
        s.add(Measure("q0", "q1", coords={"point": i}))
    return s
"""


def test_a_long_sweep_compiles_at_every_number_of_repetitions(prepared):
    """quantify-scheduler 0.21.2 refused a long sweep at many repetitions (it checked the 4 ns grid on the
    schedule's duration times its repetitions, where rounding had grown past its tolerance). The pinned
    qblox-scheduler compiles it."""
    current, box = prepared
    before = current.counters["requests"]
    out = run(box, current, SWEEP + "for n in (64, 4096):\n    lab.compile(sweep(200, n))\nprint('compiled')")
    assert out.status == "ok" and out.output.strip() == "compiled", out.output
    assert current.counters["requests"] == before                        # compiling costs nothing


def test_a_sweep_too_long_for_a_sequencer_is_refused_with_the_remedy_that_works_here(prepared):
    """A sweep written out point by point adds about ten instructions per point to the instrument program, and a
    sequencer holds 12288. The library's error suggests rel_time=None, which cuts the schedule into parts and is
    refused in this lab; the client passes the error on with what does work, the same sweep as a real-time loop,
    which is a short program at any number of points."""
    current, box = prepared
    before = current.counters["requests"]
    out = run(box, current, SWEEP + "lab.compile(sweep(1100, 16))")
    assert out.status == "error" and "exceeds the maximum supported number of instructions" in out.output, out.output
    assert "chiplab.LabError" in out.output and "real-time loop" in out.output
    assert "rel_time=None, which the message above suggests, is not available" in out.output
    out = run(box, current, SWEEP + "lab.run(sweep(1100, 16), 'gates', coupler='c0')")
    assert out.status == "error" and "chiplab.LabError" in out.output and "real-time loop" in out.output
    loop = """
s = Schedule("sweep", repetitions=16)
s.add_resource(ClockResource(name="c0.cz", freq=3.9e9))
with s.loop(linspace(3.9e9, 3.9e9 + 1e5*1099, 1100, dtype=DType.FREQUENCY)) as f:
    s.add(Reset("q0", "q1"))
    s.add(X("q0"))
    s.add(SetClockFrequency(clock="c0.cz", frequency=f))
    s.add(SoftSquarePulse(amplitude=0.1, duration=200e-9, port="c0:fl", clock="c0.cz"))
    s.add(Measure("q0", "q1", coords={"frequency": f}))
document, compiled = lab.events(s, "gates", coupler="c0")
written, _ = lab.events(sweep(200, 16), "gates", coupler="c0")
print(sum(event["op"] == "acquire" for event in document["events"]), document["events"][:1200] == written["events"][:1200])
"""
    out = run(box, current, loop)
    assert out.status == "ok" and out.output.strip() == "2200 True", out.output
    assert current.counters["requests"] == before


def test_the_client_extra_pins_what_the_sandbox_installs():
    """One pin list in two places: the ``client`` extra and the requirements files the sandbox is built from.
    The transmon element (qblox-applications) has no release on PyPI: the sandbox installs one commit of it from
    an archive with a known hash, which package metadata cannot name, so the extra lists the released pins."""
    import re

    from chipcal.schedule.sandbox import pins
    project = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    extra = re.search(r"^client = \[(.*?)\]", project, re.DOTALL | re.MULTILINE).group(1)
    listed = dict(re.findall(r'"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.-]+)"', extra))
    installed = pins()
    commit = installed.pop("qblox-applications")
    assert listed == installed
    assert listed["qblox-scheduler"] == "1.1.1" and listed["qblox-instruments"] == "1.1.1"
    assert re.fullmatch(r"[0-9a-f]{40}", commit)


def test_the_client_knows_the_labs_request_size():
    """The client cannot import the environment, so it carries a copy of the one cap it checks before sending."""
    import re

    from chipcal.schedule import events as ev
    from chipcal.schedule.sandbox import CLIENT_FILE
    stated = re.search(r"^REQUEST_BYTES = ([0-9_]+)", CLIENT_FILE.read_text(), re.MULTILINE).group(1)
    assert int(stated) == ev.CAPS.request_bytes
