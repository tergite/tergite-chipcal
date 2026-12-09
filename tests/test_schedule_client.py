"""The client: Quantify code compiled in the sandbox becomes the event list the environment executes.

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

FIXTURE = (Path(__file__).parent / "schedule_quantify_nodes.py").read_text()
IMPORTS = """
import numpy as np
from quantify_scheduler import Schedule
from quantify_scheduler.enums import BinMode
from quantify_scheduler.operations.control_flow_library import LoopOperation
from quantify_scheduler.operations.gate_library import Measure, Reset, Rxy, X, X90
from quantify_scheduler.operations.pulse_library import IdlePulse, SetClockFrequency, SoftSquarePulse, SquarePulse
from quantify_scheduler.resources import ClockResource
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
def test_each_nodes_quantify_schedule_is_executed_like_its_hand_built_list(seed):
    """The acceptance test of the client: a node's schedule, written with Quantify the way tergite-autocalibration
    writes it and compiled by the real compiler in the sandbox, gives the bins, the lab time and the generator
    state of the hand-built event list; and the dummy Cluster hands those bins back to the code."""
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
elements = {q: {"readout": device.get_element(q).clock_freqs.readout(), "f01": device.get_element(q).clock_freqs.f01(),
                "f12": device.get_element(q).clock_freqs.f12()} for q in lab.qubits}
print(json.dumps({"elements": elements, "hardware": lab.hardware_config(), "lo": lab.lo}))
print(json.dumps(device.snapshot(), default=str))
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
    current, box = prepared
    out = run(box, current, """
s = Schedule("shots", repetitions=16)
for i in range(3):
    s.add(Reset("q0", "q1"))
    if i:
        s.add(X("q0"))
    s.add(Measure("q0", "q1", acq_index=i, bin_mode=BinMode.APPEND))
ds = lab.run(s, "gates", coupler="c0")
bins = {(b[0], b[1]): np.array(b[2]) + 1j*np.array(b[3]) for b in lab.last_reply["bins"][0]}
print({ch: ds[ch].dims for ch in ds.data_vars})
print(max(float(np.abs(np.asarray(ds[ch])[:, i] - bins[int(ch), i]).max()) for ch in ds.data_vars for i in range(3)))

inner = Schedule("inner")
inner.add(Reset("q0", "q1"))
inner.add(X("q1"))
inner.add(Measure("q0", "q1", acq_index=0, bin_mode=BinMode.APPEND))
s = Schedule("loop", repetitions=1)
s.add(LoopOperation(body=inner, repetitions=32))
ds = lab.run(s, "gates", coupler="c0")
bins = {(b[0], b[1]): np.array(b[2]) + 1j*np.array(b[3]) for b in lab.last_reply["bins"][0]}
print({ch: ds[ch].shape for ch in ds.data_vars})
print(max(float(np.abs(np.asarray(ds[ch]).ravel() - bins[int(ch), 0]).max()) for ch in ds.data_vars))
""")
    assert out.status == "ok", out.output
    dims, worst, shapes, worst_loop = out.output.strip().splitlines()
    assert "repetition" in dims and "acq_index_0" in dims
    assert float(worst) < 1e-8 and float(worst_loop) < 1e-8
    assert "(1, 32)" in shapes


def test_the_client_sends_nothing_it_cannot_express(prepared):
    """An operation the event list has no form for stops in the client with the reason; no request is sent."""
    current, box = prepared
    before = current.counters["requests"]
    trace = run(box, current, """
from quantify_scheduler.operations.acquisition_library import Trace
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
    """An amplitude above the output range does not compile, and an NCO frequency out of range does not load."""
    current, box = prepared
    before = current.counters["requests"]
    template = """
s = Schedule("pulse", repetitions=64)
s.add_resource(ClockResource(name="c0.cz", freq={clock}))
s.add(Reset("q0", "q1"))
s.add(SoftSquarePulse(duration=100e-9, amp={amp}, port="c0:fl", clock="c0.cz"))
s.add(Measure("q0", "q1"))
lab.run(s, "gates", coupler="c0")
"""
    loud = run(box, current, template.format(clock=4.0e9, amp=1.5))
    assert loud.status == "error" and "awg_gain_0" in loud.output
    far = run(box, current, template.format(clock=3.2e9, amp=0.2))
    assert far.status == "error" and "nco_freq" in far.output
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


def test_the_pinned_compiler_refuses_a_long_schedule_and_says_how_to_go_on(prepared):
    """quantify-scheduler 0.21.2 checks the 4 ns grid on a schedule's duration times its repetitions, where
    rounding has grown past its tolerance for a long sweep. The lab leaves the compiler as it is: the code sees
    the library's own message, and the library's own remedy works."""
    current, box = prepared
    before = current.counters["requests"]
    sweep = IMPORTS + """
def sweep(points, repetitions):
    s = Schedule("sweep", repetitions=repetitions)
    s.add_resource(ClockResource(name="c0.cz", freq=3.9e9))
    for i in range(points):
        s.add(Reset("q0", "q1"))
        s.add(X("q0"))
        s.add(SetClockFrequency(clock="c0.cz", clock_freq_new=3.9e9 + 1e5*i))
        s.add(SoftSquarePulse(amp=0.1, duration=200e-9, port="c0:fl", clock="c0.cz"))
        s.add(Measure("q0", "q1", acq_index=i))
    return s
"""
    assert run(box, current, sweep + "lab.compile(sweep(200, 64))\nprint('compiled')").output.strip() == "compiled"
    long = run(box, current, "lab.compile(sweep(200, 4096))")
    assert long.status == "error" and "NcoOperationTimingError" in long.output
    assert "GRID_TIME_TOLERANCE_TIME" in long.output                     # the library's hint, from the first exception
    eased = run(box, current, """
import quantify_scheduler.backends.qblox.constants as constants
constants.GRID_TIME_TOLERANCE_TIME = 1.1e-2
lab.compile(sweep(200, 4096))
print("compiled")
constants.GRID_TIME_TOLERANCE_TIME = 1.1e-3
""")
    assert eased.status == "ok" and eased.output.strip() == "compiled"
    assert current.counters["requests"] == before                        # compiling costs nothing


def test_the_client_extra_pins_what_the_sandbox_installs():
    """One pin list in two places: the ``client`` extra and the requirements file the sandbox is built from."""
    import re

    from chipcal.schedule.sandbox import pins
    project = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    extra = re.search(r"^client = \[(.*?)\]", project, re.DOTALL | re.MULTILINE).group(1)
    listed = dict(re.findall(r'"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.-]+)"', extra))
    assert listed == pins()
    assert listed["quantify-scheduler"] == "0.21.2" and listed["qblox-instruments"] == "0.14.2"


def test_the_client_knows_the_labs_request_size():
    """The client cannot import the environment, so it carries a copy of the one cap it checks before sending."""
    import re

    from chipcal.schedule import events as ev
    from chipcal.schedule.sandbox import CLIENT_FILE
    stated = re.search(r"^REQUEST_BYTES = ([0-9_]+)", CLIENT_FILE.read_text(), re.MULTILINE).group(1)
    assert int(stated) == ev.CAPS.request_bytes
