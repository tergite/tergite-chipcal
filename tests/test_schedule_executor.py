"""The executor against the nodes: an event list is simulated with today's physics, and what a node never asked
for is either simulated or refused."""
import copy

import numpy as np
import pytest

from chipcal import tiers
from chipcal.envs import multimode_nodes
from chipcal.schedule import events as ev
from chipcal.schedule import executor, node_events
from chipcal.schedule import plan as planmod
from chipcal.schedule.events import Rejected
from chipcal.schedule.plan import DOWNCONVERT_HZ, GATE_NS
from chipcal.sim.multimode import Cell

from schedule_helpers import cell_lab, chip, config, frozen_seeds, gates_doc, list_populations, node_populations

S = 64


def prepared(tier, seed, coupler=0, parking=1e-4):
    """A chip with a complete (arbitrary) gate committed on one coupler: (chain env, its CommittedConfig)."""
    env = chip(tier, seed, discovery=False, guardrails=False)
    ce = env._env
    label = ce.coupler_labels()[coupler]
    for param, value in config(parking).as_dict().items():
        if value is not None:
            assert not ce.step({"coupler": label, "commit": {"param": param, "value": value}}).info.get("invalid")
    return ce, ce.configs[coupler]


def node_actions(theta, k):
    f01, f12 = theta.f01_t, theta.f01_c + theta.alpha_c
    return [
        # 18 points: the sweep crosses a solver-batch boundary.
        {"node": "cz_parametrization", "sweeps": {"cz_pulse_frequencies": [4.0e8, 3.0e7, 6], "cz_pulse_amplitudes": [0.2, 0.2, 3],
                                                  "cz_pulse_duration": 6e-8}, "shots": S},
        {"node": "cz_parametrization", "sweeps": {"dc_currents": [k.parking_current, 2e-5, 2], "cz_pulse_frequencies": [4.0e8, 2.0e7, 3],
                                                  "cz_pulse_amplitudes": [0.15, 0.25], "cz_pulse_duration": 4e-8}, "shots": S},
        {"node": "cz_chevron", "sweeps": {"cz_pulse_frequencies": [4.1e8, 3.0e7, 17], "cz_pulse_durations": [4e-8, 6e-8]}, "shots": S},
        # Two working points of one duration: the node integrates each alone.
        {"node": "cz_calibration", "sweeps": {"working_points": [[4.1e8, 8e-8], [4.0e8, 8e-8]], "ramsey_phases": [180.0, 360.0, 5]},
         "shots": S},
        {"node": "cz_local_phases", "sweeps": {"local_phases": [180.0, 360.0, 5]}, "shots": S},
        {"node": "qubit_t1", "sweeps": {"delays": [0.0, 1e-5, 6e-5, 1.2e-4]}, "shots": S},
        {"node": "qubit_ramsey", "sweeps": {"delays": [0.0, 2e-7, 1e-6, 4e-6], "ramsey_detuning": 1e6}, "shots": S},
        {"node": "readout_calibration", "sweeps": {}, "shots": S},
        {"node": "qubit_spectroscopy", "sweeps": {"qubit_frequencies": [f01, 1.5e7, 9], "drive_qubit": 1}, "shots": S},
        {"node": "coupler_dc_spectroscopy", "sweeps": {"dc_currents": [k.parking_current, 1e-4, 2], "qubit_frequencies": [f01, 1.5e7, 7],
                                                       "drive_qubit": 1, "spec_pulse_duration": 4e-6, "spec_pulse_amplitude": 0.01},
         "shots": S},
        {"node": "qubit_spectroscopy", "sweeps": {"qubit_frequencies": [f12, 1.5e7, 5], "transition": 2}, "shots": S},
    ]


CHIPS = [(tier, seed, n % tiers.get(tier).n_couplers) for tier in tiers.TIERS for n, seed in enumerate(frozen_seeds(tier))]


@pytest.mark.parametrize("tier,seed,coupler", CHIPS)
def test_each_cell_node_matches_its_populations_through_the_event_list(tier, seed, coupler):
    ce, k = prepared(tier, seed, coupler)
    theta = ce._theta(coupler)
    seen = set()
    for action in node_actions(theta, k):
        pcs, pts = node_populations(theta, k, action)
        mine_c, mine_t, plan = list_populations(ce, coupler, action, k)
        assert np.abs(mine_c - pcs).max() < 1e-6 and np.abs(mine_t - pts).max() < 1e-6, action["node"]
        # In fact the arithmetic is the nodes': the difference is rounding.
        assert max(np.abs(mine_c - pcs).max(), np.abs(mine_t - pts).max()) < 1e-10, action["node"]
        seen.add(action["node"])
    assert seen == set(node_events.CELL_NODES)


def test_an_event_list_survives_the_wire():
    """Sent as text and parsed back, a list gives the same plan and the same populations."""
    ce, k = prepared("2q1c", 3_000_000)
    action = node_actions(ce._theta(0), k)[3]
    direct = list_populations(ce, 0, action, k)
    wired = list_populations(ce, 0, action, k, text=True)
    assert np.array_equal(direct[0], wired[0]) and np.array_equal(direct[1], wired[1])
    assert direct[2].seconds == wired[2].seconds and direct[2].shots == wired[2].shots


def test_a_node_equivalent_list_costs_what_the_node_costs():
    ce, k = prepared("2q1c", 3_000_000)
    theta = ce._theta(0)
    from chipcal.core.actions import MeasureAction
    for action in node_actions(theta, k):
        act = MeasureAction(node=action["node"], sweeps=dict(action["sweeps"]), shots=S)
        cost = ce._measurement_cost(act)
        if "spectroscopy" in act.node:
            cost = ce.measurement_profile.spectroscopy_cost(act, k.parking_current, ce.spectroscopy.pulse_duration)
        plan = list_populations(ce, 0, action, k)[2]
        # A list that has to move an LO to reach its tones pays for the move, as configure_lo does.
        price = plan.seconds - planmod.LO_CHANGE_S*len(plan.lo_changes)
        assert len(plan.lo_changes) <= ("spectroscopy" in act.node), act.node
        if act.node == "qubit_ramsey":
            # The node runs two addressed experiments per delay and charges one.
            assert price == pytest.approx(cost + 4*(ce.cost_model.point_overhead + S*ce.cost_model.shot_seconds), rel=1e-12)
        elif act.node == "qubit_t1":
            # Delays of 60 and 120 us do not fit the node's 250 us shot; the list charges the time the shots take.
            assert price == pytest.approx(cost + S*(12_040 + 72_040)*1e-9, rel=1e-12)
        elif act.node == "readout_calibration":
            # The node prepares three states and charges one point.
            assert price == pytest.approx(cost + 2*(ce.cost_model.point_overhead + S*ce.cost_model.shot_seconds), rel=1e-12)
        else:
            assert price == pytest.approx(cost, rel=1e-12), act.node


def test_the_largest_sweeps_of_the_node_grammar_fit_a_request():
    """Whatever the JSON interface accepts as one node action can be sent as one event list: the request caps are
    not tighter than the node grammar. (Planned here, not simulated.)"""
    ce, k = prepared("2q1c", 3_000_000)
    lab = cell_lab(ce, {"c0": k.parking_current})
    largest = [
        {"node": "cz_parametrization", "sweeps": {"cz_pulse_frequencies": [4.0e8, 3.0e7, 100], "cz_pulse_amplitudes": [0.2, 0.2, 50],
                                                  "cz_pulse_duration": 6e-8}, "shots": S},
        {"node": "cz_calibration", "sweeps": {"working_points": [[4.1e8 + 1e5*i, 8e-8] for i in range(25)],
                                              "ramsey_phases": [180.0, 360.0, 100]}, "shots": S},
    ]
    for action in largest:
        assert not ce.action_errors({**action, "coupler": "c0"})                 # the JSON interface takes it
        listing = node_events.node_list(lab, {**action, "coupler": "c0"}, k.as_dict())
        text = ev.dumps(listing.doc)
        plan = planmod.build(ev.parse(text), lab)
        assert plan.points == 5000 and len(plan.bins) == 10_000 and len(text) < ev.CAPS.request_bytes/2


def test_the_pulse_solver_is_the_cells_solver_for_a_soft_square():
    ce, k = prepared("2q1c", 3_000_001)
    theta = ce._theta(0)
    cell = Cell(theta, k.parking_current)
    run = executor._Pass(theta, k.parking_current, k.parking_current)
    from chipcal.sim.multimode import _soft_square_samples
    frequencies, amplitudes = np.linspace(3.9e8, 4.2e8, 7), np.linspace(0.1, 0.3, 7)
    for ns in (8, 60):
        ours = run.flux(cell.state(1, 1), _soft_square_samples(ns), ns, frequencies, amplitudes, np.zeros(7))
        theirs = cell.flux_pulse_many(cell.state(1, 1), frequencies, amplitudes, ns/1e9)
        assert np.array_equal(ours, theirs)
    # A carrier phase is not ignored, and one turn is no phase.
    turned = run.flux(cell.state(1, 1), _soft_square_samples(60), 60, frequencies, amplitudes, np.full(7, np.pi/2))
    full = run.flux(cell.state(1, 1), _soft_square_samples(60), 60, frequencies, amplitudes, np.full(7, 2*np.pi))
    assert np.abs(turned - theirs).max() > 1e-6 and np.abs(full - theirs).max() < 1e-9


def test_sweep_order_does_not_change_a_point():
    """A chevron written duration by duration integrates the same batches as one written frequency by frequency."""
    ce, k = prepared("2q1c", 3_000_000)
    lab = cell_lab(ce, {"c0": k.parking_current})
    control, target = lab.couplers["c0"]
    frequencies, durations = np.linspace(3.95e8, 4.25e8, 17), (40, 60)

    def point(frequency, ns, index):
        def add(build):
            node_events._point(build, GATE_NS + ns + node_events.READOUT_NS)
            build.layer((control, 180.0), (target, 180.0))
            build.flux(frequency, 0.2, ns)
            build.measure(index)
        return add

    orders = [[(i, j) for i in range(17) for j in range(2)], [(i, j) for j in range(2) for i in range(17)]]
    results = []
    for order in orders:
        doc = gates_doc(lab, "c0", [point(frequencies[i], durations[j], 2*i + j) for i, j in order])
        plan = planmod.build(doc, lab)
        pops, _ = executor.populations(plan, ce._theta(0), k.parking_current)
        results.append({(item.index, item.role): pops[0, item.shot, item.role] for item in plan.bins})
    assert all(np.array_equal(results[0][key], results[1][key]) for key in results[0])


def test_populations_do_not_depend_on_the_worker_count(monkeypatch):
    ce, k = prepared("2q1c", 3_000_000)
    action = node_actions(ce._theta(0), k)[1]
    serial = list_populations(ce, 0, action, k)
    monkeypatch.setenv("CHIPCAL_SIM_WORKERS", "2")
    try:
        pooled = list_populations(ce, 0, action, k)
    finally:
        multimode_nodes._close_pool()
        multimode_nodes._POOL = None
    assert np.array_equal(serial[0], pooled[0]) and np.array_equal(serial[1], pooled[1])


# ---------------------------------------------------------------------------------------------------------------
# Requests a node never made. Each is refused with a reason, or simulated: none is ignored.
def _shot(change=None, *, reset=None, flux=(4.1e8, 0.2, 80), gates=True, measure=True, gap=0):
    """One shot of a gates request: reset, a gate on each qubit, a flux pulse, a gate on the target, readout.
    ``change(build, control, target)`` then edits the events."""
    def add(build):
        control, target = build.members
        used = 2*GATE_NS + (flux[2] if flux else 0) + gap + node_events.READOUT_NS
        build.reset(reset if reset is not None else node_events.POINT_NS - used)
        if gates:
            build.layer((control, 180.0), (target, 90.0))
        if flux:
            build.flux(*flux, sweep=False)
        if gates:
            build.layer((target, 90.0, 30.0))
        build.t += gap
        if measure:
            build.measure(0)
        if change:
            change(build, control, target)
    return add


def _event(build, op, **match):
    return next(e for e in build.events if e["op"] == op and all(e.get(k) == v for k, v in match.items()))


def _flux(build):
    return _event(build, "play", port="c0:fl")


def _tone(build, qubit):
    return _event(build, "play", port=f"{qubit}:res")


def _acquisition(build, qubit):
    return _event(build, "acquire", port=f"{qubit}:res")


def _shorter_tone(b, c, t):
    _tone(b, c).update(duration_ns=1_000, wf=b.square(1_000))


def _earlier_readout(b, c, t):
    for e in b.events:
        if e.get("port") == f"{t}:res":
            e["t"] -= 100


def _retuned_readout(b, c, t):
    b.events.append({"t": 0, "op": "set_freq", "clock": f"{c}.ro", "hz": b.clocks[f"{c}.ro"]})
    b.events.append({"t": b.t - 1_000, "op": "set_freq", "clock": f"{c}.ro", "hz": b.clocks[f"{c}.ro"] + 1e6})


def _foreign_qubit(b, c, t):
    b.clocks["q7.01"] = 4.7e9
    _event(b, "play", port=f"{c}:mw").update(port="q7:mw", clock="q7.01")


REFUSED = {
    # --- the cases the brief names
    "a reset shorter than the lab's": (_shot(reset=1_000), "would leave the cell excited"),
    "an amplitude above 1": (_shot(lambda b, c, t: _flux(b).update(gain=1.5)), "gain: a finite number in [-1, 1] is required"),
    "two flux pulses at once": (_shot(lambda b, c, t: b.events.append(dict(_flux(b), t=_flux(b)["t"] + 40))), "overlap"),
    "two readout tones at once": (_shot(lambda b, c, t: b.events.append(dict(_tone(b, c), t=b.t - 1_500, duration_ns=1_000, wf=b.square(1_000)))),
                                  "two pulses overlap"),
    "two gates on one qubit at once": (_shot(lambda b, c, t: b.events.append(dict(_event(b, "play", port=f"{c}:mw")))), "two gates on one qubit overlap"),
    "an event type the lab does not know": (_shot(lambda b, c, t: b.events.append({"t": 0, "op": "trigger", "port": "c0:fl"})), "is required"),
    # --- resets
    "a pulse during the reset": (_shot(lambda b, c, t: _flux(b).update(t=100)), "falls inside a reset"),
    "a readout during the reset": (_shot(lambda b, c, t: [e.update(t=e["t"] - 4_000) for e in b.events if e.get("port", "").endswith(":res")]),
                                   None),
    # --- gates
    "a gate on a detuned clock": (_shot(lambda b, c, t: b.clocks.update({f"{c}.01": b.clocks[f"{c}.01"] + 1e6})), "committed value"),
    "a drive clock swept in a gates request": (_shot(lambda b, c, t: b.events.append({"t": 10, "op": "set_freq", "clock": f"{c}.01", "hz": b.clocks[f"{c}.01"]})),
                                               "cannot change in a gates request"),
    "a gate that lasts 20 ns": (_shot(lambda b, c, t: _event(b, "play", port=f"{c}:mw").update(duration_ns=20, wf=b.square(20))),
                                "calibrated gate lasts 40 ns"),
    "a gate played on the other qubit's line": (_shot(lambda b, c, t: _event(b, "play", port=f"{c}:mw")["gate"].update(qubit=t)), "own drive line"),
    "a 1-2 gate on the 0-1 clock": (_shot(lambda b, c, t: _event(b, "play", port=f"{c}:mw")["gate"].update(name="rxy12")), "uses the clock"),
    "a microwave pulse that is not a gate": (_shot(lambda b, c, t: _event(b, "play", port=f"{c}:mw").pop("gate")), "not a gate"),
    "a gate during a flux pulse": (_shot(lambda b, c, t: _event(b, "play", port=f"{c}:mw").update(t=_flux(b)["t"] + 20)), "overlaps a flux pulse"),
    "a gate after the readout began": (_shot(lambda b, c, t: _event(b, "play", port=f"{t}:mw", phase_deg=30.0).update(t=b.t - 1_000)),
                                       "cannot be driven"),
    "a flux pulse after the readout began": (_shot(lambda b, c, t: _flux(b).update(t=b.t - 1_000)), "cannot be driven"),
    # --- the flux line
    "a complex flux envelope": (_shot(lambda b, c, t: _flux(b).update(wf_q=_flux(b)["wf"])), "must be real"),
    "a flux pulse off the 4 ns grid": (_shot(flux=(4.1e8, 0.2, 82)), "4 ns grid"),
    "a flux pulse of 4 ns": (_shot(flux=(4.1e8, 0.2, 4)), "8 to 2000 ns"),
    "a flux tone below the line's range": (_shot(lambda b, c, t: b.clocks.update({"c0.cz": DOWNCONVERT_HZ - 5e6})), "is outside [1e+07, 1.5e+09] Hz"),
    "a flux tone the NCO cannot reach": (_shot(lambda b, c, t: b.clocks.update({"c0.cz": DOWNCONVERT_HZ - 1.2e9})), "outside the flux:c0 band"),
    "a voltage offset on the flux line": (_shot(lambda b, c, t: b.events.append({"t": 10, "op": "offset", "port": "c0:fl", "clock": "c0.cz", "i": 0.1, "q": 0.0})),
                                          "not simulated"),
    "a clock phase reset during a flux pulse": (_shot(lambda b, c, t: b.events.append({"t": _flux(b)["t"] + 8, "op": "reset_phase", "clock": "c0.cz"})),
                                                "inside a flux pulse"),
    # --- readout
    "a voltage offset left on": (_shot(lambda b, c, t: b.events.append({"t": b.t - 1_000, "op": "offset", "port": f"{c}:res", "clock": f"{c}.ro", "i": 0.1, "q": 0.0})),
                                 "left on at the end"),
    "readouts that start at different times": (_shot(_earlier_readout, gap=200), "start at different times"),
    "a delay after the last gate with two excitations": (_shot(gap=200), "a gate stands between two delays"),
    "a readout tone off the committed frequency": (_shot(lambda b, c, t: b.clocks.update({f"{c}.ro": b.clocks[f"{c}.ro"] + 2e6})), "committed value"),
    "an acquisition that leaves its tone": (_shot(_shorter_tone), "inside one readout tone"),
    "an acquisition on a drive line": (_shot(lambda b, c, t: _acquisition(b, c).update(port=f"{c}:mw", clock=f"{c}.01")), "readout line"),
    "an acquisition shorter than the model's": (_shot(lambda b, c, t: _acquisition(b, c).update(duration_ns=100)), "at least 1000 ns"),
    "a bin written twice": (_shot(lambda b, c, t: b.events.append(dict(_acquisition(b, c)))), "appears twice"),
    "one channel on two readout lines": (_shot(lambda b, c, t: _acquisition(b, t).update(channel=0, index=1)), "used on two readout lines"),
    "a clock changed during its pulse": (_shot(_retuned_readout), "during a pulse"),
    # --- what the request addresses
    "a qubit of another cell": (_shot(_foreign_qubit), "not a qubit of cell"),
    "an LO that cannot reach the tone": (_shot(lambda b, c, t: setattr(b, "lo", lambda: {**type(b).lo(b), f"drive:{c}": 8.0e9})), f"band"),
    "an LO of an output the chip does not have": (_shot(lambda b, c, t: setattr(b, "lo", lambda: {**type(b).lo(b), "drive:q9": 4.0e9})), "not an output"),
    "an LO outside the synthesiser's range": (_shot(lambda b, c, t: setattr(b, "lo", lambda: {**type(b).lo(b), f"drive:{c}": 1.0e9})), "must be in"),
    "too few repetitions": (_shot(), "shots must be in"),
    "nothing acquired": (_shot(measure=False), "acquires nothing"),
}


@pytest.mark.parametrize("case", list(REFUSED))
def test_an_unphysical_request_is_refused_with_the_reason(case):
    ce, k = prepared("2q1c", 3_000_000)
    lab = cell_lab(ce, {"c0": k.parking_current})
    add, reason = REFUSED[case]
    with pytest.raises(Rejected) as error:
        doc = gates_doc(lab, "c0", [add], shots=8 if case == "too few repetitions" else S)
        planmod.build(ev.parse(ev.dumps(doc)), lab)
    assert reason is None or reason in str(error.value), str(error.value)


def test_the_unchanged_shot_of_the_refusal_table_is_accepted():
    ce, k = prepared("2q1c", 3_000_000)
    lab = cell_lab(ce, {"c0": k.parking_current})
    for add in (_shot(), _shot(flux=None), _shot(gates=False), _shot(gates=False, gap=200)):
        plan = planmod.build(gates_doc(lab, "c0", [add]), lab)
        assert len(plan.bins) == 2 and plan.seconds > 0


def test_requests_outside_the_cell_model_are_refused():
    ce, k = prepared("2q1c", 3_000_000)
    lab = cell_lab(ce, {"c0": k.parking_current})
    control, target = lab.couplers["c0"]

    def three_excitations(build):
        node_events._point(build, 3*GATE_NS + 80 + node_events.READOUT_NS)
        build.layer((control, 180.0), (target, 180.0))
        build.layer((control, 180.0, 0.0, 2))
        build.flux(4.1e8, 0.2, 80)
        build.measure(0)

    def gate_between_pulses(build):
        node_events._point(build, 2*GATE_NS + 160 + node_events.READOUT_NS)
        build.layer((control, 180.0), (target, 180.0))
        build.flux(4.1e8, 0.2, 80)
        build.layer((target, 180.0))
        build.flux(4.1e8, 0.2, 80, sweep=False)
        build.measure(0)

    def long_delay(build):
        build.reset(node_events.RESET_MIN_NS)
        build.layer((control, 180.0))
        build.t += 600_000
        build.measure(0)

    for add, reason in ((three_excitations, "more than two excitations"), (gate_between_pulses, "at most two excitations"),
                        (long_delay, "delays are limited")):
        with pytest.raises(Rejected, match=reason):
            planmod.build(gates_doc(lab, "c0", [add]), lab)
    doc = gates_doc(lab, "c0", [_shot()])
    for change, reason in ((lambda d: d["settings"].update(dc_a={"c0": [0.5]}), "currents must be in"),
                           (lambda d: d["settings"].update(dc_a={"c1": [1e-4]}), "only the request's cell"),
                           (lambda d: d.update(cell="c3"), "cell: one of"),
                           (lambda d: d.pop("cell"), "cell: one of")):
        changed = copy.deepcopy(doc)
        change(changed)
        with pytest.raises(Rejected, match=reason):
            planmod.build(ev.validate(changed), lab)


def test_two_couplers_cannot_be_driven_in_one_schedule():
    ce, k = prepared("3q2c", frozen_seeds("3q2c")[0])
    lab = cell_lab(ce, {"c0": k.parking_current})

    def both(b, c, t):
        b.clocks["c1.cz"] = b.clocks["c0.cz"]
        b.events.append(dict(_flux(b), port="c1:fl", clock="c1.cz"))

    doc = gates_doc(lab, "c0", [_shot(both)])
    doc["settings"]["lo_hz"]["flux:c1"] = planmod.FLUX_LO_HZ
    with pytest.raises(Rejected, match="drives two couplers has no defined physics"):
        planmod.build(ev.validate(doc), lab)
    # Nor can a qubit outside the cell be driven or read in the same schedule.
    outside = next(q for q in lab.qubits if q not in lab.couplers["c0"])
    doc = gates_doc(lab, "c0", [_shot(lambda b, c, t: b.clocks.update({f"{outside}.ro": lab.clocks[f"{outside}.ro"]})
                                      or b.events.append(dict(_acquisition(b, c), port=f"{outside}:res", clock=f"{outside}.ro", channel=2)))])
    with pytest.raises(Rejected, match="not a qubit of cell c0"):
        planmod.build(ev.validate(doc), lab)


def test_an_acquisition_without_a_readout_tone_returns_noise_not_the_state():
    ce, k = prepared("2q1c", 3_000_000)
    lab = cell_lab(ce, {"c0": k.parking_current})
    theta = ce._theta(0)

    def silent(b, c, t):
        b.events.remove(_tone(b, c))

    def bins(change):
        plan = planmod.build(gates_doc(lab, "c0", [_shot(change, flux=None)], shots=4096), lab)
        pops, cells = executor.populations(plan, theta, k.parking_current)
        values = executor.acquire(plan, pops, cells, theta, np.random.default_rng(5))
        return {(item.channel, item.shot is None): value for item, value in zip(plan.bins, values[0])}

    lit, dark = bins(None), bins(silent)
    assert set(lit) == {(0, False), (1, False)} and set(dark) == {(0, True), (1, False)}
    assert abs(dark[0, True]) < 0.02*abs(lit[0, False])    # a silent line integrates to zero plus noise
    assert abs(dark[1, False]) > 0.5*abs(lit[1, False])    # the line that kept its tone still reads its qubit


def test_a_gate_between_two_delays_is_simulated_with_one_excitation():
    """A Ramsey fringe moves with the qubit's detuning from its frame; an echo pulse between the two halves of
    the delay takes the detuning out again. The echo pulse is a gate between two delays."""
    ce, k = prepared("2q1c", 3_000_000)
    lab = cell_lab(ce, {"c0": k.parking_current})
    theta = ce._theta(0)
    target = lab.couplers["c0"][1]
    frame = Cell(theta, k.parking_current).frame_energies()[1]
    for offset in np.arange(1, 40)*5e-5:
        moved = k.parking_current + float(offset)
        cell = Cell(theta, moved)
        detuning = float(cell.energies[cell.idx(target=1)] - frame)
        if 1e5 <= abs(detuning) <= 5e6:
            break
    else:
        raise AssertionError("no bias within 2 mA moves the target qubit by 0.1 to 5 MHz")
    half = int(round(0.25/abs(detuning)*1e9))             # the two halves together: half a turn of the fringe

    def sequence(echo, bias):
        def add(build):
            build.reset(node_events.RESET_MIN_NS)
            build.layer((target, 90.0))
            build.t += half
            if echo:
                build.layer((target, 180.0))
            build.t += half
            build.layer((target, 90.0, 180.0 if echo else 0.0))
            build.measure(0)
        doc = gates_doc(lab, "c0", [add])
        doc["settings"]["dc_a"] = {"c0": [bias]}
        plan = planmod.build(ev.validate(doc), lab)
        assert [step[0] for step in plan.shots[0].steps] == (["idle", "gate", "idle"] if echo else ["idle"])
        pops, _ = executor.populations(plan, theta, k.parking_current)
        return pops[0, 0, 1]

    assert sequence(False, k.parking_current)[1] > 0.9    # in its frame the two quarter turns add up to |1>
    assert sequence(False, moved)[1] < 0.15               # half a turn of detuning: they cancel
    assert sequence(True, moved)[1] > 0.9                 # the echo pulse returns the qubit to |1> at any detuning
    assert sequence(True, k.parking_current)[1] > 0.9


def test_before_a_parking_current_is_committed_the_coupler_stands_at_zero():
    """A request that sets no DC current runs where the coupler stands. Until a parking current is committed that
    is 0 A, as for the nodes: the same populations at the same price."""
    from chipcal.core.actions import MeasureAction
    from chipcal.core.config import CommittedConfig
    ce = chip("2q1c", 3_000_000, discovery=False, guardrails=False)._env
    k = CommittedConfig(cz_pulse_frequency=4.1e8, cz_pulse_amplitude=0.21, cz_pulse_duration=1.2e-7)
    theta = ce._theta(0)
    lab = cell_lab(ce, {"c0": None})
    for action in node_actions(theta, replace_parking(k))[:1] + [
            {"node": "qubit_t1", "sweeps": {"delays": [0.0, 1e-5, 2e-5, 4e-5]}, "shots": S},
            {"node": "readout_calibration", "sweeps": {}, "shots": S},
            {"node": "cz_local_phases", "sweeps": {"local_phases": [180.0, 360.0, 5]}, "shots": S}]:
        pcs, pts = node_populations(theta, k, action)
        listing = node_events.node_list(lab, {**action, "coupler": "c0"}, k.as_dict())
        assert "dc_a" not in listing.doc["settings"]
        plan = planmod.build(listing.doc, lab)
        assert plan.passes == (None,) and not plan.dc_requested
        pops, cells = executor.populations(plan, theta, None)
        assert cells[0].flux == Cell(theta, 0.0).flux
        for role, node in ((0, pcs), (1, pts)):
            mine = sorted((item.index, item.shot) for item in plan.bins if item.role == role)
            assert np.abs(np.array([pops[0, shot, role] for _, shot in mine]).reshape(node.shape) - node).max() < 1e-10, action["node"]
        if action["node"] in ("cz_parametrization", "cz_local_phases"):
            act = MeasureAction(node=action["node"], sweeps=dict(action["sweeps"]), shots=S)
            assert plan.seconds == pytest.approx(ce._measurement_cost(act), rel=1e-12)


def replace_parking(k):
    """``node_actions`` reads a parking current for its DC sweeps; give it one where none is committed."""
    from dataclasses import replace
    return replace(k, parking_current=1e-4)


def test_a_relaxation_request_takes_dc_currents():
    """T1 at other coupler currents is the cell idling at those currents: one pass per current, each priced."""
    ce, k = prepared("2q1c", 3_000_000)
    lab = cell_lab(ce, {"c0": k.parking_current})
    theta = ce._theta(0)
    listing = node_events.node_list(lab, {"coupler": "c0", "node": "qubit_t1", "sweeps": {"delays": [0.0, 1e-5, 2e-5, 4e-5]}, "shots": S},
                                    k.as_dict())
    plain = planmod.build(listing.doc, lab)
    home, _ = executor.populations(plain, theta, k.parking_current)
    doc = copy.deepcopy(listing.doc)
    doc["settings"]["dc_a"] = {"c0": [k.parking_current, k.parking_current + 3e-4]}
    plan = planmod.build(ev.validate(doc), lab)
    assert plan.kind == "relaxation" and plan.passes == (k.parking_current, k.parking_current + 3e-4)
    pops, cells = executor.populations(plan, theta, k.parking_current)
    assert pops.shape == (2, 4, 2, 3) and [cell.flux for cell in cells] == [Cell(theta, bias).flux for bias in plan.passes]
    assert np.array_equal(pops[0], home[0])                # the pass at the parking current is the plain request
    assert np.allclose(pops.sum(axis=-1), 1.0, atol=1e-6)
    cost = ce.cost_model
    assert plan.seconds == pytest.approx(plain.seconds + 2*cost.dc_settle + plain.points*cost.point_overhead
                                         + doc["duration_ns"]*1e-9*S, rel=1e-12)
    doc["experiment"], doc["settings"]["dc_a"] = "discovery", {"c0": [0.0]}
    doc.pop("cell")
    with pytest.raises(Rejected):
        planmod.build(ev.validate(doc), lab)


def test_a_failing_simulation_is_a_failed_measurement_not_an_exception(monkeypatch):
    ce, k = prepared("2q1c", 3_000_000)
    lab = cell_lab(ce, {"c0": k.parking_current})
    theta = ce._theta(0)
    plan = planmod.build(gates_doc(lab, "c0", [_shot()]), lab)
    pops, cells = executor.populations(plan, theta, k.parking_current)
    rng = np.random.default_rng(1)
    before = rng.bit_generator.state

    def collide(cell, qubit):
        raise ValueError("readout resonator collision at 6.512345 GHz")
    monkeypatch.setattr(executor, "_iq_centers", collide)
    with pytest.raises(executor.Failed) as error:
        executor.acquire(plan, pops, cells, theta, rng)
    assert str(error.value) == executor.FAILED and "6.5" not in str(error.value)
    assert rng.bit_generator.state == before              # nothing was drawn
    monkeypatch.undo()

    def lost(self, rho):
        raise FloatingPointError("multimode propagation lost positivity or trace")
    monkeypatch.setattr(Cell, "marginals", lost)
    with pytest.raises(executor.Failed):
        executor.populations(plan, theta, k.parking_current)
