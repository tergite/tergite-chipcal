"""Quantify schedules of the calibration nodes. A test fixture for the client interpreter.

This file is not imported by the tests: its text is sent to the sandbox as code, where ``lab`` and ``Rxy12`` exist.
Each function writes one node's schedule the way tergite-autocalibration writes it: a loop over the sweep, a
reset, the gates, the swept clock set before its pulse, the pulse, the analysis gates, a multiplexed readout.
``spec`` is the node's sweep with every axis written out, as the test resolves it on the trusted side.

It is a fixture, not part of the client: the sandbox image holds no node recipe.
"""
import json                                                                       # noqa: F401

import numpy as np                                                                # noqa: F401
from quantify_scheduler import Schedule
from quantify_scheduler.enums import BinMode
from quantify_scheduler.operations.gate_library import Measure, Reset, Rxy, X, X90
from quantify_scheduler.operations.pulse_library import IdlePulse, SetClockFrequency, SoftSquarePulse, SquarePulse
from quantify_scheduler.resources import ClockResource

POINT, GATE, RESET, READOUT = 250e-6, 40e-9, 200e-6, 2e-6
DOWNCONVERT = 4.4e9


def _together(schedule, *operations):
    """Operations on different qubits that start together."""
    first = None
    for operation in operations:
        if first is None:
            first = schedule.add(operation)
        else:
            schedule.add(operation, ref_op=first, ref_pt="start")
    if len(operations) > 1:
        # The next operation follows the layer, whichever of its members was added last.
        schedule.add(IdlePulse(GATE), ref_op=first, ref_pt="start")


def _roles(cell):
    control, target = lab.couplers[cell]                                          # noqa: F821
    device.get_element(control).measure.acq_channel(0)                            # noqa: F821
    device.get_element(target).measure.acq_channel(1)                             # noqa: F821
    return control, target


def _point(schedule, qubits, used, period=POINT):
    """Start a point of ``period``: wait, then reset."""
    wait = period - used - RESET
    if wait > 1e-12:
        schedule.add(IdlePulse(wait))
    schedule.add(Reset(*qubits))


def _flux(schedule, cell, tone, amplitude, duration, sweep=True):
    if sweep:
        schedule.add(SetClockFrequency(clock=f"{cell}.cz", clock_freq_new=DOWNCONVERT - tone))
    schedule.add(SoftSquarePulse(duration=duration, amp=amplitude, port=f"{cell}:fl", clock=f"{cell}.cz"))


def spectroscopy(spec):
    cell, shots = spec["coupler"], spec["shots"]
    control, target = _roles(cell)
    qubit, second = spec["qubit"], spec["transition"] == 2
    schedule = Schedule("spectroscopy", repetitions=shots)
    clock = f"{qubit}.12" if second else f"{qubit}.01"
    for index, frequency in enumerate(spec["frequencies"]):
        schedule.add(Reset(control, target))
        if second:
            schedule.add(X(qubit))
        schedule.add(SetClockFrequency(clock=clock, clock_freq_new=frequency))
        schedule.add(SoftSquarePulse(duration=spec["duration"], amp=spec["amplitude"], port=f"{qubit}:mw", clock=clock))
        schedule.add(Measure(control, target, acq_index=index, bin_mode=BinMode.AVERAGE))
        schedule.add(IdlePulse(1e-6 - (GATE if second else 0.0)))
    return schedule, "spectroscopy", cell, spec.get("dc")


def cz_parametrization(spec):
    cell, shots, duration = spec["coupler"], spec["shots"], spec["duration"]
    control, target = _roles(cell)
    schedule = Schedule("cz_parametrization", repetitions=shots)
    schedule.add_resource(ClockResource(name=f"{cell}.cz", freq=DOWNCONVERT - spec["frequencies"][0]))
    count = len(spec["amplitudes"])
    for i, frequency in enumerate(spec["frequencies"]):
        for j, amplitude in enumerate(spec["amplitudes"]):
            _point(schedule, (control, target), GATE + duration + READOUT)
            _together(schedule, X(control), X(target))
            _flux(schedule, cell, frequency, amplitude, duration)
            schedule.add(Measure(control, target, acq_index=i*count + j, bin_mode=BinMode.AVERAGE))
    return schedule, "gates", cell, spec.get("dc")


def cz_chevron(spec):
    cell, shots, amplitude = spec["coupler"], spec["shots"], spec["amplitude"]
    control, target = _roles(cell)
    schedule = Schedule("cz_chevron", repetitions=shots)
    schedule.add_resource(ClockResource(name=f"{cell}.cz", freq=DOWNCONVERT - spec["frequencies"][0]))
    count = len(spec["durations"])
    for i, frequency in enumerate(spec["frequencies"]):
        for j, duration in enumerate(spec["durations"]):
            _point(schedule, (control, target), GATE + duration + READOUT)
            _together(schedule, X(control), X(target))
            _flux(schedule, cell, frequency, amplitude, duration)
            schedule.add(Measure(control, target, acq_index=i*count + j, bin_mode=BinMode.AVERAGE))
    return schedule, "gates", cell, None


def cz_calibration(spec):
    cell, shots, amplitude = spec["coupler"], spec["shots"], spec["amplitude"]
    control, target = _roles(cell)
    schedule = Schedule("cz_calibration", repetitions=shots)
    schedule.add_resource(ClockResource(name=f"{cell}.cz", freq=DOWNCONVERT - spec["points"][0][0]))
    index = 0
    for frequency, duration in spec["points"]:
        for on in (0, 1):
            for phase in spec["phases"]:
                _point(schedule, (control, target), 2*GATE + duration + READOUT)
                _together(schedule, *([X(control)] if on else []), X90(target))
                _flux(schedule, cell, frequency, amplitude, duration)
                _together(schedule, *([X(control)] if on else []), Rxy(90, phase, target))
                schedule.add(Measure(control, target, acq_index=index, bin_mode=BinMode.AVERAGE))
                index += 1
    return schedule, "gates", cell, None


def cz_local_phases(spec):
    cell, shots, duration = spec["coupler"], spec["shots"], spec["duration"]
    control, target = _roles(cell)
    schedule = Schedule("cz_local_phases", repetitions=shots)
    schedule.add_resource(ClockResource(name=f"{cell}.cz", freq=DOWNCONVERT - spec["frequency"]))
    index = 0
    for on in (0, 1):
        for swap in (0, 1):
            qubit = control if swap else target
            for phase in spec["phases"]:
                _point(schedule, (control, target), 2*GATE + duration + READOUT)
                schedule.add(X90(qubit))
                _flux(schedule, cell, spec["frequency"], spec["amplitude"] if on else 0.0, duration, sweep=False)
                schedule.add(Rxy(90, phase, qubit))
                schedule.add(Measure(control, target, acq_index=index, bin_mode=BinMode.AVERAGE))
                index += 1
    return schedule, "gates", cell, None


def qubit_t1(spec):
    cell, shots = spec["coupler"], spec["shots"]
    control, target = _roles(cell)
    schedule = Schedule("qubit_t1", repetitions=shots)
    for index, delay in enumerate(spec["delays"]):
        _point(schedule, (control, target), GATE + delay + READOUT)
        _together(schedule, X(control), X(target))
        if delay > 0:
            schedule.add(IdlePulse(delay))
        schedule.add(Measure(control, target, acq_index=index, bin_mode=BinMode.AVERAGE))
    return schedule, "relaxation", cell, None


def qubit_ramsey(spec):
    cell, shots = spec["coupler"], spec["shots"]
    control, target = _roles(cell)
    schedule = Schedule("qubit_ramsey", repetitions=shots)
    for index, (delay, phase) in enumerate(zip(spec["delays"], spec["phases"])):
        for qubit in (control, target):
            _point(schedule, (control, target), 2*GATE + delay + READOUT)
            schedule.add(X90(qubit))
            if delay > 0:
                schedule.add(IdlePulse(delay))
            schedule.add(Rxy(90, phase, qubit))
            schedule.add(Measure(qubit, acq_index=index, bin_mode=BinMode.AVERAGE))
    return schedule, "gates", cell, None


def readout_calibration(spec):
    cell, shots = spec["coupler"], spec["shots"]
    control, target = _roles(cell)
    schedule = Schedule("readout_calibration", repetitions=shots)
    for state in (0, 1, 2):
        _point(schedule, (control, target), state*GATE + READOUT)
        if state >= 1:
            _together(schedule, X(control), X(target))
        if state == 2:
            _together(schedule, Rxy12(180, 0, control), Rxy12(180, 0, target))    # noqa: F821
        schedule.add(Measure(control, target, acq_index=state, bin_mode=BinMode.AVERAGE))
    return schedule, "gates", cell, None


def first_light(spec):
    qubit, transition, shots = spec["qubit"], spec["transition"], spec["shots"]
    device.get_element(qubit).measure.acq_channel(0)                              # noqa: F821
    schedule = Schedule("first_light", repetitions=shots)
    index = 0
    for amplitude in spec["amplitudes"] or [None]:
        for frequency in spec["frequencies"]:
            if amplitude is None:
                schedule.add(IdlePulse(20e-6 - READOUT))
                schedule.add(SetClockFrequency(clock=f"{qubit}.ro", clock_freq_new=frequency))
            else:
                clock = f"{qubit}.{transition[1:]}"
                schedule.add(IdlePulse(20e-6 - READOUT - 6e-6 - (GATE if transition == "f12" else 0.0)))
                if transition == "f12":
                    schedule.add(X(qubit))
                schedule.add(SetClockFrequency(clock=clock, clock_freq_new=frequency))
                schedule.add(SquarePulse(amp=amplitude, duration=6e-6, port=f"{qubit}:mw", clock=clock))
            schedule.add(Measure(qubit, acq_index=index, bin_mode=BinMode.AVERAGE))
            index += 1
    return schedule, "discovery", None, None


NODES = {"coupler_dc_spectroscopy": spectroscopy, "qubit_spectroscopy": spectroscopy,
         "cz_parametrization": cz_parametrization, "cz_chevron": cz_chevron, "cz_calibration": cz_calibration,
         "cz_local_phases": cz_local_phases, "qubit_t1": qubit_t1, "qubit_ramsey": qubit_ramsey,
         "readout_calibration": readout_calibration, "resonator_spectroscopy": first_light,
         "qubit_01_spectroscopy": first_light, "qubit_12_spectroscopy": first_light}


def run_node(text):
    """Build, compile and run one node's schedule; print the acquired values as the instrument returned them."""
    spec = json.loads(text)
    schedule, experiment, coupler, dc = NODES[spec["node"]](spec)
    result = lab.run(schedule, experiment, coupler=coupler, dc_currents=dc)       # noqa: F821
    out = []
    for dataset in result if isinstance(result, list) else [result]:
        out.append({str(channel): [[float(v.real), float(v.imag)] for v in np.asarray(dataset[channel]).ravel()]
                    for channel in sorted(dataset.data_vars)})
    print(json.dumps(out))
