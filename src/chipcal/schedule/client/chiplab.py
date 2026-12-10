"""The lab client: the agent's side of the schedule protocol. This file runs inside the sandbox.

It is one self-contained file. It imports the instrument stack (qblox-scheduler, qblox-applications,
qblox-instruments) and nothing of the environment: the chip, its simulator and the score live in another
process, and the only thing exchanged with it is JSON, one line per message.

What it gives the agent's code:

    lab      the lab: run a schedule, commit values, benchmark, stop
    device   a qblox-scheduler QuantumDevice describing the chip as far as it is known
    Rxy12    a gate on the 1-2 transition, next to the library's own Rxy / X / X90 / Y / Y90
    ref      a reader for the reference material, where the sandbox holds any (/opt/reference)

``lab.run(schedule, experiment, ...)`` compiles the schedule with the real compiler for a (dummy) Qblox Cluster,
reduces the schedule to an event list, sends it to the lab, writes the returned acquisition bins into the dummy
Cluster and reads them back through the InstrumentCoordinator, so the result is the dataset the same code would
get from the instrument.

Run as ``python -c "import chiplab; chiplab.main()"`` it is the sandbox's interpreter: it executes the code it
is sent in one persistent namespace and returns what the code printed.
"""
from __future__ import annotations

import ast
import copy
import fnmatch
import importlib.util
import inspect
import io
import json
import math
import os
import re
import select
import sys
import threading
import traceback
import warnings

VERSION = "chiplab/2"
SCHEMA = "chipcal.events/1"
EXPERIMENTS = ("discovery", "spectroscopy", "relaxation", "gates")
GATE_S = 40e-9
RESET_S = 200e-6
READOUT_S = 2e-6
ACQ_DELAY_S = 200e-9
INTEGRATION_S = 1.5e-6
READOUT_AMP = 0.05
AMP180 = 0.5
LINE_LIMIT = 1 << 30                 # one line from the lab
REQUEST_BYTES = 16_000_000           # the lab's cap on one request (chipcal.schedule.events.CAPS)
CLUSTER = "cluster"
REFERENCE_HOME = "/opt/reference"    # read-only reference material, where the sandbox was given any


class LabError(Exception):
    """Something the lab or this client could not do."""


class Rejected(LabError):
    """The lab refused the request. Nothing happened and no lab time passed; the message says why."""


class Failed(LabError):
    """The lab ran the measurement and got no usable data. The lab time was spent."""


class EpisodeOver(LabError):
    """The episode has ended; the lab takes no more requests."""


# ---------------------------------------------------------------------------------------------------------------
# The channel to the lab: JSON lines on the two descriptors this process was started with.
class Channel:
    def __init__(self):
        # Keep private copies of the protocol descriptors and point 0 and 1 elsewhere, so that a stray print or
        # a child process does not write into the protocol.
        self._in = os.fdopen(os.dup(0), "rb", buffering=0)
        self._out = os.fdopen(os.dup(1), "wb", buffering=0)
        null = os.open(os.devnull, os.O_RDONLY)
        os.dup2(null, 0)
        os.dup2(2, 1)
        os.close(null)
        self._buffer = b""
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self):
        # The lab's end of the pipe closing means the episode is gone, whatever the code is doing: exit at once,
        # so that no interpreter outlives its episode.
        gone = select.poll()
        gone.register(self._in.fileno(), 0)        # hang-up and errors are reported whatever is asked for
        while True:
            if any(event & (select.POLLHUP | select.POLLERR | select.POLLNVAL) for _, event in gone.poll()):
                os._exit(0)

    def write(self, message):
        self._out.write(json.dumps(message, separators=(",", ":"), allow_nan=False).encode() + b"\n")

    def read(self):
        while b"\n" not in self._buffer:
            chunk = self._in.read(1 << 16)
            if not chunk:
                return None
            self._buffer += chunk
            if len(self._buffer) > LINE_LIMIT:
                return None
        line, _, self._buffer = self._buffer.partition(b"\n")
        return json.loads(line)

    def request(self, body):
        line = json.dumps({"t": "request", "body": body}, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        if len(line) > REQUEST_BYTES:
            raise LabError(f"the request is {len(line)} bytes; the lab takes at most {REQUEST_BYTES}")
        self._out.write(line)
        reply = self.read()
        if reply is None or reply.get("t") != "reply":
            raise SystemExit(0)                          # the lab closed the connection
        return reply["body"]


# ---------------------------------------------------------------------------------------------------------------
# The instrument stack. Imported here so that a missing package is reported once, at start.
warnings.filterwarnings("ignore")
import numpy as np                                                                              # noqa: E402
from qblox_applications.qblox_scheduler.superconducting.transmon import BasicTransmonElement    # noqa: E402
from qblox_instruments import Cluster, ClusterType, DummyBinnedAcquisitionData                 # noqa: E402
from qblox_scheduler import Schedule                                                            # noqa: E402
from qblox_scheduler.backends import SerialCompiler                                             # noqa: E402
from qblox_scheduler.backends.graph_compilation import OperationCompilationConfig               # noqa: E402
from qblox_scheduler.backends.qblox.helpers import generate_waveform_data                       # noqa: E402
from qblox_scheduler.data_handling import concat_acq_data                                       # noqa: E402
from qblox_scheduler.device_under_test.quantum_device import QuantumDevice                      # noqa: E402
from qblox_scheduler.enums import BinMode                                                       # noqa: E402
from qblox_scheduler.helpers.importers import import_python_object_from_string                  # noqa: E402
from qblox_scheduler.instrument_coordinator import InstrumentCoordinator                        # noqa: E402
from qblox_scheduler.instrument_coordinator.components.qblox import ClusterComponent            # noqa: E402
from qblox_scheduler.instrument_coordinator.utility import average_acq_same_coords              # noqa: E402
from qblox_scheduler.operations import pulse_factories                                          # noqa: E402
from qblox_scheduler.operations.control_flow_library import LoopOperation, LoopStrategy         # noqa: E402
from qblox_scheduler.operations.loop_domains import unpack_complex_variables                    # noqa: E402
from qblox_scheduler.operations.operation import Operation                                      # noqa: E402
from qblox_scheduler.qblox.hardware_agent import HardwareAgent                                  # noqa: E402
from qblox_scheduler.schedules.schedule import (CompiledSchedule, TimeableSchedule,             # noqa: E402
                                                TimeableScheduleBase)
from xarray import Dataset                                                                      # noqa: E402

# The device-level passes of the pinned compiler, in its order. The event list is read from a copy of the
# schedule taken through them (see Lab._device_level), so a compiler with other passes must not be used unseen.
DEVICE_PASSES = ("unroll_loops", "circuit_to_device", "schedule_repetitions_to_loop",
                 "set_pulse_and_acquisition_clock", "process_compensation_pulses", "determine_absolute_timing",
                 "normalize_absolute_timing", "scale_amplitude_variables", "scale_phase_domains")
ROTATIONS = ("Rxy", "X", "X90", "Y", "Y90")           # the element's gates that are one rotation on its drive line
GATE_TAG, RESET_TAG = "chiplab_gate", "chiplab_reset"


def _number(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


class Rxy12(Operation):
    """A rotation between |1> and |2> of ``qubit``: ``theta`` degrees about the axis at ``phi`` degrees, played on
    the qubit's drive line at its 1-2 clock (``<qubit>.12``). The counterpart of the library's ``Rxy``."""

    def __init__(self, theta, phi, qubit: str, **device_overrides):
        theta = float(theta) if _number(theta) else theta
        phi = float(phi) if _number(phi) else phi
        shown = [f"{value:.8g}" if isinstance(value, float) else str(value) for value in (theta, phi)]
        super().__init__(f"Rxy12({shown[0]}, {shown[1]}, '{qubit}')")
        self.data["gate_info"] = {"unitary": None, "tex": r"$R_{xy}^{12}$",
                                  "plot_func": "qblox_scheduler.schedules._visualization.circuit_diagram.gate_box",
                                  "device_elements": [qubit], "operation_type": "Rxy12", "theta": theta, "phi": phi,
                                  "device_overrides": device_overrides}

    def __str__(self):
        gate = self.data["gate_info"]
        return f"Rxy12(theta={gate['theta']!r}, phi={gate['phi']!r}, qubit={gate['device_elements'][0]!r})"


def _ns(seconds, what):
    try:
        value = float(seconds)*1e9
    except (TypeError, ValueError):
        raise LabError(f"{what} is {seconds!r}, not a number of seconds") from None
    whole = round(value) if math.isfinite(value) else 0
    if not math.isfinite(value) or abs(value - whole) > 1e-3:
        raise LabError(f"{what} ({seconds!r} s) is not on the 1 ns grid")
    return int(whole)


def _value(value, what):
    """A plain number out of a compiled operation; a loop variable that is still symbolic is refused."""
    if not _number(value):
        raise LabError(f"{what} is {value!r}, not a number")
    return float(value)


class _Waveforms:
    """The waveform table of one event list: unit-scale envelopes sampled on the 1 ns grid, each stored once."""

    def __init__(self):
        self.table, self.index, self.cache, self.in_waveform = [], {}, {}, {}

    def add(self, samples):
        key = samples.tobytes()
        if key not in self.index:
            self.index[key] = len(self.table)
            self.table.append([float(x) for x in samples])
        return self.index[key]

    def phase_in_waveform(self, function):
        """Whether the waveform function takes the pulse's phase itself. Where it does not, the compiler turns
        the phase into a shift of the clock around the pulse; here it goes to the play event."""
        if function not in self.in_waveform:
            self.in_waveform[function] = "phase" in inspect.signature(import_python_object_from_string(function)).parameters
        return self.in_waveform[function]

    def play(self, pulse, t_ns, port, clock, what):
        """The play event of one pulse_info entry."""
        count = _ns(pulse["duration"], f"the duration of {what}")
        if count < 1:
            raise LabError(f"{what} has no duration")
        if pulse.get("frequency") is not None:
            raise LabError(f"{what}: the frequency= argument of a pulse is not available in the lab; set the clock "
                           "with SetClockFrequency before the pulse")
        offset = pulse.get("voltage_offset", 0.0)
        if not _number(offset) and not isinstance(offset, complex) or offset != 0:
            raise LabError(f"{what}: the voltage_offset= argument of a pulse is not available in the lab; use "
                           "VoltageOffset operations")
        arguments = {k: v for k, v in pulse.items() if k not in ("port", "clock", "frequency", "voltage_offset",
                                                                 GATE_TAG, RESET_TAG)}
        for name, value in arguments.items():
            if hasattr(value, "substitute"):
                raise LabError(f"{what}: {name} is still the loop variable {value!r}")
        key = repr(sorted((k, np.asarray(v).tobytes() if isinstance(v, (list, tuple, np.ndarray)) else repr(v))
                          for k, v in arguments.items()))
        if key not in self.cache:
            # The samples the Qblox backend would upload: one per nanosecond, the first at the start of the pulse.
            values = np.asarray(generate_waveform_data(arguments, sampling_rate=1e9), dtype=complex)
            if values.shape != (count,) or not np.isfinite(values).all():
                raise LabError(f"{what}: the waveform function did not return one finite sample per nanosecond")
            extra = 0.0
            if "phase" in arguments and not self.phase_in_waveform(arguments["wf_func"]):
                extra = _value(arguments["phase"], f"the phase of {what}")
            peak = values[int(np.argmax(np.abs(values)))]
            if peak == 0:
                self.cache[key] = (self.add(np.zeros(count)), None, 0.0, 0.0)
            elif not values.imag.any():
                # A real envelope keeps its sign in the gain.
                self.cache[key] = (self.add(np.round(values.real/peak.real, 12)), None, float(peak.real), extra)
            else:
                turned = values*np.exp(-1j*np.angle(peak))
                scale = float(np.abs(turned).max())
                if np.abs(turned.imag).max() <= 1e-9*scale:
                    # One real shape played at a phase: the phase goes to the play event.
                    self.cache[key] = (self.add(np.round(turned.real/scale, 12)), None, scale,
                                       float(np.rad2deg(np.angle(peak))) + extra)
                else:
                    self.cache[key] = (self.add(np.round(values.real/scale, 12)), self.add(np.round(values.imag/scale, 12)),
                                       scale, extra)
        wf, wf_q, gain, phase = self.cache[key]
        event = {"t": t_ns, "op": "play", "port": port, "clock": clock, "wf": wf, "gain": gain, "phase_deg": phase,
                 "duration_ns": count}
        if wf_q is not None:
            event["wf_q"] = wf_q
        return event


def _entries(info):
    """The pulse_info or acquisition_info of an operation as a list: the library holds one or several."""
    if not info:
        return []
    return list(info) if isinstance(info, (list, tuple)) else [info]


def _length_ns(operation):
    """The time one pass of an operation takes [ns], from the timing table of the schedules in it."""
    if isinstance(operation, TimeableScheduleBase):
        end = 0
        for schedulable in operation.schedulables.values():
            inner = operation.operations[schedulable["operation_id"]]
            end = max(end, _ns(schedulable["abs_time"], "a start time") + _length_ns(inner))
        return end
    if isinstance(operation, LoopOperation):
        return int(operation.repetitions)*_length_ns(operation.body)
    return _ns(operation.duration, f"the duration of {type(operation).__name__}")


def _coords_key(label, coords):
    return repr(label), tuple(sorted((str(k), repr(float(v)) if _number(v) else repr(v)) for k, v in coords.items()))


def extract_events(timed, repetitions, experiment, lo_hz, clock_hz, cell=None, dc_a=None):
    """The event list (schema chipcal.events/1) of a schedule, and its acquisitions.

    ``timed`` is the schedule at device level with its timing set: gates are pulses, and every loop whose
    variable changes something has been written out, one pass per value, so no variable is left in it. A loop
    that only repeats its body is one ``loop`` event. Everything the schedule holds is either written into the
    event list or refused here with a ``LabError``; nothing is dropped. ``lo_hz`` gives the LO of the outputs the
    schedule uses and ``clock_hz`` the frequency of every clock it may name.

    The second value lists the acquisitions in the order the instrument executes them in one repetition: the
    event, the label and coords the schedule gave it, whether each repetition is kept (single shots) and how
    often a repeating loop around it runs."""
    waves, clocks, acquired = _Waveforms(), set(), []

    def merged(events):
        """Resets of several qubits at the same time are one reset."""
        out, resets = [], {}
        for event in events:
            if event["op"] == "reset":
                first = resets.setdefault((event["t"], event["duration_ns"]), event)
                if first is not event:
                    first["qubits"] += [q for q in event["qubits"] if q not in first["qubits"]]
                    continue
            out.append(event)
        return out

    def leaf(operation, at, inner, origin):
        events = []
        name = type(operation).__name__
        data = operation.data
        for pulse in _entries(data.get("pulse_info")):
            port, clock = pulse.get("port"), pulse.get("clock")
            if pulse.get(RESET_TAG) is not None:
                events.append({"t": at, "op": "reset", "qubits": [pulse[RESET_TAG]],
                               "duration_ns": _ns(pulse["duration"], "the duration of a reset")})
                continue
            if pulse.get("clock_freq_new") is not None:
                events.append({"t": at, "op": "set_freq", "clock": clock,
                               "hz": _value(pulse["clock_freq_new"], f"the new frequency of {clock}")})
            elif pulse.get("phase_shift") is not None:
                events.append({"t": at, "op": "shift_phase", "clock": clock,
                               "deg": _value(pulse["phase_shift"], f"the phase shift of {clock}")})
            elif pulse.get("reset_clock_phase"):
                events.append({"t": at, "op": "reset_phase", "clock": clock})
            elif "offset_path_I" in pulse:
                events.append({"t": at, "op": "offset", "port": port, "clock": clock,
                               "i": _value(pulse["offset_path_I"], f"the offset on {port}"),
                               "q": _value(pulse["offset_path_Q"], f"the offset on {port}")})
            elif pulse.get("wf_func") is not None and port is not None:
                event = waves.play(pulse, at, port, clock, f"a pulse on {port}")
                if pulse.get(GATE_TAG) is not None:
                    event["gate"] = dict(pulse[GATE_TAG])
                events.append(event)
            elif port is None and pulse.get("wf_func") is None:
                continue                                             # an idle: time passes, nothing plays
            else:
                raise LabError(f"{name}: an operation of this kind is not available in the lab")
            if clock is not None:
                clocks.add(clock)
        for acquisition in _entries(data.get("acquisition_info")):
            if acquisition.get("protocol") != "SSBIntegrationComplex":
                raise LabError(f"acquisition protocol {acquisition.get('protocol')!r} is not available: the lab "
                               "integrates the readout signal (IQIntegration, the default of Measure)")
            mode = acquisition.get("bin_mode")
            single = not acquisition.get("average_segment_repetitions", True) or mode is BinMode.APPEND
            if mode not in (BinMode.AVERAGE_APPEND, BinMode.AVERAGE, BinMode.APPEND):
                raise LabError(f"bin mode {getattr(mode, 'value', mode)!r} is not available: the lab returns averaged "
                               "bins, or single shots with average_segment_repetitions=False")
            clocks.add(acquisition["clock"])
            event = {"t": at, "op": "acquire", "port": acquisition["port"], "clock": acquisition["clock"],
                     "duration_ns": _ns(acquisition["duration"], "an integration time"),
                     "channel": None, "index": None, "protocol": "ssb", "bin_mode": "append" if single else "average"}
            events.append(event)
            acquired.append({"event": event, "at": origin + at, "label": acquisition.get("acq_label"),
                             "coords": dict(acquisition.get("coords") or {}), "single": single, "inner": inner})
        if not data.get("pulse_info") and not data.get("acquisition_info"):
            raise LabError(f"{name}: an operation of this kind is not available in the lab")
        return events

    def emit(operation, at, inner, origin):
        """The events of one operation that starts ``at`` ns into its block; ``origin`` is where the block starts
        in the schedule (its first pass), ``inner`` how often the repeating loops around it run."""
        if isinstance(operation, TimeableScheduleBase):
            if operation is not timed and operation.data.get("repetitions", 1) != 1:
                raise LabError("a schedule inside a schedule has its own repetitions: use a loop to repeat a block")
            events = []
            for schedulable in operation.schedulables.values():
                inside = operation.operations[schedulable["operation_id"]]
                events += emit(inside, at + _ns(schedulable["abs_time"], "a start time"), inner, origin)
            return events
        if isinstance(operation, LoopOperation):
            count = int(operation.repetitions)
            body = merged(emit(operation.body, 0, inner*count, origin + at))
            return [{"t": at, "op": "loop", "repetitions": count,
                     "duration_ns": _length_ns(operation.body), "body": body}]
        if getattr(operation, "is_control_flow", False):
            raise LabError(f"{type(operation).__name__}: only loops are available as control flow")
        return leaf(operation, at, inner, origin)

    events = merged(emit(timed, 0, 1, 0))
    # Number the acquisitions: one channel per (label, readout line), the index counts in the order of execution.
    acquired.sort(key=lambda a: a["at"])
    channels, counts = {}, {}
    for one in acquired:
        port = one["event"]["port"]
        channel = channels.setdefault((repr(one["label"]), port), len(channels))
        one["event"]["channel"], one["event"]["index"] = channel, counts.get(channel, 0)
        counts[channel] = one["event"]["index"] + 1
    document = {"schema": SCHEMA, "experiment": experiment, "repetitions": int(repetitions),
                "duration_ns": _length_ns(timed),
                "settings": {"lo_hz": {name: float(hz) for name, hz in sorted(lo_hz.items())}},
                "clocks_hz": {name: float(clock_hz[name]) for name in sorted(clocks) if name in clock_hz},
                "waveforms": waves.table, "events": events}
    if cell is not None:
        document["cell"] = cell
    if dc_a is not None:
        document["settings"]["dc_a"] = dc_a
    return document, acquired


def _mark_loops(operation):
    """Mark every loop whose variable is used in its body to be written out, one pass per value. A loop whose
    body is the same in every pass (``Schedule.repeat``) stays a loop."""
    if isinstance(operation, TimeableScheduleBase):
        for inner in operation.operations.values():
            _mark_loops(inner)
    elif isinstance(operation, LoopOperation):
        _mark_loops(operation.body)
        if operation.domain:
            first = {variable: domain[0] for variable, domain in unpack_complex_variables(operation.domain).items()}
            if operation.body.substitute(first) is not operation.body:
                operation.data["control_flow_info"]["strategy"] = LoopStrategy.UNROLLED
    elif getattr(operation, "body", None) is not None:
        _mark_loops(operation.body)


def _clock_frequencies(schedule, config):
    """The frequency of every clock, as the compiler resolves it: a clock resource of the schedule, else the
    device's value."""
    found = {}

    def collect(operation):
        if isinstance(operation, TimeableScheduleBase):
            for inner in operation.operations.values():
                collect(inner)
            for clock, resource in operation.resources.items():
                if "freq" in resource and _number(resource["freq"]):
                    found.setdefault(clock, float(resource["freq"]))
        elif getattr(operation, "body", None) is not None:
            collect(operation.body)
    collect(schedule)
    for clock, hz in config.device_compilation_config.clocks.items():
        if _number(hz) and math.isfinite(hz):
            found.setdefault(clock, float(hz))
    return found


def _tagged_rotation(factory, name, qubit):
    """The element's pulse factory for a rotation, with the gate's identity written next to the pulse.

    The lab's single-qubit gates are its own calibrated rotations: only the angles belong to the schedule. A gate
    whose pulse was changed (a device override, or another value in the device element) would still be played
    as the calibrated rotation, so it is refused here."""
    fixed = {"amp180": AMP180, "duration": GATE_S, "beta": 0.0, "port": f"{qubit}:mw",
             "clock": f"{qubit}.{'12' if name == 'rxy12' else '01'}"}

    def tagged(**arguments):
        operation = factory(**arguments)
        theta, phi = arguments.get("theta"), arguments.get("phi")
        if not _number(theta) or not _number(phi):
            raise LabError(f"a gate on {qubit}: theta and phi must be numbers by the time the gate is played")
        changed = {key: arguments[key] for key, value in fixed.items()
                   if key in arguments and arguments[key] != value}
        if changed:
            raise LabError(f"a gate on {qubit} with {changed}: the lab plays its own calibrated {round(GATE_S*1e9)} ns "
                           "rotations, and a gate's amp180, beta, duration, port and clock are fixed. Choose the "
                           "rotation with Rxy(theta, phi, qubit); a pulse of your own (SquarePulse, DRAGPulse, ...) "
                           "can be played in a 'discovery' or 'spectroscopy' experiment")
        operation.data["pulse_info"][GATE_TAG] = {"name": name, "qubit": qubit, "theta_deg": float(theta),
                                                  "phi_deg": float(phi)}
        return operation
    return tagged


def _tagged_reset(factory, qubit):
    def tagged(**arguments):
        operation = factory(**arguments)
        operation.data["pulse_info"][RESET_TAG] = qubit
        return operation
    return tagged


OLD_ARGUMENTS = {
    "acq_index": "an acquisition is told apart by its coords, e.g. Measure(q, coords={'point': k})",
    "acq_channel": "an acquisition is named by acq_label; the label of Measure is the qubit's name",
    "bin_mode": "averaging over the repetitions is the default; single shots are Measure(q, "
                "average_segment_repetitions=False)",
}


def _check_overrides(operation, elements):
    """Refuse a gate with a keyword its pulse factory does not take. The compiler ignores such a keyword without
    a word, and code written for quantify-scheduler passes ``acq_index=`` and ``bin_mode=`` to ``Measure``."""
    if isinstance(operation, TimeableScheduleBase):
        for inner in operation.operations.values():
            _check_overrides(inner, elements)
        return
    if getattr(operation, "body", None) is not None:
        _check_overrides(operation.body, elements)
        return
    gate = operation.data.get("gate_info") or {}
    overrides = gate.get("device_overrides") or {}
    for qubit in gate.get("device_elements") or () if overrides else ():
        entry = (elements.get(qubit) or {}).get(gate.get("operation_type"))
        if entry is None:
            continue
        unknown = [key for key in overrides if key not in entry.factory_kwargs]
        if unknown:
            known = ", ".join(sorted(entry.factory_kwargs))
            hint = "; ".join(f"{key}: {OLD_ARGUMENTS[key]}" for key in unknown if key in OLD_ARGUMENTS)
            raise LabError(f"{gate.get('operation_type')} on {qubit} does not take {', '.join(unknown)}: qblox-scheduler "
                           f"would ignore it without a word. {hint + '. ' if hint else ''}It takes: {known}")


def _hardware_bins(mapping):
    """The (label, acquisition index) that the instrument's software reads from each bin of one sequencer: the
    same walk over the compiler's acquisition tree as the InstrumentCoordinator's."""
    found = {}

    def walk(node, position, offset):
        if hasattr(node, "children"):
            appended = node.repetitions if node.repetitions is not None and node.bin_mode is BinMode.APPEND else 1
            for step in range(appended):
                for child in node.children:
                    position = walk(child, position, appended*offset + step)
            return position
        found[position] = (node.acq_label, node.acq_index.acq_index[offset])
        return position + 1

    indices = set()
    for binned in mapping.binned:
        indices.add(binned.qblox_acq_index)
        walk(binned.tree, binned.qblox_acq_bin_offset, 0)
    return indices, found


def _same_coords(mine, theirs):
    if set(map(str, mine)) != set(map(str, theirs)):
        return False
    theirs = {str(k): v for k, v in theirs.items()}
    for key, value in mine.items():
        other = theirs[str(key)]
        if _number(value) and _number(other):
            if not math.isclose(float(value), float(other), rel_tol=1e-9, abs_tol=1e-12):
                return False
        elif value != other:
            return False
    return True


# ---------------------------------------------------------------------------------------------------------------
# The lab.
class Lab:
    """The lab as the agent's code sees it."""

    Rejected, Failed, EpisodeOver, LabError = Rejected, Failed, EpisodeOver, LabError

    def __init__(self, channel, state):
        self._channel = channel
        self._known = state
        self.qubits = list(state["qubits"])
        self.couplers = {c["label"]: (c["control"], c["target"]) for c in state["couplers"]}
        self.lo = {name: float(hz) for name, hz in state["lo_hz"].items()}
        self.last_reply = None
        self._slot, slot = {}, 0
        for qubit in self.qubits:
            self._slot[f"{qubit}:mw"] = slot = slot + 1
        for coupler in self.couplers:
            self._slot[f"{coupler}:fl"] = slot = slot + 1
        for qubit in self.qubits:
            self._slot[f"{qubit}:res"] = slot = slot + 1
        if slot > 20:
            raise LabError("this chip needs more modules than one Cluster holds")
        readout = {self._slot[f"{q}:res"] for q in self.qubits}
        self.cluster = Cluster(CLUSTER, dummy_cfg={s: ClusterType.CLUSTER_QRM_RF if s in readout else ClusterType.CLUSTER_QCM_RF
                                                   for s in self._slot.values()})
        self.ic = InstrumentCoordinator("ic", add_default_generic_icc=False)
        self.ic.add_component(ClusterComponent(self.cluster))
        self.compiler = SerialCompiler("compiler")
        self.device = QuantumDevice("chip")
        for qubit in self.qubits:
            element = BasicTransmonElement(qubit)
            element.rxy.amp180 = AMP180
            element.rxy.duration = GATE_S
            element.measure.pulse_amp = READOUT_AMP
            element.measure.pulse_duration = READOUT_S
            element.measure.integration_time = INTEGRATION_S
            element.measure.acq_delay = ACQ_DELAY_S
            element.measure.acq_label = qubit
            element.reset.duration = RESET_S
            self.device.add_element(element)
        self.device.instr_instrument_coordinator = self.ic
        self._apply(state)

    # ------------------------------------------------------------------ what is known
    def _apply(self, state):
        """Put the lab's committed frequencies (else the design values) into the device."""
        self._known = state
        for qubit in self.qubits:
            element = self.device.get_element(qubit)
            known = {**state["design_frequencies_hz"][qubit], **state["committed_frequencies_hz"].get(qubit, {})}
            element.clock_freqs.readout = float(known["readout"])
            element.clock_freqs.f01 = float(known["f01"])
            element.clock_freqs.f12 = float(known["f12"])

    def _port_output(self, port):
        label, family = port.split(":")
        return {"mw": "drive", "res": "readout", "fl": "flux"}[family] + ":" + label

    def hardware_config(self):
        """The Qblox hardware configuration of this lab: one RF module per line, each with its own LO."""
        modules, graph, modulation = {}, [], {}
        for port, slot in self._slot.items():
            modules[str(slot)] = {"instrument_type": "QRM_RF" if port.endswith(":res") else "QCM_RF"}
            graph.append([f"{CLUSTER}.module{slot}.complex_output_0", port])
            label, family = port.split(":")
            for clock in {"mw": ("01", "12"), "res": ("ro",), "fl": ("cz",)}[family]:
                modulation[f"{port}-{label}.{clock}"] = {"lo_freq": self.lo[self._port_output(port)]}
        return {"config_type": "QbloxHardwareCompilationConfig",
                "hardware_description": {CLUSTER: {"instrument_type": "Cluster", "ref": "internal", "modules": modules}},
                "hardware_options": {"modulation_frequencies": modulation},
                "connectivity": {"graph": graph}}

    def set_lo(self, output, hz):
        """Set the LO of one output: 'readout:q0', 'drive:q0' or 'flux:c0'. It moves with the next run that uses it."""
        if output not in self.lo:
            raise LabError(f"{output!r} is not an output of this lab; it has {sorted(self.lo)}")
        self.lo[output] = float(hz)

    # ------------------------------------------------------------------ the protocol
    def _request(self, body):
        reply = self._channel.request(body)
        self.last_reply = reply
        if reply.get("rejected"):
            raise Rejected(reply.get("error", "refused"))
        if reply.get("failed"):
            raise Failed(reply.get("error", "no data"))
        if not reply.get("ok"):
            raise EpisodeOver(reply.get("error", "the episode is over"))
        return reply

    def state(self):
        """The lab's public state: labels, design and committed frequencies, LOs, commits, time and turns left."""
        reply = self._request({"op": "state"})
        state = {k: v for k, v in reply.items() if k not in ("ok", "op")}
        self._apply(state)
        return state

    def commit_frequency(self, qubit, transition, frequency_hz):
        """Commit a discovered frequency: transition 'readout', 'f01' or 'f12'. The device's clock follows."""
        reply = self._request({"op": "commit_frequency", "qubit": qubit, "transition": transition,
                               "frequency_hz": float(frequency_hz)})
        setattr(self.device.get_element(qubit).clock_freqs, transition, float(frequency_hz))
        return reply

    def commit(self, coupler, param, value):
        """Commit one value of a coupler's gate: parking_current [A], cz_pulse_frequency [Hz], cz_pulse_amplitude,
        cz_pulse_duration [s], or a local phase."""
        return self._request({"op": "commit", "coupler": coupler, "param": param, "value": float(value)})

    def benchmark(self, coupler):
        """The lab's interleaved randomized benchmarking of the coupler's committed gate."""
        return self._request({"op": "benchmark", "coupler": coupler})

    def stop(self):
        """End the episode. The committed values are scored."""
        return self._request({"op": "stop"})

    # ------------------------------------------------------------------ schedules
    def compilation_config(self, tagged=False):
        """The device and hardware configuration the schedules are compiled with. ``tagged`` gives the copy this
        client reads the event list with: the same pulses, each gate's identity written next to its pulse."""
        self.device.hardware_config = self.hardware_config()
        config = self.device.generate_compilation_config()
        elements = config.device_compilation_config.elements
        for qubit in self.qubits:
            element = self.device.get_element(qubit)
            elements[qubit]["Rxy12"] = OperationCompilationConfig(
                factory_func=pulse_factories.rxy_drag_pulse,
                factory_kwargs={"amp180": element.rxy.amp180, "beta": 0.0, "port": element.ports.microwave,
                                "clock": f"{qubit}.12", "duration": element.rxy.duration},
                gate_info_factory_kwargs=["theta", "phi"])
            if tagged:
                for name in ROTATIONS + ("Rxy12",):
                    entry = elements[qubit][name]
                    elements[qubit][name] = entry.model_copy(update={"factory_func": _tagged_rotation(
                        entry.factory_func, "rxy12" if name == "Rxy12" else "rxy", qubit)})
                entry = elements[qubit]["reset"]
                elements[qubit]["reset"] = entry.model_copy(update={"factory_func": _tagged_reset(entry.factory_func, qubit)})
        return config

    def _timeable(self, schedule):
        """The one real-time program of a schedule."""
        if isinstance(schedule, CompiledSchedule):
            raise LabError("lab.run takes the schedule itself, not a compiled schedule")
        if isinstance(schedule, TimeableSchedule):
            return schedule
        if not isinstance(schedule, Schedule):
            raise LabError(f"lab.run takes a qblox_scheduler Schedule, not {type(schedule).__name__}")
        segments = schedule._unrolled_segments()
        if not segments:
            raise LabError("the schedule is empty")
        if len(segments) != 1 or not isinstance(segments[0], TimeableSchedule):
            raise LabError(f"the schedule is cut into {len(segments)} parts that the instrument would run one after "
                           "another (a loop with rel_time=None, a loop that sets a parameter, or a very long "
                           "schedule). The lab runs one real-time program per lab.run: keep the loops inside one "
                           "schedule, or give each part its own lab.run")
        if not schedule._uses_timeable_repetitions and schedule._repetitions != 1:
            # The library moves the repetitions out of the program once something was added with rel_time=None,
            # and then runs the program once, whatever was asked for.
            raise LabError(f"the schedule asks for {schedule._repetitions} repetitions but they do not reach the "
                           "instrument: something was added with rel_time=None, which lets the instrument software "
                           "cut the schedule there and run each part once. Leave rel_time at its default (0) so "
                           "that the schedule is one real-time program")
        return segments[0]

    def _compiled(self, timeable):
        """The schedule compiled for the lab's Cluster. Where the library's own advice does not hold in this lab,
        its error is passed on with what does."""
        try:
            return self.compiler.compile(timeable, config=self.compilation_config())
        except ValueError as error:
            if "exceeds the maximum supported number of instructions" not in str(error):
                raise
            raise LabError("the schedule compiles into a longer program than a sequencer of the Cluster holds. A "
                           "sweep written out point by point grows by about ten instructions per point; written "
                           "as a real-time loop (with schedule.loop(linspace(...)) as x:) it stays a few dozen "
                           "instructions long at any number of points. rel_time=None, which the message above "
                           "suggests, is not available in this lab: it cuts the schedule into parts") from error

    def compile(self, schedule):
        """Compile a schedule for the lab's Cluster. Costs nothing."""
        return self._compiled(self._timeable(schedule))

    def _device_level(self, timeable):
        """A copy of the schedule at device level with its timing set and its loops written out: the compiler's
        own device-level passes, with every loop that changes something marked to be unrolled first. The pass
        that turns the repetitions into a loop is left out; the repetitions go into the event list as a number."""
        config = self.compilation_config(tagged=True)
        passes = config.device_compilation_config.compilation_passes
        if tuple(step.name for step in passes) != DEVICE_PASSES:
            raise LabError("this client was written for other compilation passes than the installed qblox-scheduler has")
        _check_overrides(timeable, config.device_compilation_config.elements)
        work = copy.deepcopy(timeable)
        _mark_loops(work)
        for step in passes:
            if step.name != "schedule_repetitions_to_loop":
                work = step.compilation_func(schedule=work, config=config)
        return work, _clock_frequencies(work, config)

    def _used_lo(self, compiled):
        """The LO of every output the compiled program uses, as the instrument would be set."""
        slots, out = {slot: port for port, slot in self._slot.items()}, {}
        for name, module in compiled.compiled_instructions.get(CLUSTER, {}).items():
            if not isinstance(module, dict) or "sequencers" not in module:
                continue
            settings = module["settings"] if isinstance(module["settings"], dict) else vars(module["settings"])
            port = slots[int(name.rsplit("module", 1)[1])]
            if settings.get("lo0_freq") is not None:
                out[self._port_output(port)] = float(settings["lo0_freq"])
        return out

    def _plan(self, schedule, experiment, coupler, dc_currents):
        if experiment not in EXPERIMENTS:
            raise LabError(f"experiment must be one of {list(EXPERIMENTS)}")
        timeable = self._timeable(schedule)
        compiled = self._compiled(timeable)
        timed, clock_hz = self._device_level(timeable)
        dc = None
        if dc_currents is not None:
            values = [float(x) for x in np.atleast_1d(np.asarray(dc_currents, dtype=float))]
            dc = {coupler: values}
        document, acquired = extract_events(timed, timeable.data.get("repetitions", 1), experiment,
                                            self._used_lo(compiled), clock_hz, cell=coupler, dc_a=dc)
        return document, compiled, self._bins(compiled, document, acquired)

    def events(self, schedule, experiment, coupler=None, dc_currents=None):
        """The event list the lab would receive for this schedule (and the compiled schedule). Costs nothing."""
        document, compiled, _ = self._plan(schedule, experiment, coupler, dc_currents)
        return document, compiled

    def run(self, schedule, experiment, coupler=None, dc_currents=None):
        """Run a schedule in the lab and return its acquisitions as the instrument's software returns them.

        ``experiment`` names what the lab is asked to simulate: 'discovery' (a first-light scan of one qubit),
        'spectroscopy', 'relaxation' or 'gates' (the last three on the cell of ``coupler``). ``dc_currents`` is
        one DC current [A] or a list of them for the coupler's flux line; the schedule is run once per current
        and a list of datasets is returned. Without it the committed parking current is used.

        The dataset is the one ``HardwareAgent.run`` returns: one variable per acquisition label (the qubit's
        name for ``Measure``), along ``acq_index_<labels>``, with the ``coords`` the schedule gave."""
        document, compiled, layout = self._plan(schedule, experiment, coupler, dc_currents)
        self.ic.prepare(compiled)                 # the driver checks every setting before the lab is asked
        self.ic.stop()
        reply = self._request({"op": "run", "events": document})
        datasets = [self._through_the_cluster(compiled, layout, bins) for bins in reply["bins"]]
        return datasets if dc_currents is not None and np.ndim(dc_currents) else datasets[0]

    def _bins(self, compiled, document, acquired):
        """Where each acquisition of the event list sits in the instrument's memory: for every sequencer that
        acquires, its slot, number, acquisition index, number of bins, and per bin the acquisition and the
        repetition it holds (None for an averaged bin).

        The compiler's own tables say which bin its software reads for which label, index and coords. They are
        checked against the event list here, so that a schedule the two would read differently is refused before
        the lab is asked."""
        repetitions = document["repetitions"]
        ports = {slot: port for port, slot in self._slot.items()}
        program = compiled.compiled_instructions.get(CLUSTER, {})
        labels = program.get("acq_labels_data") or {}
        seen = {}
        for one in acquired:
            key = _coords_key(one["label"], one["coords"])
            if key in seen:
                raise LabError(f"two acquisitions with label {one['label']!r} have the same coords {one['coords']!r}: "
                               "the instrument's software would average them into one value. Give every "
                               "acquisition its own coords: inside `with schedule.loop(...) as f:` write "
                               "Measure(q, coords={'frequency': f}), in a Python loop Measure(q, coords={'point': k}). "
                               "To average, use the schedule's repetitions")
            seen[key] = one
        layout, placed = [], 0
        for name, module in program.items():
            if not isinstance(module, dict) or not module.get("acq_hardware_mapping"):
                continue
            slot = int(name.rsplit("module", 1)[1])
            mine = [one for one in acquired if one["event"]["port"] == ports[slot]]
            used = [(sequencer, mapping) for sequencer, mapping in module["acq_hardware_mapping"].items()
                    if mapping.binned or mapping.non_binned or mapping.timetagtrace]
            if not used:
                continue
            if len(used) > 1 or used[0][1].non_binned or used[0][1].timetagtrace:
                raise LabError(f"port {ports[slot]}: the lab reads one integrated signal per readout line")
            sequencer, mapping = used[0]
            indices, found = _hardware_bins(mapping)
            sequence = module["sequencers"][sequencer]
            sequence = sequence if isinstance(sequence, dict) else vars(sequence)
            declared = (sequence.get("sequence") or {}).get("acquisitions") or {}
            if len(indices) != 1 or sorted(found) != list(range(len(found))):
                raise LabError(f"port {ports[slot]}: the compiled acquisition memory is not one run of bins")
            index = indices.pop()
            total = declared[str(index)]["num_bins"]
            single = bool(mine) and mine[0]["single"]
            if any(one["single"] != single for one in mine):
                raise LabError(f"port {ports[slot]}: averaged acquisitions and single shots "
                               "(average_segment_repetitions=False) cannot be mixed on one readout line")
            expected = len(mine)*(repetitions if single else 1)
            if not mine or len(found) != expected or total < len(found):
                raise LabError(
                    f"port {ports[slot]}: the schedule makes {len(mine)} acquisitions in one repetition but the "
                    f"compiled program keeps {len(found)//(repetitions if single else 1) if found else 0} values. "
                    "An acquisition inside a loop is kept per pass only when the loop's variable is in its coords: "
                    "write Measure(q, coords={'frequency': f}) inside `with schedule.loop(...) as f:`; without it "
                    "the instrument averages all passes of the loop into one value")
            bins = []
            for position in range(len(found)):
                label, acq_index = found[position]
                one, repetition = mine[position % len(mine)], position // len(mine)
                theirs = dict(labels[label].coords.get(acq_index, {})) if label in labels else None
                wanted = {**one["coords"], **({"repetition": repetition} if single else {})}
                if label != one["label"] or theirs is None or not _same_coords(wanted, theirs):
                    raise LabError(f"port {ports[slot]}: the compiled program reads bin {position} as {label!r} "
                                   f"{theirs!r}, the schedule's order gives {one['label']!r} {wanted!r}; this "
                                   "schedule cannot be run in the lab")
                bins.append((one, repetition if single else None))
            layout.append({"slot": slot, "sequencer": int(sequencer.replace("seq", "")), "index": str(index),
                           "total": total, "bins": bins})
            placed += len(mine)
        if placed != len(acquired):
            raise LabError("an acquisition of the schedule is not in the compiled program")
        return layout

    def _through_the_cluster(self, compiled, layout, bins):
        """Write one pass of bins into the dummy Cluster and read it back as the instrument's dataset."""
        values = {(b[0], b[1]): b[2:] for b in bins}
        for sequencer in layout:
            data = [DummyBinnedAcquisitionData(data=(0.0, 0.0), thres=0, avg_cnt=1) for _ in range(sequencer["total"])]
            for position, (one, repetition) in enumerate(sequencer["bins"]):
                event = one["event"]
                i, q = values[event["channel"], event["index"]]
                scale = event["duration_ns"]
                if repetition is None:
                    shots = 1
                else:
                    # Single shots come back in the order they were taken: repetition by repetition, and within
                    # one the passes of a repeating loop, which the instrument averages.
                    inner = one["inner"]
                    i = float(np.mean(i[repetition*inner:(repetition + 1)*inner]))
                    q = float(np.mean(q[repetition*inner:(repetition + 1)*inner]))
                    shots = inner
                data[position] = DummyBinnedAcquisitionData(data=(i*scale, q*scale), thres=0, avg_cnt=shots)
            self.cluster.set_dummy_binned_acquisition_data(slot_idx=sequencer["slot"], sequencer=sequencer["sequencer"],
                                                           acq_index_name=sequencer["index"], data=data)
        self.ic.prepare(compiled)
        self.ic.start()
        self.ic.wait_done(timeout_sec=30)
        dataset = self.ic.retrieve_acquisition(average_acq_same_coords=False)
        self.ic.stop()
        # From here on what HardwareAgent.run does with the instrument's dataset, in its order.
        dataset = concat_acq_data([Dataset(), dataset])
        HardwareAgent._change_acq_protocol_attribute(dataset)
        return average_acq_same_coords(dataset)


# ---------------------------------------------------------------------------------------------------------------
# The reference material.
class Reference:
    """A reader for the reference material of this sandbox (see README.md in it). The sandbox has Python and no
    shell tools, so this stands in for ls, find, grep and cat. Every method but ``text`` prints.

    Paths are relative to the material's folder. ``installed/<package>`` is the source of an installed package."""

    PACKAGES = ("qblox_scheduler", "qblox_applications")
    TEXT_LIMIT = 2 << 20

    def __init__(self, home=REFERENCE_HOME):
        self.home = os.path.realpath(home)
        self._installed = {}
        for name in self.PACKAGES:
            spec = importlib.util.find_spec(name)
            if spec is not None and spec.submodule_search_locations:
                self._installed[name] = os.path.realpath(list(spec.submodule_search_locations)[0])

    def __repr__(self):
        return f"Reference({self.home!r}): ref.ls(), ref.find(text), ref.grep(pattern, path), ref.read(path), ref.text(path)"

    def _where(self, path):
        """(the folder a path is under, the absolute path); the top of ``installed`` has no folder of its own."""
        parts = [part for part in str(path).replace("\\", "/").split("/") if part not in ("", ".")]
        if parts[:1] == ["installed"]:
            if len(parts) == 1:
                return None, None
            if parts[1] not in self._installed:
                raise LabError(f"installed/{parts[1]} is not there; there are {sorted(self._installed)}")
            root, parts = self._installed[parts[1]], parts[2:]
        else:
            root = self.home
        full = os.path.realpath(os.path.join(root, *parts))
        if full != root and not full.startswith(root + os.sep):
            raise LabError(f"{path!r} is outside the reference material")
        if not os.path.exists(full):
            raise LabError(f"{path!r} is not in the reference material; ref.ls() shows what is")
        return root, full

    def _name(self, root, full):
        relative = os.path.relpath(full, root)
        if root != self.home:
            package = next(name for name, where in self._installed.items() if where == root)
            return f"installed/{package}" if relative == "." else f"installed/{package}/{relative}"
        return "" if relative == "." else relative

    def _files(self, path):
        """(name, absolute path) of every file below ``path``, in a fixed order."""
        root, full = self._where(path)
        if full is None:
            return [item for name in sorted(self._installed) for item in self._files(f"installed/{name}")]
        if os.path.isfile(full):
            return [(self._name(root, full), full)]
        found = []
        for folder, folders, files in os.walk(full):
            folders[:] = sorted(name for name in folders if name != "__pycache__")
            found += [(self._name(root, os.path.join(folder, name)), os.path.join(folder, name)) for name in sorted(files)]
        return found

    def _read(self, full):
        if os.path.getsize(full) > self.TEXT_LIMIT:
            return None
        with open(full, "rb") as handle:
            data = handle.read()
        if b"\0" in data[:4096]:
            return None
        return data.decode("utf-8", errors="replace")

    def ls(self, path=""):
        """Print what a folder holds: sub-folders with the number of files below them, files with their size."""
        root, full = self._where(path)
        if full is None:
            entries = [(name + "/", f"{len(self._files('installed/' + name))} files") for name in sorted(self._installed)]
        elif os.path.isfile(full):
            entries = [(os.path.basename(full), f"{os.path.getsize(full)} bytes")]
        else:
            entries = []
            for name in sorted(os.listdir(full)):
                inner = os.path.join(full, name)
                if name == "__pycache__":
                    continue
                if os.path.isdir(inner):
                    entries.append((name + "/", f"{sum(len(files) for _, _, files in os.walk(inner))} files"))
                else:
                    entries.append((name, f"{os.path.getsize(inner)} bytes"))
            if root == self.home and full == self.home and self._installed:
                entries.append(("installed/", "the source of " + ", ".join(sorted(self._installed))))
        width = max((len(name) for name, _ in entries), default=0)
        print("\n".join(f"{name:<{width}}  {note}" for name, note in entries) or "(empty)")

    def find(self, text, path="", limit=200):
        """Print the files below ``path`` whose path contains ``text`` (case ignored; * and ? are wildcards)."""
        wanted = str(text).lower()
        pattern = wanted if any(mark in wanted for mark in "*?[") else f"*{wanted}*"
        hits = [name for name, _ in self._files(path) if fnmatch.fnmatchcase(name.lower(), pattern)]
        print("\n".join(hits[:limit]) or "(no file matches)")
        if len(hits) > limit:
            print(f"... and {len(hits) - limit} more; narrow the text or the path")

    def grep(self, pattern, path="", context=0, ignore_case=True, limit=60, files="*"):
        """Print the lines below ``path`` that match the regular expression ``pattern``, as name:line: text.
        ``context`` adds that many lines before and after each; ``files`` is a wildcard on the file names
        ("*.md", "*measurement.py"); at most ``limit`` matches are printed and the rest are counted."""
        expression = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        shown, more, among = 0, 0, set()
        for name, full in self._files(path):
            if not fnmatch.fnmatchcase(os.path.basename(name), files):
                continue
            text = self._read(full)
            if text is None:
                continue
            lines = text.splitlines()
            last = -1
            for number, line in enumerate(lines):
                if not expression.search(line):
                    continue
                if shown >= limit:
                    more += 1
                    among.add(name)
                    continue
                shown += 1
                first = max(number - context, last + 1)
                for near in range(first, min(number + context, len(lines) - 1) + 1):
                    mark = ":" if near == number else "-"
                    print(f"{name}{mark}{near + 1}{mark} {lines[near][:240]}")
                last = min(number + context, len(lines) - 1)
        if not shown:
            print("(no line matches)")
        if more:
            print(f"... and {more} more matching lines in {len(among)} files; narrow the pattern, the path or files=")

    def read(self, path, start=1, lines=200):
        """Print ``lines`` lines of a file from line ``start`` on, numbered."""
        text = self.text(path).splitlines()
        first = max(int(start), 1)
        chosen = text[first - 1:first - 1 + int(lines)]
        print(f"{path}: lines {first} to {first + len(chosen) - 1} of {len(text)}")
        print("\n".join(f"{first + offset:5d}  {line}" for offset, line in enumerate(chosen)))

    def text(self, path):
        """The content of a file as a string."""
        root, full = self._where(path)
        if full is None or os.path.isdir(full):
            raise LabError(f"{path!r} is a folder; ref.ls({path!r}) lists it")
        content = self._read(full)
        if content is None:
            raise LabError(f"{path!r} is not a text file")
        return content


# ---------------------------------------------------------------------------------------------------------------
# The interpreter loop.
class _Capture(io.TextIOBase):
    """Collects what a cell prints, up to a limit."""

    def __init__(self, limit):
        self.limit, self.parts, self.size, self.truncated = limit, [], 0, False

    def writable(self):
        return True

    def write(self, text):
        text = str(text)
        room = self.limit - self.size
        if len(text) > room:
            self.truncated = True
            text = text[:max(room, 0)]
        self.parts.append(text)
        self.size += len(text)
        return len(text)

    def text(self):
        return "".join(self.parts)


_CAUSE = "The above exception was the direct cause of the following exception:"
_CONTEXT = "During handling of the above exception, another exception occurred:"


def _frames(error):
    """The traceback of one exception from the cell's own first line on; a long one keeps its two ends."""
    frames = traceback.extract_tb(error.__traceback__)
    first = next((n for n, frame in enumerate(frames) if frame.filename == "<cell>"), len(frames))
    lines = traceback.format_list(frames[first:])                # none for code that does not parse
    if len(lines) > 12:
        lines = lines[:4] + [f"  ... {len(lines) - 10} more frames ...\n"] + lines[-6:]
    return lines


def format_error(error, earlier=3):
    """What Python prints for an exception nobody caught, without the frames above the cell: first the exceptions
    that led to it, oldest first and joined by Python's own two sentences, then the exception itself. A library
    often says how to fix a failure in the exception it raised first."""
    chain, seen = [(error, None)], {id(error)}
    while len(chain) <= earlier:
        current = chain[-1][0]
        before, link = current.__cause__, _CAUSE
        if before is None and not current.__suppress_context__:
            before, link = current.__context__, _CONTEXT
        if before is None or id(before) in seen:
            break
        seen.add(id(before))
        chain.append((before, link))
    parts = []
    for index in range(len(chain) - 1, -1, -1):
        one, link = chain[index]
        lines = _frames(one)
        if lines or index == 0:
            parts.append("Traceback (most recent call last):\n" + "".join(lines))
        parts.append("".join(traceback.format_exception_only(type(one), one)))
        if index:
            parts.append(f"\n{link}\n\n")
    return "".join(parts)


def run_cell(code, namespace, limit):
    """Execute one piece of the agent's code like a notebook cell. Returns (ok, printed text, truncated)."""
    capture = _Capture(limit)
    saved = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = capture
    ok = True
    try:
        tree = ast.parse(code, "<cell>", "exec")
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        exec(compile(tree, "<cell>", "exec"), namespace)
        if last is not None:
            value = eval(compile(ast.Expression(last.value), "<cell>", "eval"), namespace)
            if value is not None:
                print(repr(value))
    except BaseException as error:                                        # noqa: BLE001 - the cell's own failure
        ok = False
        if isinstance(error, SystemExit) and not isinstance(error.code, str) and not error.code:
            ok = True
        else:
            capture.write(format_error(error))
    finally:
        sys.stdout, sys.stderr = saved
    return ok, capture.text(), capture.truncated


def main():
    channel = Channel()
    hello = channel.read()
    if hello is None or hello.get("t") != "hello":
        return
    lab = Lab(channel, hello["state"])
    module = sys.modules[__name__]
    module.lab, module.device = lab, lab.device
    namespace = {"__name__": "__main__", "lab": lab, "device": lab.device, "Rxy12": Rxy12, "np": np}
    if os.path.isfile(os.path.join(REFERENCE_HOME, "README.md")):
        namespace["ref"] = Reference()
    channel.write({"t": "ready", "client": VERSION})
    while True:
        message = channel.read()
        if message is None:
            return
        if message.get("t") != "exec":
            continue
        ok, text, truncated = run_cell(str(message.get("code", "")), namespace, int(message.get("output_chars", 20_000)))
        channel.write({"t": "done", "n": message.get("n"), "ok": ok, "output": text, "truncated": truncated})


if __name__ == "__main__":
    main()
