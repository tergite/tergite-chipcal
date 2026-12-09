"""The lab client: the agent's side of the schedule protocol. This file runs inside the sandbox.

It is one self-contained file. It imports the instrument stack (quantify-scheduler, qblox-instruments) and
nothing of the environment: the chip, its simulator and the score live in another process, and the only thing
exchanged with it is JSON, one line per message.

What it gives the agent's code:

    lab      the lab: run a schedule, commit values, benchmark, stop
    device   a quantify-scheduler QuantumDevice describing the chip as far as it is known
    Rxy12    a gate on the 1-2 transition, next to quantify's own Rxy / X / X90 / Y / Y90

``lab.run(schedule, experiment, ...)`` compiles the schedule with the real compiler for a (dummy) Qblox Cluster,
reduces the compiled schedule to an event list, sends it to the lab, writes the returned acquisition bins into
the dummy Cluster and reads them back through the InstrumentCoordinator, so the result is the dataset the same
code would get from the instrument.

Run as ``python -c "import chiplab; chiplab.main()"`` it is the sandbox's interpreter: it executes the code it
is sent in one persistent namespace and returns what the code printed.
"""
from __future__ import annotations

import ast
import io
import json
import math
import os
import select
import sys
import threading
import traceback
import warnings

VERSION = "chiplab/1"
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
from qblox_instruments import Cluster, ClusterType, DummyBinnedAcquisitionData                 # noqa: E402
from quantify_scheduler.backends import SerialCompiler                                          # noqa: E402
from quantify_scheduler.backends.graph_compilation import OperationCompilationConfig            # noqa: E402
from quantify_scheduler.backends.qblox.helpers import generate_waveform_data                    # noqa: E402
from quantify_scheduler.device_under_test.quantum_device import QuantumDevice                   # noqa: E402
from quantify_scheduler.device_under_test.transmon_element import BasicTransmonElement          # noqa: E402
from quantify_scheduler.instrument_coordinator import InstrumentCoordinator                     # noqa: E402
from quantify_scheduler.instrument_coordinator.components.qblox import ClusterComponent         # noqa: E402
from quantify_scheduler.operations import pulse_factories                                       # noqa: E402
from quantify_scheduler.operations.operation import Operation                                   # noqa: E402


class Rxy12(Operation):
    """A rotation between |1> and |2> of ``qubit``: ``theta`` degrees about the axis at ``phi`` degrees, played on
    the qubit's drive line at its 1-2 clock (``<qubit>.12``). The counterpart of quantify's ``Rxy``."""

    def __init__(self, theta: float, phi: float, qubit: str):
        super().__init__(f"Rxy12({float(theta):.8g}, {float(phi):.8g}, '{qubit}')")
        self.data["gate_info"] = {"unitary": None, "tex": r"$R_{xy}^{12}$", "plot_func": None, "qubits": [qubit],
                                  "operation_type": "Rxy12", "theta": float(theta), "phi": float(phi),
                                  "device_overrides": {}}
        self._update()

    def __str__(self):
        gate = self.data["gate_info"]
        return f"Rxy12(theta={gate['theta']!r}, phi={gate['phi']!r}, qubit={gate['qubits'][0]!r})"


def _ns(seconds, what):
    value = float(seconds)*1e9
    whole = round(value)
    if not math.isfinite(value) or abs(value - whole) > 1e-3:
        raise LabError(f"{what} ({seconds!r} s) is not on the 1 ns grid")
    return int(whole)


class _Waveforms:
    """The waveform table of one event list: unit-scale envelopes sampled on the 1 ns grid, each stored once."""

    def __init__(self):
        self.table, self.index, self.cache = [], {}, {}

    def add(self, samples):
        key = samples.tobytes()
        if key not in self.index:
            self.index[key] = len(self.table)
            self.table.append([float(x) for x in samples])
        return self.index[key]

    def play(self, pulse, t_ns, port, clock, what):
        """The play event of one pulse_info entry."""
        count = _ns(pulse["duration"], f"the duration of {what}")
        if count < 1:
            raise LabError(f"{what} has no duration")
        arguments = {k: v for k, v in pulse.items() if k not in ("t0", "port", "clock", "reference_magnitude")}
        key = repr(sorted((k, np.asarray(v).tobytes() if isinstance(v, (list, tuple, np.ndarray)) else repr(v))
                          for k, v in arguments.items()))
        if key not in self.cache:
            # The samples the Qblox backend would upload: one per nanosecond, the first at the start of the pulse.
            values = np.asarray(generate_waveform_data(pulse, sampling_rate=1e9), dtype=complex)
            if values.shape != (count,) or not np.isfinite(values).all():
                raise LabError(f"{what}: the waveform function did not return one finite sample per nanosecond")
            peak = values[int(np.argmax(np.abs(values)))]
            if peak == 0:
                self.cache[key] = (self.add(np.zeros(count)), None, 0.0, 0.0)
            elif not values.imag.any():
                # A real envelope keeps its sign in the gain.
                self.cache[key] = (self.add(np.round(values.real/peak.real, 12)), None, float(peak.real), 0.0)
            else:
                turned = values*np.exp(-1j*np.angle(peak))
                scale = float(np.abs(turned).max())
                if np.abs(turned.imag).max() <= 1e-9*scale:
                    # One real shape played at a phase: the phase goes to the play event.
                    self.cache[key] = (self.add(np.round(turned.real/scale, 12)), None, scale, float(np.rad2deg(np.angle(peak))))
                else:
                    self.cache[key] = (self.add(np.round(values.real/scale, 12)), self.add(np.round(values.imag/scale, 12)), scale, 0.0)
        wf, wf_q, gain, phase = self.cache[key]
        event = {"t": t_ns, "op": "play", "port": port, "clock": clock, "wf": wf, "gain": gain, "phase_deg": phase,
                 "duration_ns": count}
        if wf_q is not None:
            event["wf_q"] = wf_q
        return event


def _bin_mode(value):
    name = str(getattr(value, "value", value)).lower()
    if name not in ("average", "append"):
        raise LabError(f"bin mode {name!r} is not available: the lab returns averaged or single-shot (append) bins")
    return name


def _length(schedule):
    """The time one pass of a schedule takes [s], from its own timing table."""
    end = 0.0
    for schedulable in schedule.schedulables.values():
        operation = schedule.operations[schedulable["operation_id"]]
        flow = operation.data.get("control_flow_info") if not hasattr(operation, "schedulables") else None
        if hasattr(operation, "schedulables"):
            length = _length(operation)
        elif flow is not None and getattr(operation, "body", None) is not None and "repetitions" in flow:
            length = int(flow["repetitions"])*_length(operation.body)
        else:
            length = operation.duration
        end = max(end, schedulable["abs_time"] + length)
    return end


def extract_events(compiled, experiment, lo_hz, cell=None, dc_a=None):
    """The event list (schema chipcal.events/1) of a compiled schedule.

    Everything the compiled schedule holds is either written into the event list or refused here with a
    ``LabError``; nothing is dropped. ``lo_hz`` gives the LO of the outputs the schedule uses."""
    waves, clocks = _Waveforms(), set()

    def block(schedule):
        events = []
        for schedulable in schedule.schedulables.values():
            operation = schedule.operations[schedulable["operation_id"]]
            start = schedulable["abs_time"]
            if hasattr(operation, "schedulables"):                      # a nested schedule, such as a Measure
                if getattr(operation, "repetitions", 1) != 1:
                    raise LabError("a nested schedule with its own repetitions: use LoopOperation to repeat a block")
                for event in block(operation):
                    event["t"] += _ns(start, "a start time")
                    events.append(event)
                continue
            data = operation.data
            flow = data.get("control_flow_info")
            if flow is not None:
                if "repetitions" not in flow or getattr(operation, "body", None) is None:
                    raise LabError(f"{type(operation).__name__}: only LoopOperation is available as control flow")
                events.append({"t": _ns(start, "a start time"), "op": "loop", "repetitions": int(flow["repetitions"]),
                               "duration_ns": _ns(_length(operation.body), "the duration of a loop body"),
                               "body": block(operation.body)})
                continue
            gate = data.get("gate_info") or {}
            kind = gate.get("operation_type")
            if kind == "reset":
                length = max((p["duration"] for p in data.get("pulse_info", [])), default=0.0)
                events.append({"t": _ns(start, "a start time"), "op": "reset", "qubits": list(gate["qubits"]),
                               "duration_ns": _ns(length, "the duration of a reset")})
                continue
            tag = None
            if kind in ("Rxy", "Rxy12"):
                tag = {"name": "rxy" if kind == "Rxy" else "rxy12", "qubit": gate["qubits"][0],
                       "theta_deg": float(gate["theta"]), "phi_deg": float(gate["phi"])}
            for pulse in data.get("pulse_info", []):
                at = _ns(start + pulse.get("t0", 0.0), "a start time")
                port, clock = pulse.get("port"), pulse.get("clock")
                if pulse.get("clock_freq_new") is not None:
                    events.append({"t": at, "op": "set_freq", "clock": clock, "hz": float(pulse["clock_freq_new"])})
                elif pulse.get("phase_shift") is not None:
                    events.append({"t": at, "op": "shift_phase", "clock": clock, "deg": float(pulse["phase_shift"])})
                elif pulse.get("reset_clock_phase"):
                    events.append({"t": at, "op": "reset_phase", "clock": clock})
                elif "offset_path_I" in pulse:
                    events.append({"t": at, "op": "offset", "port": port, "clock": clock,
                                   "i": float(pulse["offset_path_I"]), "q": float(pulse["offset_path_Q"])})
                elif pulse.get("wf_func") is not None and port is not None:
                    event = waves.play(pulse, at, port, clock, f"a pulse on {port}")
                    if tag is not None:
                        event["gate"] = tag
                    events.append(event)
                elif port is None and pulse.get("wf_func") is None:
                    continue                                             # an idle: time passes, nothing plays
                else:
                    raise LabError(f"{type(operation).__name__}: an operation of this kind is not available in the lab")
                if clock is not None:
                    clocks.add(clock)
            for acquisition in data.get("acquisition_info", []):
                if acquisition.get("protocol") != "SSBIntegrationComplex":
                    raise LabError(f"acquisition protocol {acquisition.get('protocol')!r} is not available: the lab "
                                   "integrates the readout signal (SSBIntegrationComplex)")
                channel, index = acquisition["acq_channel"], acquisition["acq_index"]
                if type(channel) is not int or not isinstance(index, (int, np.integer)):
                    raise LabError("acquisition channels and indices are plain integers in the lab")
                clocks.add(acquisition["clock"])
                events.append({"t": _ns(start + acquisition.get("t0", 0.0), "a start time"), "op": "acquire",
                               "port": acquisition["port"], "clock": acquisition["clock"],
                               "duration_ns": _ns(acquisition["duration"], "an integration time"),
                               "channel": channel, "index": int(index), "protocol": "ssb",
                               "bin_mode": _bin_mode(acquisition["bin_mode"])})
        return events

    events = block(compiled)
    resources = compiled.resources
    document = {"schema": SCHEMA, "experiment": experiment, "repetitions": int(compiled.repetitions),
                "duration_ns": _ns(_length(compiled), "the duration of the schedule"),
                "settings": {"lo_hz": {name: float(hz) for name, hz in sorted(lo_hz.items())}},
                "clocks_hz": {name: float(resources[name]["freq"]) for name in sorted(clocks) if name in resources},
                "waveforms": waves.table, "events": events}
    if cell is not None:
        document["cell"] = cell
    if dc_a is not None:
        document["settings"]["dc_a"] = dc_a
    return document


def _acquisitions(events, repetitions):
    """Every acquisition of an event list in the order the instrument executes them: (channel, index, bin mode,
    shot number) with loops unrolled, for one pass over the whole run."""
    def once(block):
        out = []
        for event in sorted(block, key=lambda e: e["t"]):
            if event["op"] == "loop":
                out += once(event["body"])*event["repetitions"]
            elif event["op"] == "acquire":
                out.append((event["channel"], event["index"], event["bin_mode"]))
        return out
    return once(events)*repetitions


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
        self.ic = InstrumentCoordinator("ic")
        self.ic.add_component(ClusterComponent(self.cluster))
        self.compiler = SerialCompiler("compiler")
        self.device = QuantumDevice("chip")
        for number, qubit in enumerate(self.qubits):
            element = BasicTransmonElement(qubit)
            element.rxy.amp180(AMP180)
            element.rxy.duration(GATE_S)
            element.measure.pulse_amp(READOUT_AMP)
            element.measure.pulse_duration(READOUT_S)
            element.measure.integration_time(INTEGRATION_S)
            element.measure.acq_delay(ACQ_DELAY_S)
            element.measure.acq_channel(number)
            element.reset.duration(RESET_S)
            self.device.add_element(element)
        self.device.instr_instrument_coordinator("ic")
        self._apply(state)

    # ------------------------------------------------------------------ what is known
    def _apply(self, state):
        """Put the lab's committed frequencies (else the design values) into the device."""
        self._known = state
        for qubit in self.qubits:
            element = self.device.get_element(qubit)
            known = {**state["design_frequencies_hz"][qubit], **state["committed_frequencies_hz"].get(qubit, {})}
            element.clock_freqs.readout(float(known["readout"]))
            element.clock_freqs.f01(float(known["f01"]))
            element.clock_freqs.f12(float(known["f12"]))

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
        return {"config_type": "quantify_scheduler.backends.qblox_backend.QbloxHardwareCompilationConfig",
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
        clock = self.device.get_element(qubit).clock_freqs
        {"readout": clock.readout, "f01": clock.f01, "f12": clock.f12}[transition](float(frequency_hz))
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
    def compilation_config(self):
        """The device and hardware configuration the schedules are compiled with."""
        self.device.hardware_config(self.hardware_config())
        config = self.device.generate_compilation_config()
        for qubit in self.qubits:
            element = self.device.get_element(qubit)
            config.device_compilation_config.elements[qubit]["Rxy12"] = OperationCompilationConfig(
                factory_func=pulse_factories.rxy_drag_pulse,
                factory_kwargs={"amp180": element.rxy.amp180(), "motzoi": 0.0, "port": element.ports.microwave(),
                                "clock": f"{qubit}.12", "duration": element.rxy.duration()},
                gate_info_factory_kwargs=["theta", "phi"])
        return config

    def compile(self, schedule):
        """Compile a schedule for the lab's Cluster. Costs nothing."""
        return self.compiler.compile(schedule, config=self.compilation_config())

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

    def events(self, schedule, experiment, coupler=None, dc_currents=None):
        """The event list the lab would receive for this schedule (and the compiled schedule). Costs nothing."""
        if experiment not in EXPERIMENTS:
            raise LabError(f"experiment must be one of {list(EXPERIMENTS)}")
        compiled = self.compile(schedule)
        dc = None
        if dc_currents is not None:
            values = [float(x) for x in np.atleast_1d(np.asarray(dc_currents, dtype=float))]
            dc = {coupler: values}
        return extract_events(compiled, experiment, self._used_lo(compiled), cell=coupler, dc_a=dc), compiled

    def run(self, schedule, experiment, coupler=None, dc_currents=None):
        """Run a schedule in the lab and return its acquisitions as the InstrumentCoordinator returns them.

        ``experiment`` names what the lab is asked to simulate: 'discovery' (a first-light scan of one qubit),
        'spectroscopy', 'relaxation' or 'gates' (the last three on the cell of ``coupler``). ``dc_currents`` is
        one DC current [A] or a list of them for the coupler's flux line; the schedule is run once per current
        and a list of datasets is returned. Without it the committed parking current is used."""
        document, compiled = self.events(schedule, experiment, coupler, dc_currents)
        self.ic.prepare(compiled)                 # the driver checks every setting before the lab is asked
        self.ic.stop()
        reply = self._request({"op": "run", "events": document})
        order = _acquisitions(document["events"], document["repetitions"])
        datasets = [self._through_the_cluster(compiled, document, bins, order) for bins in reply["bins"]]
        return datasets if dc_currents is not None and np.ndim(dc_currents) else datasets[0]

    def _through_the_cluster(self, compiled, document, bins, order):
        """Write one pass of bins into the dummy Cluster and read it back as the instrument's dataset."""
        window = {}

        def note(block):
            for event in block:
                if event["op"] == "loop":
                    note(event["body"])
                elif event["op"] == "acquire":
                    window[event["channel"], event["index"]] = event["duration_ns"]
        note(document["events"])
        values = {(b[0], b[1]): b[2:] for b in bins}
        executed = {}
        for channel, index, mode in order:
            executed.setdefault(channel, []).append((index, mode))
        for name, module in compiled.compiled_instructions.get(CLUSTER, {}).items():
            if not isinstance(module, dict) or not module.get("acq_metadata"):
                continue
            slot = int(name.rsplit("module", 1)[1])
            for sequencer, metadata in module["acq_metadata"].items():
                program = module["sequencers"][sequencer]
                program = program if isinstance(program, dict) else vars(program)
                declared = (program.get("sequence") or {}).get("acquisitions") or {}
                for acquisition, channel_data in metadata.acq_channels_metadata.items():
                    channel = channel_data.acq_channel
                    count = declared[str(acquisition)]["num_bins"]
                    data = [DummyBinnedAcquisitionData(data=(0.0, 0.0), thres=0, avg_cnt=1) for _ in range(count)]
                    if _bin_mode(metadata.bin_mode) == "average":
                        runs = {}
                        for index, _ in executed.get(channel, []):
                            runs[index] = runs.get(index, 0) + 1
                        for index, shots in runs.items():
                            i, q = values[channel, index]
                            scale = window[channel, index]
                            data[index] = DummyBinnedAcquisitionData(data=(i*scale, q*scale), thres=0, avg_cnt=shots)
                    else:
                        taken = {}
                        for position, (index, _) in enumerate(executed.get(channel, [])):
                            shot = taken.get(index, 0)
                            taken[index] = shot + 1
                            i, q = values[channel, index]
                            scale = window[channel, index]
                            data[position] = DummyBinnedAcquisitionData(data=(i[shot]*scale, q[shot]*scale), thres=0, avg_cnt=1)
                    self.cluster.set_dummy_binned_acquisition_data(slot_idx=slot, sequencer=int(sequencer.replace("seq", "")),
                                                                   acq_index_name=str(acquisition), data=data)
        self.ic.prepare(compiled)
        self.ic.start()
        self.ic.wait_done(timeout_sec=30)
        dataset = self.ic.retrieve_acquisition()
        self.ic.stop()
        return dataset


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
