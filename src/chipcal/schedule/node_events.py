"""Event lists for the calibration nodes: each node's schedule, written out by hand.

``node_list(lab, action, config)`` returns the event list that measures what the node of that name measures,
laid out as tergite-autocalibration lays out the node's schedule: a reset, the gates, the swept clock set before
each point, the pulse, the analysis gates and a multiplexed readout, once per sweep point, the whole schedule
repeated ``shots`` times. They are the executor's test oracles (run through the executor, a list must give the
node's populations) and what the reference policy sends.

Each point's period is chosen so the list costs what the node costs: 250 us for gate experiments, reset plus
pulse plus readout for spectroscopy, 20 us for a first-light scan. Two nodes cannot be matched in price, because
the node charges less than its own schedule takes: a Ramsey node runs two addressed experiments per delay and
charges one, and T1 and Ramsey delays above 48 us do not fit a 250 us period.

Acquisition channel 0 is the control qubit of the cell and channel 1 the target; the acquisition index is the
point's position in the node's own flattened sweep, so ``NodeList.arrays`` gives bins the node's shape.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from chipcal.core.actions import axis_values
from chipcal.schedule import events as ev
from chipcal.schedule.plan import (DISCOVERY_POINT_NS, DOWNCONVERT_HZ, FREQUENCY_TOLERANCE_HZ, GATE_NS, NODE_OF,
                                   RESET_MIN_NS, Lab)
from chipcal.sim.multimode import MultimodeSettings, _soft_square_samples

POINT_NS = 250_000                 # CostModel.shot_seconds
READOUT_NS = 2_000
ACQUISITION = (200, 1_500)         # delay after the tone starts, integration time [ns]
READOUT_GAIN = 0.05
SPECTROSCOPY_READOUT_NS = 3_000    # MeasurementProfile.spectroscopy_readout_s
DISCOVERY_READOUT_NS = 2_000
DISCOVERY_DRIVE_NS = 6_000
TRANSITION_OF = {v: k for k, v in NODE_OF.items()}
CELL_NODES = ("coupler_dc_spectroscopy", "qubit_spectroscopy", "cz_parametrization", "cz_chevron", "cz_calibration",
              "cz_local_phases", "qubit_t1", "qubit_ramsey", "readout_calibration")
_GATE_WAVE = tuple(float(x) for x in np.hanning(GATE_NS + 2)[1:-1])


@dataclass
class NodeList:
    doc: dict                      # the event list, validated
    node: str
    axes: dict                     # the node's sweep axes, in the node's order
    qubits: tuple                  # qubit label of acquisition channel 0, 1 (one entry for a first-light scan)

    @property
    def shape(self):
        return tuple(len(v) for v in self.axes.values())

    def arrays(self, bins):
        """{qubit: complex array of the node's shape} from the bins of every pass (``[[channel, index, I, Q]]``)."""
        out = {}
        for channel, qubit in enumerate(self.qubits):
            rows = [sorted((b[1], complex(b[2], b[3])) for b in one if b[0] == channel) for one in bins]
            out[qubit] = np.array([[value for _, value in row] for row in rows]).reshape(self.shape)
        return out


class _Build:
    def __init__(self, lab: Lab, kind: str, cell: str | None = None):
        self.lab, self.kind, self.cell = lab, kind, cell
        self.waves, self.events, self.clocks, self.used = {}, [], {}, {}
        self.t = 0

    def wave(self, key, samples):
        """Index of a waveform, built once per ``key``."""
        if key not in self.waves:
            self.waves[key] = (len(self.waves), [float(x) for x in samples()])
        return self.waves[key][0]

    def clock(self, name, hz=None):
        """Use a clock at its committed frequency (or ``hz``) for the whole schedule."""
        if name not in self.clocks:
            if hz is None and name not in self.lab.clocks:
                raise ValueError(f"the frequency of {name} is not committed")
            self.clocks[name] = float(self.lab.clocks[name] if hz is None else hz)
        self.used.setdefault(name, set()).add(self.clocks[name])
        return name

    def sweep(self, name, hz):
        """Set a swept clock before the point that uses it, on every point: the schedule repeats."""
        self.clocks.setdefault(name, float(hz))
        self.used.setdefault(name, set()).add(float(hz))
        self.events.append({"t": self.t, "op": "set_freq", "clock": name, "hz": float(hz)})
        return name

    def reset(self, ns):
        self.events.append({"t": self.t, "op": "reset", "qubits": list(self.members), "duration_ns": int(ns)})
        self.t += int(ns)

    @property
    def members(self):
        return self.lab.couplers[self.cell] if self.cell else self.qubits

    def gate(self, qubit, theta_deg, phi_deg=0.0, level=1):
        clock = self.clock(f"{qubit}.{'01' if level == 1 else '12'}")
        self.events.append({"t": self.t, "op": "play", "port": f"{qubit}:mw", "clock": clock, "wf": self.wave("gate", lambda: _GATE_WAVE),
                            "gain": 0.5*theta_deg/180, "phase_deg": float(phi_deg), "duration_ns": GATE_NS,
                            "gate": {"name": "rxy" if level == 1 else "rxy12", "qubit": qubit, "theta_deg": float(theta_deg),
                                     "phi_deg": float(phi_deg)}})

    def layer(self, *gates):
        """Gates on different qubits, played together."""
        if gates:
            for gate in gates:
                self.gate(*gate)
            self.t += GATE_NS

    def flux(self, tone_hz, amplitude, ns, sweep=True):
        name = f"{self.cell}.cz"
        clock = self.sweep(name, DOWNCONVERT_HZ - tone_hz) if sweep else self.clock(name, DOWNCONVERT_HZ - tone_hz)
        self.events.append({"t": self.t, "op": "play", "port": f"{self.cell}:fl", "clock": clock,
                            "wf": self.soft_square(ns), "gain": float(amplitude), "phase_deg": 0.0,
                            "duration_ns": int(ns)})
        self.t += int(ns)

    def soft_square(self, ns):
        return self.wave(("soft square", ns), lambda: _soft_square_samples(max(4, ns)))

    def square(self, ns):
        return self.wave(("square", ns), lambda: (1.0,)*ns)

    def measure(self, index, qubits=None, ns=READOUT_NS, clocks=None):
        """A readout tone and an acquisition on each qubit, all starting now."""
        for qubit in self.members if qubits is None else qubits:
            clock = (clocks or {}).get(qubit) or self.clock(f"{qubit}.ro")
            self.events.append({"t": self.t, "op": "play", "port": f"{qubit}:res", "clock": clock,
                                "wf": self.square(ns), "gain": READOUT_GAIN, "phase_deg": 0.0, "duration_ns": ns})
            self.events.append({"t": self.t + ACQUISITION[0], "op": "acquire", "port": f"{qubit}:res", "clock": clock,
                                "duration_ns": ACQUISITION[1], "channel": self.members.index(qubit), "index": int(index),
                                "protocol": "ssb", "bin_mode": "average"})
        self.t += ns

    def lo(self):
        """The lab's LOs, moved only where a tone of this list would not fit their band."""
        lab, out = self.lab, {}
        for name, values in self.used.items():
            owner, kind = name.split(".")
            output = f"flux:{owner}" if kind == "cz" else f"readout:{owner}" if kind == "ro" else f"drive:{owner}"
            out.setdefault(output, []).extend(values)
        for output, values in out.items():
            limit = lab.profile.nco_limit_hz if output.startswith("flux:") else lab.if_limit_hz
            now = lab.lo[output]
            fits = max(abs(v - now) for v in values) <= limit
            out[output] = float(now if fits else round((min(values) + max(values))/2))
        return out

    def doc(self, shots, dc=None):
        doc = {"schema": ev.SCHEMA, "experiment": self.kind, "repetitions": int(shots), "duration_ns": self.t,
               "settings": {"lo_hz": self.lo()}, "clocks_hz": self.clocks,
               "waveforms": [samples for _, samples in sorted(self.waves.values())], "events": self.events}
        if self.cell:
            doc["cell"] = self.cell
        if dc is not None:
            doc["settings"]["dc_a"] = {self.cell: [float(x) for x in dc]}
        return ev.validate(doc)


def _ns(seconds):
    return int(round(float(seconds)*1e9))


def _point(build, used_ns):
    """Start a point: the reset that fills its period (never shorter than the minimum)."""
    build.reset(max(RESET_MIN_NS, POINT_NS - used_ns))


def node_list(lab: Lab, action: dict, config: dict | None = None, *, settings: MultimodeSettings | None = None) -> NodeList:
    """The event list of one node action (the JSON interface's action dict).

    ``config`` holds the coupler's committed values where the node falls back to them (``cz_pulse_amplitude``,
    ``cz_pulse_frequency``, ``cz_pulse_duration``). ``settings`` gives the default spectroscopy pulse."""
    node, sw, shots = action["node"], action.get("sweeps", {}), int(action.get("shots", 128))
    if node in TRANSITION_OF:
        return _first_light(lab, action["qubit"], node, sw, shots)
    if node not in CELL_NODES:
        raise ValueError(f"no event list for node {node!r}")
    cell, config = action["coupler"], config or {}
    control, target = lab.couplers[cell]
    settings = settings or MultimodeSettings()
    dc = axis_values(sw["dc_currents"]) if "dc_currents" in sw else None

    if node in ("coupler_dc_spectroscopy", "qubit_spectroscopy"):
        frequencies = axis_values(sw["qubit_frequencies"])
        drive, transition = int(sw.get("drive_qubit", 0)), int(sw.get("transition", 1))
        ns = _ns(sw.get("spec_pulse_duration", settings.pulse_duration))
        amplitude = float(sw.get("spec_pulse_amplitude", settings.pulse_amplitude))
        build, qubit = _Build(lab, "spectroscopy", cell), (control, target)[drive]
        for index, frequency in enumerate(frequencies):
            build.reset(RESET_MIN_NS)
            if transition == 2:
                build.layer((qubit, 180.0))
            clock = build.sweep(f"{qubit}.{'12' if transition == 2 else '01'}", frequency)
            build.events.append({"t": build.t, "op": "play", "port": f"{qubit}:mw", "clock": clock,
                                 "wf": build.soft_square(ns), "gain": amplitude, "phase_deg": 0.0, "duration_ns": ns})
            build.t += ns
            build.measure(index, ns=SPECTROSCOPY_READOUT_NS - (GATE_NS if transition == 2 else 0))
        axes = {"qubit_frequencies": frequencies}
        if node.startswith("coupler"):
            axes = {"dc_currents": dc if dc is not None else np.array([lab.parking.get(cell) or 0.0]), **axes}
        return NodeList(build.doc(shots, dc), node, axes, (control, target))

    if node == "cz_parametrization":
        frequencies, amplitudes = axis_values(sw["cz_pulse_frequencies"]), axis_values(sw["cz_pulse_amplitudes"])
        ns = _ns(sw.get("cz_pulse_duration", 280e-9))
        build = _Build(lab, "gates", cell)
        for i, frequency in enumerate(frequencies):
            for j, amplitude in enumerate(amplitudes):
                _point(build, GATE_NS + ns + READOUT_NS)
                build.layer((control, 180.0), (target, 180.0))
                build.flux(frequency, amplitude, ns)
                build.measure(i*len(amplitudes) + j)
        axes = {"dc_currents": dc if dc is not None else np.array([lab.parking.get(cell) or 0.0]),
                "cz_pulse_frequencies": frequencies, "cz_pulse_amplitudes": amplitudes}
        return NodeList(build.doc(shots, dc), node, axes, (control, target))

    if node == "cz_chevron":
        frequencies, durations = axis_values(sw["cz_pulse_frequencies"]), axis_values(sw["cz_pulse_durations"])
        amplitude = float(sw.get("cz_pulse_amplitude", config.get("cz_pulse_amplitude")))
        build = _Build(lab, "gates", cell)
        for i, frequency in enumerate(frequencies):
            for j, duration in enumerate(durations):
                ns = _ns(duration)
                _point(build, GATE_NS + ns + READOUT_NS)
                build.layer((control, 180.0), (target, 180.0))
                build.flux(frequency, amplitude, ns)
                build.measure(i*len(durations) + j)
        return NodeList(build.doc(shots), node, {"cz_pulse_frequencies": frequencies, "cz_pulse_durations": durations},
                        (control, target))

    if node == "cz_calibration":
        points = [(float(f), float(d)) for f, d in sw["working_points"]]
        phases = axis_values(sw.get("ramsey_phases", (0., 360., 25)))
        amplitude = float(config["cz_pulse_amplitude"])
        build, index = _Build(lab, "gates", cell), 0
        for frequency, duration in points:
            ns = _ns(duration)
            for on in (0, 1):
                both = [(control, 180.0)] if on else []
                for phase in phases:
                    _point(build, 2*GATE_NS + ns + READOUT_NS)
                    build.layer(*both, (target, 90.0))
                    build.flux(frequency, amplitude, ns)
                    build.layer(*both, (target, 90.0, phase))
                    build.measure(index)
                    index += 1
        axes = {"working_points": np.arange(len(points)), "control_ons": [0, 1], "ramsey_phases": phases}
        return NodeList(build.doc(shots), node, axes, (control, target))

    if node == "cz_local_phases":
        phases = axis_values(sw.get("local_phases", (0., 360., 25)))
        frequency, ns = float(config["cz_pulse_frequency"]), _ns(config["cz_pulse_duration"])
        build, index = _Build(lab, "gates", cell), 0
        for on in (0, 1):
            for swap in (0, 1):
                qubit = control if swap else target
                for phase in phases:
                    _point(build, 2*GATE_NS + ns + READOUT_NS)
                    build.layer((qubit, 90.0))
                    # Gate off is the same pulse at zero amplitude, as the node integrates it.
                    build.flux(frequency, float(config["cz_pulse_amplitude"]) if on else 0.0, ns, sweep=False)
                    build.layer((qubit, 90.0, phase))
                    build.measure(index)
                    index += 1
        return NodeList(build.doc(shots), node, {"gate_modes": [0, 1], "swap": [0, 1], "local_phases": phases},
                        (control, target))

    if node == "qubit_t1":
        delays = axis_values(sw["delays"])
        build = _Build(lab, "relaxation", cell)
        for index, delay in enumerate(delays):
            _point(build, GATE_NS + _ns(delay) + READOUT_NS)
            build.layer((control, 180.0), (target, 180.0))
            build.t += _ns(delay)
            build.measure(index)
        return NodeList(build.doc(shots), node, {"delays": delays}, (control, target))

    if node == "qubit_ramsey":
        delays, detuning = axis_values(sw["delays"]), float(sw.get("ramsey_detuning", 1e6))
        build = _Build(lab, "gates", cell)
        for index, delay in enumerate(delays):
            for qubit in (control, target):
                # One addressed experiment per qubit, as the node runs them. The node's analysis pulse turns
                # against the artificial detuning; the phase is reduced to one turn.
                _point(build, 2*GATE_NS + _ns(delay) + READOUT_NS)
                build.layer((qubit, 90.0))
                build.t += _ns(delay)
                build.layer((qubit, 90.0, math.fmod(-360*detuning*float(delay), 360.0)))
                build.measure(index, qubits=(qubit,))
        return NodeList(build.doc(shots), node, {"delays": delays}, (control, target))

    build = _Build(lab, "gates", cell)                      # readout_calibration
    for state in (0, 1, 2):
        _point(build, state*GATE_NS + READOUT_NS)
        if state >= 1:
            build.layer((control, 180.0), (target, 180.0))
        if state == 2:
            build.layer((control, 180.0, 0.0, 2), (target, 180.0, 0.0, 2))
        build.measure(state)
    return NodeList(build.doc(shots), node, {"prepared": [0, 1, 2]}, (control, target))


def _first_light(lab, qubit, node, sw, shots):
    transition = TRANSITION_OF[node]
    center, span, count = sw["frequencies"]
    frequencies = np.linspace(center - span/2, center + span/2, count)
    build = _Build(lab, "discovery")
    build.qubits = (qubit,)
    if transition == "readout":
        rows = [None]
    else:
        rows = [float(a) for a in lab.discovery.spec_amplitudes(transition)]
    index = 0
    for amplitude in rows:
        for frequency in frequencies:
            used = DISCOVERY_READOUT_NS + (0 if amplitude is None else DISCOVERY_DRIVE_NS) + (GATE_NS if transition == "f12" else 0)
            build.reset(DISCOVERY_POINT_NS - used)
            if amplitude is None:
                build.measure(index, ns=DISCOVERY_READOUT_NS, clocks={qubit: build.sweep(f"{qubit}.ro", frequency)})
            else:
                if transition == "f12":
                    build.layer((qubit, 180.0))
                clock = build.sweep(f"{qubit}.{transition[1:]}", frequency)
                build.events.append({"t": build.t, "op": "play", "port": f"{qubit}:mw", "clock": clock,
                                     "wf": build.square(DISCOVERY_DRIVE_NS), "gain": amplitude, "phase_deg": 0.0,
                                     "duration_ns": DISCOVERY_DRIVE_NS})
                build.t += DISCOVERY_DRIVE_NS
                build.measure(index, ns=DISCOVERY_READOUT_NS)
            index += 1
    axes = {"frequency": frequencies} if transition == "readout" else {"drive_amplitude": np.array(rows), "frequency": frequencies}
    return NodeList(build.doc(shots), node, axes, (qubit,))


__all__ = ["CELL_NODES", "NodeList", "node_list", "FREQUENCY_TOLERANCE_HZ"]
