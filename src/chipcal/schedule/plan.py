"""What an event list asks the lab to do, which requests are refused, and what the request costs.

``build(doc, lab)`` reads a validated event list against the lab's *public* state (labels, committed
frequencies, LOs, committed parking currents) and returns a ``Plan``: the shots to simulate, the acquisition
bins to fill and the lab time to charge. It decides everything from the request and from public state, so a
refusal never says anything about the hidden chip, and it runs before any random number is drawn.

The time model of one shot, the same as the nodes':

* A ``reset`` is ideal once it lasts ``RESET_MIN_NS``: the cell is in its ground state afterwards.
* A gate (a ``play`` with a ``gate``) is an ideal rotation and takes no simulated time. The schedule is simulated
  as if every gate window were cut out.
* A flux pulse is integrated by the cell's solver. Gaps between pulses are real idle time.
* The readout samples the state at the moment its tone starts. All readouts of a shot start together.

The cell holds at most two excitations (``MultimodeSettings.max_excitations``), which limits where a gate may
stand: gates may prepare the state after a reset and rotate it right before the readout without restriction;
a gate between two delays or flux pulses is exact only while at most one excitation is in the cell, and is
refused otherwise. Section "Requests a node never made" of docs/schedule-protocol.md lists every refusal.
"""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field

import numpy as np

from chipcal.core.actions import LIMITS
from chipcal.envs.env import CostModel
from chipcal.schedule import events as ev
from chipcal.schedule.events import Rejected
from chipcal.sim import chain as chainmod
from chipcal.sim.measurement_profile import MeasurementProfile, default_profile
from chipcal.sim.multimode import PULSE_BATCH, _soft_square_samples
from chipcal.sim.realism import SQ_LAYER_S

# The coupler's flux line is driven through a down-conversion stage, as in tergite-autocalibration's CZ
# schedules: the tone at the coupler is DOWNCONVERT_HZ minus the frequency of the ``cN.cz`` clock.
DOWNCONVERT_HZ = 4.4e9
GATE_NS = round(SQ_LAYER_S*1e9)          # the lab's single-qubit gate: 40 ns
RESET_MIN_NS = 200_000                   # passive reset; shorter leaves the cell excited, which is not simulated
READOUT_MIN_NS = 1_000                   # the readout response is a fixed model, calibrated for a long tone
DISCOVERY_POINT_NS = 20_000              # first-light scans: the steady-state model needs this long per point
DISCOVERY_DRIVE_MIN_NS = 4_000
DISCOVERY_OVERHEAD_S = 3.0               # as OneQubitDiscovery charges
LO_CHANGE_S = 2.0                        # as OneQubitDiscovery charges for configure_lo
LO_RANGE_HZ = (2e9, 9e9)                 # readout and drive outputs, as OneQubitDiscovery accepts
FLUX_LO_RANGE_HZ = (2e9, 18e9)
FLUX_LO_HZ = 3.9e9                       # where the flux line's LO stands at the start of an episode
FREQUENCY_TOLERANCE_HZ = 1.0
LO_START_HZ = 1e-3                       # an LO no request has named yet stands where the episode started; a request
                                         # that names it this close to that value has not moved it. The last digits
                                         # of a starting value depend on the machine that computed it (a few
                                         # microhertz), the state shows it and code sends it back
SPECTROSCOPY_AMPLITUDE_MAX = 0.1
NODE_OF = {"readout": "resonator_spectroscopy", "f01": "qubit_01_spectroscopy", "f12": "qubit_12_spectroscopy"}


@dataclass(frozen=True)
class Lab:
    """The lab's public state when a request arrives. Nothing here is hidden from the agent."""
    qubits: tuple
    couplers: dict                         # coupler label -> (control qubit label, target qubit label)
    clocks: dict                           # committed frequencies: {"q0.ro": Hz, "q0.01": Hz, "q0.12": Hz}
    lo: dict                               # LO of every output [Hz]: "readout:q0", "drive:q0", "flux:c0"
    parking: dict                          # coupler label -> committed parking current [A], or None
    ready: bool = True                     # every qubit's three frequencies are committed
    if_limit_hz: float = 250e6             # |tone - LO| on readout and drive lines
    discovery: object = None               # DiscoverySettings (first-light scan limits), or None
    cost: CostModel = field(default_factory=CostModel)
    profile: MeasurementProfile = field(default_factory=default_profile)
    lo_start: frozenset = frozenset()      # the outputs no request has named yet: their LO stands where the
                                           # episode started (LO_START_HZ)


def lab_of(chain_env, lo: dict, clocks: dict | None = None, lo_start=()) -> Lab:
    """The public lab state of a ``ChainCalibrationEnv``. ``clocks`` replaces the committed discovery
    frequencies where the environment runs without discovery (tests of the executor on such tiers).
    ``lo_start`` names the outputs whose LO no request has named yet."""
    labels = chain_env.qubit_labels()
    couplers = {label: tuple(chainmod.coupler_qubit_labels(i, chain_env.chain, labels))
                for i, label in enumerate(chain_env.coupler_labels())}
    discovery = chain_env.discovery
    if clocks is None:
        clocks = {f"{qubit}.{short}": float(found[key]) for qubit, found in discovery.committed.items()
                  for key, short in (("readout", "ro"), ("f01", "01"), ("f12", "12")) if key in found}
    return Lab(
        qubits=tuple(labels), couplers=couplers, clocks=dict(clocks), lo=dict(lo),
        parking={label: config.parking_current for label, config in zip(couplers, chain_env.configs)},
        ready=True if discovery is None else bool(discovery.ready),
        if_limit_hz=250e6 if discovery is None else float(discovery.settings.max_if_hz),
        discovery=None if discovery is None else discovery.settings,
        cost=chain_env.cost_model, profile=chain_env.measurement_profile or default_profile(),
        lo_start=frozenset(lo_start))


def initial_lo(chain_env) -> dict:
    """Where every LO stands when the episode starts: the readout and drive LOs of the reset observation, one
    readout module per qubit, and the flux lines at their default."""
    discovery, lo = chain_env.discovery, {}
    for qubit in chain_env.qubit_labels():
        lo[f"readout:{qubit}"] = float(discovery.lo[discovery.feedline[qubit]])
        lo[f"drive:{qubit}"] = float(discovery.lo[f"drive:{qubit}"])
    for coupler in chain_env.coupler_labels():
        lo[f"flux:{coupler}"] = FLUX_LO_HZ
    return lo


@dataclass(frozen=True)
class Shot:
    """One reset-to-readout sequence on the cell. Gates are (role, level, theta_rad, phi_rad): role 0 is the
    control qubit, level 1 a 0-1 rotation and 2 a 1-2 rotation. ``steps`` holds ("idle", ns),
    ("flux", waveform, ns, gain, tone_hz, phase_rad) and ("gate", role, level, theta, phi) in order."""
    prep: tuple = ()
    steps: tuple = ()
    final: tuple = ()


@dataclass(frozen=True)
class Program:
    """The distinct cell states a gates plan needs. Every shot is a path from a prepared state through its
    steps, and shots that begin alike share the work.

    ``nodes[n]`` is (parent, step, start_ns): the state after ``step`` applied to node ``parent``; a prepared
    state has parent -1 and its gates as the step. ``start_ns`` is the simulated time the step starts at,
    counted from the shot's first delay or pulse. ``work`` lists what to compute, in an order where every
    parent comes first; ``leaf[i]`` is the node shot ``i`` is read at.

    Flux pulses are integrated as the nodes integrate them. Pulses that are read out directly (a population
    sweep) and share their input state, waveform and duration go through the solver together, PULSE_BATCH at a
    time in the order they first appear: one batch shares the time step of its highest frequency and the
    step table of its largest amplitude, as in ``Cell.flux_pulse_many``. A pulse that any shot follows with a
    gate (a phase-sensitive measurement) is integrated alone, on its own time step, so its fringe does not
    depend on what else the request sweeps. The rule reads the request only.
    """
    nodes: tuple
    work: tuple
    leaf: tuple


def _program(shots) -> Program:
    index, nodes, leaf, alone = {}, [], [], set()
    for shot in shots:
        at = index.get(("prepared", shot.prep))
        if at is None:
            at = index["prepared", shot.prep] = len(nodes)
            nodes.append((-1, shot.prep, 0))
        elapsed, path = 0, []
        for step in shot.steps:
            nxt = index.get((at, step))
            if nxt is None:
                nxt = index[at, step] = len(nodes)
                nodes.append((at, step, elapsed))
            elapsed += step[1] if step[0] == "idle" else step[2] if step[0] == "flux" else 0
            path.append(nxt)
            at = nxt
        leaf.append(at)
        gate_follows = bool(shot.final)
        for node, step in zip(reversed(path), reversed(shot.steps)):
            if step[0] == "flux" and gate_follows:
                alone.add(node)
            gate_follows = gate_follows or step[0] == "gate"
    work, open_batches = [], {}
    for node, (parent, step, _) in enumerate(nodes):
        if parent < 0:
            work.append(("prepared", (node,)))
        elif step[0] != "flux":
            work.append((step[0], (node,)))
        elif node in alone:
            work.append(("flux", (node,)))
        else:
            batch = open_batches.get((parent, step[1], step[2]))
            if batch is None or len(batch) == PULSE_BATCH:
                batch = open_batches[parent, step[1], step[2]] = []
                work.append(("flux", batch))
            batch.append(node)
    return Program(tuple(nodes), tuple((kind, tuple(members)) for kind, members in work), tuple(leaf))


@dataclass(frozen=True)
class Relaxation:
    """Broadband pi pulses on ``excited`` (roles), then ``delay_ns``, then a readout of the bare occupations."""
    excited: tuple
    delay_ns: int


@dataclass(frozen=True)
class Spectroscopy:
    """One drive pulse of the cell's spectroscopy model, both qubits read right after it."""
    drive: int
    transition: int
    duration_ns: int
    amplitude: float
    hz: float


@dataclass(frozen=True)
class Bin:
    channel: int
    index: int
    mode: str                              # "average" or "append"
    shots: int
    role: int | None = None                # 0 control, 1 target; None for a first-light scan
    shot: int | None = None                # index into Plan.shots; None: no readout tone, the bin holds noise
    point: tuple | None = None             # first-light scan: (amplitude row, frequency column)


@dataclass
class Plan:
    kind: str
    doc: dict
    cell: str | None
    passes: tuple                          # DC currents [A], one pass each; (None,) is the committed current,
                                           # which is 0 A until a parking current is committed, as for the nodes
    dc_requested: bool
    lo_changes: dict
    shots: list
    bins: list
    waveforms: list                        # distinct waveforms of the flux pulses, as tuples of samples
    points: int
    seconds: float
    discovery: dict | None = None
    program: Program | None = None

    def receipt(self) -> str:
        """One public line about the request."""
        shots = sorted({b.shots for b in self.bins})
        count = f"{shots[0]}" if len(shots) == 1 else f"{shots[0]}-{shots[-1]}"
        where = f" on {self.cell}" if self.cell else f" on {self.discovery['action']['qubit']}"
        passes = f", {len(self.passes)} DC currents" if self.dc_requested else ""
        los = f", {len(self.lo_changes)} LO moved" if self.lo_changes else ""
        return (f"{self.kind}{where}: {len(self.bins)} bins, {self.points} points x {count} shots{passes}{los}, "
                f"{self.seconds:.3f} s of lab time")


def _refuse(message):
    raise Rejected(message)


def _waveform_peak(doc, event, peaks=None):
    """The largest amplitude of a pulse. ``peaks`` caches the peak of each waveform of ``doc`` between calls."""
    peaks = {} if peaks is None else peaks

    def peak_of(index):
        if index not in peaks:
            peaks[index] = max(abs(s) for s in doc["waveforms"][index])
        return peaks[index]
    peak = peak_of(event["wf"])
    if "wf_q" in event:
        peak = math.hypot(peak, peak_of(event["wf_q"]))
    return abs(event["gain"])*peak


class _Reader:
    """The checks every kind shares, and the items the kinds are built from."""

    def __init__(self, doc, lab: Lab):
        self.doc, self.lab, self.kind = doc, lab, doc["experiment"]
        self.cell = doc.get("cell")
        if self.kind == "discovery":
            if self.cell is not None:
                _refuse("cell: a first-light scan addresses one qubit, not a coupler's cell")
            self.members = tuple(lab.qubits)
        else:
            if not lab.ready:
                _refuse("complete resonator, f01 and f12 discovery for all qubits before coupler requests")
            if self.cell not in lab.couplers:
                _refuse(f"cell: one of {sorted(lab.couplers)} is required for a {self.kind} request")
            self.members = tuple(lab.couplers[self.cell])
        self.dc = doc["settings"].get("dc_a")
        self.flat = ev.flatten(doc)
        self.lo_changes = self._outputs()
        self._annotate()
        self._tones()

    # ------------------------------------------------------------------ labels and outputs
    def _port(self, name):
        label, family = name.split(":")
        if family == "fl":
            if self.kind == "discovery" or label != self.cell:
                _refuse(f"port {name}: only the flux line of the request's cell can be driven; cells are simulated "
                        "one at a time, so a schedule that drives two couplers has no defined physics")
            return family, label, f"flux:{label}", (f"{label}.cz",)
        if label not in self.members:
            where = "this chip" if self.kind == "discovery" else f"cell {self.cell}"
            _refuse(f"port {name}: {label} is not a qubit of {where}")
        if family == "mw":
            return family, label, f"drive:{label}", (f"{label}.01", f"{label}.12")
        return family, label, f"readout:{label}", (f"{label}.ro",)

    def _outputs(self):
        lo, lab, changes = self.doc["settings"]["lo_hz"], self.lab, {}
        for name, hz in lo.items():
            if name not in lab.lo:
                _refuse(f"settings.lo_hz: {name} is not an output of this chip; it has {sorted(lab.lo)}")
            low, high = FLUX_LO_RANGE_HZ if name.startswith("flux:") else LO_RANGE_HZ
            if not low <= hz <= high:
                _refuse(f"settings.lo_hz: {name} must be in [{low:g}, {high:g}] Hz")
            # An LO takes the value a request names. It has moved, and the move is charged, when that is another
            # value than the one it stood at: one last digit is enough. The comparison is exact because both
            # values are in the request log, the same on every machine. The exception is an LO no request has
            # named yet. It stands where the episode started, the last digits of that value depend on the machine
            # that computed it, the state shows it and the code sends it back: an exact comparison would charge a
            # replay on another machine for a move the episode never made.
            stood = lab.lo[name]
            if abs(hz - stood) > LO_START_HZ if name in lab.lo_start else hz != stood:
                changes[name] = hz
        if self.dc is not None:
            if self.kind == "discovery":
                _refuse("settings.dc_a: a first-light scan addresses one qubit; it has no coupler current to set")
            if set(self.dc) != {self.cell}:
                _refuse(f"settings.dc_a: only the request's cell {self.cell} can be biased; cells are simulated one at a time")
            low, high = LIMITS["dc_current"]
            if any(not low <= v <= high for v in self.dc[self.cell]):
                _refuse(f"settings.dc_a: currents must be in [{low:g}, {high:g}] A")
        return changes

    def _band(self, output, hz, what):
        lo = self.doc["settings"]["lo_hz"].get(output)
        if lo is None:
            _refuse(f"settings.lo_hz: the LO of output {output} is missing")
        limit = self.lab.profile.nco_limit_hz if output.startswith("flux:") else self.lab.if_limit_hz
        if abs(hz - lo) > limit + FREQUENCY_TOLERANCE_HZ:
            _refuse(f"{what} at {hz:.6g} Hz is outside the {output} band: LO {lo:.6g} Hz +/- {limit:.6g} Hz")

    # ------------------------------------------------------------------ clocks
    def _annotate(self):
        """Give every event the frequency of its clock when it happens, and refuse what would make a repeated
        block differ between its first pass and the next ones."""
        doc = self.doc
        hz = dict(doc["clocks_hz"])
        first, sets = {}, set()
        for e in self.flat:
            if e["op"] == "reset":
                unknown = [q for q in e["qubits"] if q not in self.lab.qubits]
                if unknown:
                    _refuse(f"reset: {unknown[0]} is not a qubit of this chip")
                continue
            clock = e["clock"]
            if clock not in hz:
                _refuse(f"clocks_hz: the clock {clock} is used but has no frequency")
            if "port" in e:
                family, label, output, clocks = self._port(e["port"])
                if clock not in clocks:
                    _refuse(f"port {e['port']} takes the clock{'s' if len(clocks) > 1 else ''} {' and '.join(clocks)}, not {clock}")
                e["family"], e["label"], e["output"] = family, label, output
            else:
                owner = clock.split(".")[0]
                if owner != self.cell and owner not in self.members:
                    _refuse(f"clock {clock} does not belong to {'this chip' if self.kind == 'discovery' else 'cell ' + str(self.cell)}")
            for scope in e["scope"]:
                first.setdefault((scope, clock), e["op"])
                if e["op"] == "set_freq":
                    sets.add((scope, clock))
            if e["op"] == "set_freq":
                hz[clock] = e["hz"]
            else:
                e["hz"] = hz[clock]
        for scope, clock in sorted(sets):
            if first[scope, clock] != "set_freq":
                _refuse(f"clock {clock} is used before it is set inside a repeated block, so its frequency would "
                        "differ between the first pass and the next ones")

    # ------------------------------------------------------------------ tones on readout and drive lines
    def _tones(self):
        """Merge voltage offsets and untagged pulses on a readout or drive line into tones (start, stop, hz,
        amplitude). An offset is on until the next offset of that port."""
        pieces, level, peaks = {}, {}, {}
        for e in self.flat:
            if e["op"] == "offset":
                if e["family"] == "fl":
                    _refuse(f"port {e['port']}: a voltage offset on the flux line is not simulated")
                held = level.pop(e["port"], None)
                if held is not None:
                    pieces.setdefault(e["port"], []).append((held[0], e["t"], *held[1:]))
                amplitude = math.hypot(e["i"], e["q"])
                if amplitude > 0:
                    level[e["port"]] = (e["t"], e["hz"], amplitude, e["scope"], e["clock"])
            elif e["op"] == "play" and e["family"] != "fl" and "gate" not in e:
                pieces.setdefault(e["port"], []).append((e["t"], e["t"] + e["duration_ns"], e["hz"],
                                                         _waveform_peak(self.doc, e, peaks), e["scope"], e["clock"]))
        if level:
            _refuse(f"port {sorted(level)[0]}: a voltage offset is left on at the end of the schedule")
        self.tones = {}
        for port, parts in pieces.items():
            merged = []
            for start, stop, hz, amplitude, scope, clock in sorted(p for p in parts if p[1] > p[0] and p[3] > 0):
                if merged and start < merged[-1]["stop"]:
                    _refuse(f"port {port}: two pulses overlap; their sum is not simulated")
                last = merged[-1] if merged else None
                if last and start == last["stop"] and (hz, scope, clock) == (last["hz"], last["scope"], last["clock"]):
                    last["stop"] = stop
                    last["amplitudes"].add(round(amplitude, 12))
                else:
                    merged.append({"port": port, "label": port.split(":")[0], "family": port.split(":")[1], "t": start,
                                   "stop": stop, "hz": hz, "amplitudes": {round(amplitude, 12)}, "scope": scope,
                                   "clock": clock})
            self.tones[port] = merged
        self._starts = {port: [t["t"] for t in merged] for port, merged in self.tones.items()}
        running = {}
        for merged in self.tones.values():
            for tone in merged:
                running.setdefault(tone["clock"], []).append((tone["t"], tone["stop"]))
        running = {clock: sorted(spans) for clock, spans in running.items()}
        starts = {clock: [start for start, _ in spans] for clock, spans in running.items()}
        for e in self.flat:
            if e["op"] == "set_freq" and e["clock"] in running:
                # The tones of one clock are on one line, where they cannot overlap: only the last one that
                # started before the change can still be playing.
                index = bisect_left(starts[e["clock"]], e["t"]) - 1
                if index >= 0 and e["t"] < running[e["clock"]][index][1]:
                    _refuse(f"set_freq at {e['t']} ns changes the frequency of {e['clock']} during a pulse on that clock")

    def readout_tone(self, acquisition):
        """The tone an acquisition integrates, or None when its line is silent for the whole window."""
        tones = self.tones.get(acquisition["port"], [])
        starts = self._starts.get(acquisition["port"], [])
        start, stop = acquisition["t"], acquisition["t"] + acquisition["duration_ns"]
        index = bisect_right(starts, start) - 1
        if index >= 0 and tones[index]["stop"] >= stop:
            if abs(tones[index]["hz"] - acquisition["hz"]) > FREQUENCY_TOLERANCE_HZ:
                _refuse(f"acquisition {acquisition['channel']}/{acquisition['index']} demodulates at a different "
                        "frequency from its readout tone")
            return tones[index]
        # The tones of a line are disjoint and sorted: the window touches one of them exactly when the last tone
        # that starts before the window ends is still on after the window starts.
        last = bisect_left(starts, stop) - 1
        if last >= 0 and tones[last]["stop"] > start:
            _refuse(f"acquisition {acquisition['channel']}/{acquisition['index']}: the integration window must lie "
                    "inside one readout tone, or on a silent line")
        return None

    # ------------------------------------------------------------------ bins
    def acquisitions(self, shots_range):
        out, seen, owner = [], set(), {}
        low, high = shots_range
        for e in self.flat:
            if e["op"] != "acquire":
                continue
            if e["family"] != "res":
                _refuse(f"port {e['port']}: only a readout line can be acquired")
            key = (e["channel"], e["index"])
            if key in seen:
                _refuse(f"acquisition channel {key[0]} index {key[1]} appears twice; every bin is written once per repetition")
            seen.add(key)
            if owner.setdefault(e["channel"], e["port"]) != e["port"]:
                _refuse(f"acquisition channel {e['channel']} is used on two readout lines")
            if not low <= e["shots"] <= high:
                _refuse(f"acquisition {key[0]}/{key[1]} is repeated {e['shots']} times; shots must be in [{low}, {high}]")
            if e["duration_ns"] < READOUT_MIN_NS:
                _refuse(f"acquisition {key[0]}/{key[1]}: the integration window must last at least {READOUT_MIN_NS} ns")
            self._band(e["output"], e["hz"], f"acquisition {key[0]}/{key[1]}")
            out.append(e)
        if not out:
            _refuse("the schedule acquires nothing")
        return out

    def committed(self, clock, hz, what):
        value = self.lab.clocks.get(clock)
        if value is None:
            _refuse(f"{what}: the frequency of {clock} is not committed yet")
        if abs(hz - value) > FREQUENCY_TOLERANCE_HZ:
            _refuse(f"{what}: the clock {clock} is at {hz:.9g} Hz but the committed value is {value:.9g} Hz; gates and "
                    "readout run at the committed frequencies, and a detuned or swept clock is only simulated as spectroscopy")

    # ------------------------------------------------------------------ segments
    def segments(self):
        """Cut the schedule at its resets. Returns [(reset or None, items)], items in time order."""
        tones = sorted((t for port in self.tones.values() for t in port), key=lambda t: (t["t"], t["port"]))
        items = [e for e in self.flat if e["op"] in ("reset", "acquire", "set_freq", "shift_phase", "reset_phase")
                 or (e["op"] == "play" and (e["family"] == "fl" or "gate" in e))]
        items += [{**t, "op": "tone", "order": -1} for t in tones]
        rank = {"reset_phase": 0, "set_freq": 0, "shift_phase": 0, "reset": 1, "play": 2, "tone": 3, "acquire": 4}
        items.sort(key=lambda e: (e["t"], rank[e["op"]], e["order"]))
        out, current, reset, busy = [], [], None, 0
        for e in items:
            if e["op"] == "reset":
                if e["duration_ns"] < RESET_MIN_NS:
                    _refuse(f"reset at {e['t']} ns lasts {e['duration_ns']} ns; a reset shorter than {RESET_MIN_NS} ns "
                            "would leave the cell excited, which is not simulated")
                if busy > e["t"]:
                    _refuse(f"reset at {e['t']} ns: a pulse or an acquisition is still running")
                out.append((reset, current))
                current, reset, busy = [], e, e["t"] + e["duration_ns"]
                continue
            if e["op"] in ("play", "tone", "acquire"):
                if reset is not None and e["t"] < reset["t"] + reset["duration_ns"]:
                    _refuse(f"{e['op']} at {e['t']} ns falls inside a reset")
                if reset is None and e["scope"]:
                    _refuse(f"{e['op']} at {e['t']} ns is repeated but no reset precedes it inside the repeated block")
                if reset is not None and reset["scope"][:len(e["scope"])] != e["scope"]:
                    _refuse(f"{e['op']} at {e['t']} ns is inside a repeated block but its reset is outside, so only "
                            "the first pass would start from the ground state")
                busy = max(busy, e["stop"] if e["op"] == "tone" else e["t"] + e["duration_ns"])
            current.append(e)
        out.append((reset, current))
        return out


# ---------------------------------------------------------------------- kinds
def _passes(reader):
    if reader.dc is None:
        return (None,), False
    return tuple(reader.dc[reader.cell]), True


def _measured(reader, items, what):
    """(acquisitions, readout start) of one segment: the time all its readout tones start, None if silent."""
    starts, out = set(), []
    for e in items:
        if e["op"] != "acquire":
            continue
        tone = reader.readout_tone(e)
        if tone is not None:
            if len(tone["amplitudes"]) != 1:
                _refuse(f"port {e['port']}: the readout tone changes amplitude")
            if tone["stop"] - tone["t"] < READOUT_MIN_NS:
                _refuse(f"port {e['port']}: a readout tone must last at least {READOUT_MIN_NS} ns")
            reader.committed(e["clock"], tone["hz"], f"readout of {e['label']}")
            reader._band(e["output"], tone["hz"], f"readout tone of {e['label']}")
            starts.add(tone["t"])
        out.append((e, tone))
    if len(starts) > 1:
        _refuse(f"{what}: the readouts of one shot start at different times ({sorted(starts)} ns); the lab reads both "
                "qubits in one multiplexed readout, so start them together")
    return out, (starts.pop() if starts else None)


def _first_readout(items):
    times = [e["t"] for e in items if e["op"] in ("tone", "acquire") and e.get("family", "res") == "res"]
    return min(times) if times else None


def _gate(reader, e):
    gate = e["gate"]
    level = 1 if gate["name"] == "rxy" else 2
    if e["family"] != "mw" or gate["qubit"] != e["label"]:
        _refuse(f"gate at {e['t']} ns: a gate on {gate['qubit']} is played on that qubit's own drive line")
    if e["clock"] != f"{e['label']}.{'01' if level == 1 else '12'}":
        _refuse(f"gate at {e['t']} ns: {gate['name']} uses the clock {e['label']}.{'01' if level == 1 else '12'}")
    if e["duration_ns"] != GATE_NS:
        _refuse(f"gate at {e['t']} ns lasts {e['duration_ns']} ns; the lab's calibrated gate lasts {GATE_NS} ns")
    reader.committed(e["clock"], e["hz"], f"gate at {e['t']} ns")
    reader._band(e["output"], e["hz"], f"gate at {e['t']} ns")
    return reader.members.index(e["label"]), level, float(np.deg2rad(gate["theta_deg"])), gate["phi_deg"]


class _Compress:
    """Simulated time: the schedule with every gate window cut out."""

    def __init__(self, windows):
        merged = []
        for start, stop in sorted(windows):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], stop)
            else:
                merged.append([start, stop])
        self.starts = [m[0] for m in merged]
        self.stops = [m[1] for m in merged]
        self.before = np.concatenate([[0], np.cumsum([b - a for a, b in merged])]).astype(int)

    def __call__(self, t):
        index = bisect_right(self.starts, t)
        covered = int(self.before[index])
        if index and t < self.stops[index - 1]:
            covered -= self.stops[index - 1] - t
        return t - covered


def _gates_shot(reader, items, wave_id, counts):
    acquisitions, readout = _measured(reader, items, "gates")
    cz = f"{reader.cell}.cz"
    gates, flux = [], []
    shift = {}
    for e in items:
        if e["op"] == "set_freq" and e["clock"] != cz and not e["clock"].endswith(".ro"):
            _refuse(f"set_freq at {e['t']} ns: the frequency of {e['clock']} cannot change in a gates request; gates "
                    "run at the committed clock, and a frequency sweep of a drive line is only simulated as spectroscopy")
        if e["op"] == "shift_phase" and e["clock"] != cz:
            shift[e["clock"]] = shift.get(e["clock"], 0.0) + e["deg"]
        if e["op"] == "reset_phase" and e["clock"] != cz and not e["clock"].endswith(".ro"):
            if any(g[5] == e["clock"] for g in gates):
                _refuse(f"reset_phase at {e['t']} ns: a phase reset of {e['clock']} between two gates of one shot is not simulated")
            shift.pop(e["clock"], None)
        if e["op"] == "tone" and e["family"] == "mw":
            _refuse(f"pulse at {e['t']} ns on {e['port']}: a microwave pulse that is not a gate is not simulated in a "
                    "gates request (single-qubit gates are ideal)")
        if e["op"] != "play":
            continue
        if "gate" in e:
            role, level, theta, phi = _gate(reader, e)
            gates.append((e["t"], role, level, theta, float(np.deg2rad(phi + shift.get(e["clock"], 0.0))), e["clock"]))
            continue
        if "wf_q" in e:
            _refuse(f"flux pulse at {e['t']} ns: the envelope of a flux pulse must be real")
        low, high = LIMITS["duration"]
        if e["duration_ns"] % 4 or not round(low*1e9) <= e["duration_ns"] <= round(high*1e9):
            _refuse(f"flux pulse at {e['t']} ns lasts {e['duration_ns']} ns; flux pulses last 8 to 2000 ns on the 4 ns grid")
        tone = DOWNCONVERT_HZ - e["hz"]
        low, high = LIMITS["drive_frequency"]
        if not low <= tone <= high:
            _refuse(f"flux pulse at {e['t']} ns: the tone {DOWNCONVERT_HZ:.4g} Hz - clock = {tone:.6g} Hz is outside [{low:g}, {high:g}] Hz")
        reader._band(e["output"], e["hz"], f"flux pulse at {e['t']} ns")
        flux.append(e)
    gates.sort()
    first = _first_readout(items)
    for start, stop, what in [(g[0], g[0] + GATE_NS, "gate") for g in gates] + [(f["t"], f["t"] + f["duration_ns"], "flux pulse") for f in flux]:
        if first is not None and stop > first:
            _refuse(f"{what} at {start} ns: the readout of this shot has already started; a qubit cannot be driven "
                    "again until it is reset")
    for a, b in zip(flux, flux[1:]):
        if b["t"] < a["t"] + a["duration_ns"]:
            _refuse(f"flux pulses at {a['t']} and {b['t']} ns overlap; their sum is not simulated")
    for g in gates:
        if any(f["t"] < g[0] + GATE_NS and f["t"] + f["duration_ns"] > g[0] for f in flux):
            _refuse(f"gate at {g[0]} ns overlaps a flux pulse; gates are instantaneous and cannot run during a pulse")
        if any(h is not g and h[1] == g[1] and h[0] < g[0] + GATE_NS and h[0] + GATE_NS > g[0] for h in gates):
            _refuse(f"two gates on one qubit overlap at {g[0]} ns")
    if readout is None:
        return acquisitions, None
    tau = _Compress([(g[0], g[0] + GATE_NS) for g in gates])

    # The flux carrier: phase zero at the start of the shot's first pulse, running on from there.
    phases, anchored, phase, last, tone = {}, False, 0.0, 0, 0.0
    for e in items:
        on_cz = e.get("clock") == cz
        if on_cz and e["op"] in ("set_freq", "shift_phase", "reset_phase"):
            if any(f["t"] < e["t"] < f["t"] + f["duration_ns"] for f in flux):
                _refuse(f"{e['op']} at {e['t']} ns falls inside a flux pulse")
            if anchored:
                now = tau(e["t"])
                phase += 2*np.pi*tone*(now - last)*1e-9
                last = now
                if e["op"] == "set_freq":
                    tone = DOWNCONVERT_HZ - e["hz"]
                elif e["op"] == "shift_phase":
                    phase -= np.deg2rad(e["deg"])        # the tone is the lower sideband of the clock
                else:
                    phase = 0.0
        elif e["op"] == "play" and "gate" not in e:
            own = -np.deg2rad(e["phase_deg"]) + (np.pi if e["gain"] < 0 else 0.0)
            now = tau(e["t"])
            if not anchored:
                anchored, phase = True, -own
            else:
                phase += 2*np.pi*tone*(now - last)*1e-9
            last, tone = now, DOWNCONVERT_HZ - e["hz"]
            phases[e["order"]] = float(math.remainder(phase + own, 2*np.pi)) if phase + own else 0.0

    # Steps in simulated time. While the cell is in its ground state nothing evolves, so leading idle time
    # and a flux pulse on the ground state are dropped.
    ops = sorted([(g[0], 0, g) for g in gates] + [(f["t"], 1, f) for f in flux], key=lambda o: (o[0], o[1], o[2][1] if o[1] == 0 else 0))
    raw, end, ground = [], None, True
    limit = round(LIMITS["relax_delay"][1]*1e9)

    def idle(until):
        gap = tau(until) - end
        if gap > limit:
            _refuse(f"a delay of {gap} ns inside one shot; delays are limited to {limit} ns")
        if gap > 0:
            raw.append(("idle", int(gap)))

    for start, is_flux, op in ops:
        if not ground:
            idle(start)
        if is_flux:
            if not ground:
                raw.append(("flux", wave_id(op["wf"]), op["duration_ns"], abs(op["gain"]), DOWNCONVERT_HZ - op["hz"], phases[op["order"]]))
                counts["hz"].add(DOWNCONVERT_HZ - op["hz"]); counts["gain"].add(abs(op["gain"])); counts["ns"].add(op["duration_ns"])
            end = tau(start) + op["duration_ns"]
        else:
            raw.append(("gate",) + op[1:5])
            ground, end = False, tau(start)
    if not ground:
        idle(readout)

    prep, steps, pending, evolved, levels, bound = [], [], [], False, [0, 0], 0
    for step in raw:
        if step[0] == "gate":
            if evolved:
                pending.append(step)
            else:
                prep.append(step[1:])
                levels[step[1]] = max(levels[step[1]], step[2])
            continue
        if not evolved:
            evolved, bound = True, sum(levels)
            if bound > 2:
                _refuse("a shot prepares more than two excitations and then waits or plays a flux pulse; the cell model "
                        "holds at most two excitations (for example |2> on one qubit with the other qubit excited)")
        for gate in pending:
            if bound > 1:
                _refuse("a gate stands between two delays or flux pulses while two excitations may be in the cell; "
                        "the cell model holds at most two excitations, so such a gate is exact only with one "
                        "excitation. Put gates before the first pulse or right before the readout")
            bound += 1
            steps.append(gate)
        pending = []
        steps.append(step)
    return acquisitions, Shot(tuple(prep), tuple(steps), tuple(g[1:] for g in pending))


def _relaxation_shot(reader, items):
    acquisitions, readout = _measured(reader, items, "relaxation")
    gates = []
    for e in items:
        if e["op"] in ("set_freq", "shift_phase", "reset_phase") and not e["clock"].endswith(".ro"):
            _refuse(f"{e['op']} at {e['t']} ns: a relaxation request holds pi pulses, a delay and a readout only")
        if e["op"] == "tone" and e["family"] == "mw" or e["op"] == "play" and "gate" not in e:
            _refuse(f"pulse at {e['t']} ns: a relaxation request holds pi pulses, a delay and a readout only")
        if e["op"] == "play":
            role, level, theta, _ = _gate(reader, e)
            if level != 1 or abs(abs(theta) - np.pi) > 1e-9:
                _refuse(f"gate at {e['t']} ns: a relaxation request excites with pi pulses (rxy, theta 180) only")
            gates.append((e["t"], role))
    first = _first_readout(items)
    if first is not None and any(t + GATE_NS > first for t, _ in gates):
        _refuse("a gate after the readout has started; a qubit cannot be driven again until it is reset")
    if len({role for _, role in gates}) != len(gates):
        _refuse("relaxation: one pi pulse per qubit")
    if readout is None:
        return acquisitions, None
    tau = _Compress([(t, t + GATE_NS) for t, _ in gates])
    if len({tau(t) for t, _ in gates}) > 1:
        _refuse("relaxation: the pi pulses of one shot must be played together")
    delay = tau(readout) - tau(gates[0][0]) if gates else 0
    limit = round(LIMITS["relax_delay"][1]*1e9)
    if delay > limit:
        _refuse(f"a delay of {delay} ns inside one shot; delays are limited to {limit} ns")
    return acquisitions, Relaxation(tuple(sorted(role for _, role in gates)), int(delay))


def _spectroscopy_shot(reader, items):
    acquisitions, readout = _measured(reader, items, "spectroscopy")
    gates, pulses = [], []
    for e in items:
        if e["op"] in ("shift_phase", "reset_phase") and not e["clock"].endswith(".ro"):
            _refuse(f"{e['op']} at {e['t']} ns: clock phases have no meaning in a spectroscopy request")
        if e["op"] == "play" and "gate" not in e:
            _refuse(f"flux pulse at {e['t']} ns: a spectroscopy request drives a qubit line only")
        if e["op"] == "play":
            gates.append((e["t"],) + _gate(reader, e))
        if e["op"] == "tone" and e["family"] == "mw":
            pulses.append(e)
    if readout is None:
        if gates or pulses:
            _refuse("spectroscopy: a shot that drives a qubit needs a readout tone")
        return acquisitions, None
    if len(pulses) != 1 or len(gates) > 1:
        _refuse("spectroscopy: one shot is an optional pi pulse, one drive pulse and the readout")
    pulse = pulses[0]
    plays = [e for e in reader.flat if e["op"] == "play" and e["port"] == pulse["port"] and "gate" not in e
             and pulse["t"] <= e["t"] < pulse["stop"]]
    if len(plays) != 1 or plays[0]["t"] != pulse["t"] or plays[0]["duration_ns"] != pulse["stop"] - pulse["t"] or "wf_q" in plays[0]:
        _refuse("spectroscopy: the drive pulse must be one soft-square pulse (the shape the cell's spectroscopy model integrates)")
    play = plays[0]
    length = play["duration_ns"]
    if length % 4 or np.max(np.abs(np.asarray(reader.doc["waveforms"][play["wf"]]) - _soft_square_samples(max(4, length)))) > 1e-9:
        _refuse("spectroscopy: the drive pulse must be one soft-square pulse on the 4 ns grid (the shape the cell's "
                "spectroscopy model integrates)")
    amplitude = abs(play["gain"])
    if amplitude > SPECTROSCOPY_AMPLITUDE_MAX:
        _refuse(f"spectroscopy: drive amplitude {amplitude:g} above {SPECTROSCOPY_AMPLITUDE_MAX:g}")
    role = reader.members.index(pulse["label"])
    transition = 2 if play["clock"].endswith(".12") else 1
    low, high = LIMITS["qubit_frequency"]
    if not low <= pulse["hz"] <= high:
        _refuse(f"spectroscopy: drive frequency {pulse['hz']:.6g} Hz outside [{low:g}, {high:g}] Hz")
    reader._band(play["output"], pulse["hz"], "spectroscopy drive pulse")
    if transition == 2:
        if len(gates) != 1 or gates[0][1] != role or gates[0][2] != 1 or abs(abs(gates[0][3]) - np.pi) > 1e-9 or gates[0][0] + GATE_NS != pulse["t"]:
            _refuse("spectroscopy on the 12 clock: prepare |1> with a pi pulse on the same qubit, immediately before the drive pulse")
    elif gates:
        _refuse("spectroscopy on the 01 clock takes no gate before the drive pulse")
    if readout != pulse["stop"]:
        _refuse("spectroscopy: the readout must start when the drive pulse ends")
    return acquisitions, Spectroscopy(role, transition, length, amplitude, pulse["hz"])


def _cell_plan(reader):
    lab, kind, doc = reader.lab, reader.kind, reader.doc
    passes, dc_requested = _passes(reader)
    all_acquisitions = {e["order"] for e in reader.acquisitions(LIMITS["shots"])}
    waves, counts = {}, {"hz": set(), "gain": set(), "ns": set()}

    def wave_id(index):
        return waves.setdefault(tuple(doc["waveforms"][index]), len(waves))

    shots, index_of, bins, points = [], {}, [], 0
    for reset, items in reader.segments():
        if not any(e["op"] in ("play", "tone", "acquire") for e in items):
            continue
        if kind == "gates":
            acquisitions, shot = _gates_shot(reader, items, wave_id, counts)
        elif kind == "relaxation":
            acquisitions, shot = _relaxation_shot(reader, items)
        else:
            acquisitions, shot = _spectroscopy_shot(reader, items)
        if not acquisitions:
            continue
        points += 1
        number = None
        if shot is not None:
            number = index_of.setdefault(shot, len(shots))
            if number == len(shots):
                shots.append(shot)
        for e, tone in acquisitions:
            bins.append(Bin(e["channel"], e["index"], e["bin_mode"], e["shots"], reader.members.index(e["label"]),
                            number if tone is not None else None))
    assert len(bins) == len(all_acquisitions)
    points *= len(passes)
    if points > LIMITS["max_grid_points"]:
        _refuse(f"{points} points (shots times DC currents); a request is limited to {LIMITS['max_grid_points']}")
    if sum(b.shots for b in bins if b.mode == "append")*len(passes) > ev.CAPS.shot_bins:
        _refuse(f"more than {ev.CAPS.shot_bins} single-shot values requested; use fewer shots or average mode")
    profile = lab.profile
    if kind == "gates":
        tones = sorted(counts["hz"])
        if profile.gate_max_span_hz is not None and len(tones) > LIMITS["max_working_points"] \
                and tones[-1] - tones[0] > profile.gate_max_span_hz + 1e-6:
            _refuse(f"the flux tones span {tones[-1] - tones[0]:.6g} Hz over {len(tones)} frequencies; a sweep is limited "
                    f"to {profile.gate_max_span_hz:g} Hz, so recentre separate windows")
        for name, values in (("frequencies", counts["hz"]), ("amplitudes", counts["gain"]), ("durations", counts["ns"])):
            if len(values) > profile.gate_max_axis_points:
                _refuse(f"{len(values)} different flux-pulse {name}; a request is limited to {profile.gate_max_axis_points}")
    if kind == "spectroscopy":
        hz = sorted({s.hz for s in shots})
        if hz and hz[-1] - hz[0] > profile.spectroscopy_max_span_hz + 1e-6:
            _refuse(f"the drive frequencies span {hz[-1] - hz[0]:.6g} Hz; spectroscopy is limited to "
                    f"{profile.spectroscopy_max_span_hz:g} Hz per request, so use separately centred windows")
        if len(hz) > profile.spectroscopy_max_frequency_points:
            _refuse(f"{len(hz)} drive frequencies; spectroscopy is limited to {profile.spectroscopy_max_frequency_points}")
        if dc_requested and (len(passes) > profile.spectroscopy_max_bias_points
                             or max(passes) - min(passes) > profile.spectroscopy_max_bias_span_a + 1e-15):
            _refuse(f"the DC sweep exceeds {profile.spectroscopy_max_bias_points} currents or "
                    f"{profile.spectroscopy_max_bias_span_a:g} A of span")

    run = doc["duration_ns"]*1e-9*doc["repetitions"]*len(passes)
    if kind == "spectroscopy":
        start = lab.parking.get(reader.cell) or 0.0
        ramp = settle = 0.0
        if dc_requested:
            ramp = float(np.abs(np.diff(np.r_[start, passes, start])).sum()/profile.bias_ramp_a_per_s)
            settle = len(passes)*profile.bias_settle_s
        seconds = profile.spectroscopy_overhead_s + ramp + settle + run
    else:
        seconds = lab.cost.node_overhead + (len(passes)*lab.cost.dc_settle if dc_requested else 0.0) \
            + points*lab.cost.point_overhead + run
    seconds += LO_CHANGE_S*len(reader.lo_changes)
    by_id = [None]*len(waves)
    for samples, number in waves.items():
        by_id[number] = samples
    program = None
    if kind == "gates":
        program = _program(shots)
        pulses = sum(len(members) for what, members in program.work if what == "flux")*len(passes)
        if pulses > LIMITS["max_grid_points"]:
            _refuse(f"{pulses} different flux pulses to integrate (pulses times DC currents); a request is limited "
                    f"to {LIMITS['max_grid_points']}")
    return Plan(kind, doc, reader.cell, passes, dc_requested, reader.lo_changes, shots, bins, by_id, points,
                float(seconds), None, program)


def _uniform(values, what, tolerance):
    values = np.asarray(values, float)
    if values.size > 1 and np.max(np.abs(values - np.linspace(values[0], values[-1], values.size))) > tolerance:
        _refuse(f"first-light scan: the {what} must be evenly spaced")
    return values


def _discovery_plan(reader):
    lab, doc = reader.lab, reader.doc
    settings = lab.discovery
    if settings is None:
        _refuse("first-light scans are not available: this lab starts from disclosed qubit frequencies")
    acquisitions = reader.acquisitions((64, 8192))
    if any(e["op"] in ("reset_phase", "shift_phase") and not e["clock"].endswith(".ro") for e in reader.flat):
        _refuse("first-light scan: clock phases have no meaning in a steady-state scan")
    busy = sorted([(t["t"], t["stop"]) for port in reader.tones.values() for t in port]
                  + [(e["t"], e["t"] + e["duration_ns"]) for e in reader.flat if e["op"] in ("play", "acquire")])
    began, ends = [start for start, _ in busy], []
    for _, stop in busy:
        ends.append(max(stop, ends[-1]) if ends else stop)         # the latest end among everything begun so far
    for e in reader.flat:
        # A reset in a first-light scan is a wait; the steady-state model needs no minimum, only a quiet line.
        if e["op"] == "reset":
            earlier = bisect_left(began, e["t"] + e["duration_ns"])     # what begins before the reset ends
            if earlier and ends[earlier - 1] > e["t"]:
                _refuse(f"reset at {e['t']} ns: a pulse or an acquisition runs during the reset")
    qubits = {e["label"] for e in acquisitions}
    driven = {t["label"] for port in reader.tones.values() for t in port} | {e["label"] for e in reader.flat if e["op"] == "play"}
    if len(qubits | driven) != 1:
        _refuse("first-light scan: one request addresses one qubit")
    qubit = qubits.pop()
    if len({e["shots"] for e in acquisitions}) != 1 or any(e["bin_mode"] != "average" for e in acquisitions):
        _refuse("first-light scan: every acquisition is averaged over the same number of shots (bin mode average)")
    if doc["duration_ns"] < DISCOVERY_POINT_NS*len(acquisitions):
        _refuse(f"first-light scan: the schedule must give every point at least {DISCOVERY_POINT_NS} ns "
                "(the scan is a steady-state measurement)")
    drives = reader.tones.get(f"{qubit}:mw", [])
    gates = sorted((e for e in reader.flat if e["op"] == "play" and "gate" in e), key=lambda e: e["t"])
    drive_starts, gate_starts = [d["t"] for d in drives], [g["t"] for g in gates]
    points, previous = [], -1
    for e in acquisitions:
        tone = reader.readout_tone(e)
        if tone is None or len(tone["amplitudes"]) != 1 or tone["stop"] - tone["t"] < READOUT_MIN_NS:
            _refuse("first-light scan: every acquisition lies inside its own readout tone of constant amplitude, "
                    f"at least {READOUT_MIN_NS} ns long")
        if tone["t"] <= previous:
            _refuse("first-light scan: one acquisition per readout tone")
        # What starts after the previous point's readout and before this one's ends belongs to this point.
        mine = drives[bisect_right(drive_starts, previous):bisect_left(drive_starts, tone["stop"])]
        mine_gates = gates[bisect_right(gate_starts, previous):bisect_left(gate_starts, tone["stop"])]
        if len(mine) > 1 or len(mine_gates) > 1:
            _refuse("first-light scan: at most one pi pulse and one drive tone per point")
        point = {"ro": tone["hz"], "bin": e}
        if mine:
            drive = mine[0]
            if drive["stop"] > tone["t"] or drive["stop"] - drive["t"] < DISCOVERY_DRIVE_MIN_NS or len(drive["amplitudes"]) != 1:
                _refuse(f"first-light scan: the drive tone has one amplitude, lasts at least {DISCOVERY_DRIVE_MIN_NS} ns "
                        "and ends before the readout starts")
            point.update(transition="f12" if drive["clock"].endswith(".12") else "f01", x=drive["hz"],
                         a=next(iter(drive["amplitudes"])))
            if mine_gates:
                role, level, theta, _ = _gate(reader, mine_gates[0])
                if level != 1 or abs(abs(theta) - np.pi) > 1e-9 or mine_gates[0]["t"] + GATE_NS > drive["t"]:
                    _refuse("first-light scan: the only gate is the pi pulse at the committed f01 before a 12 drive tone")
            if (point["transition"] == "f12") != bool(mine_gates):
                _refuse("first-light scan: a 12 drive tone follows a pi pulse at the committed f01; a 01 drive tone takes no gate")
        else:
            if mine_gates:
                _refuse("first-light scan: a gate without a drive tone")
            point.update(transition="readout", x=tone["hz"], a=None)
        points.append(point)
        previous = tone["stop"] - 1
    transitions = {p["transition"] for p in points}
    if len(transitions) != 1:
        _refuse("first-light scan: one request scans one transition")
    transition = transitions.pop()
    if transition != "readout":
        for p in points:
            reader.committed(f"{qubit}.ro", p["ro"], "first-light two-tone scan")
    xs = sorted({p["x"] for p in points})
    rows = sorted({p["a"] for p in points}) if transition != "readout" else [None]
    if len(points) != len(xs)*len(rows) or len({(p["a"], p["x"]) for p in points}) != len(points):
        _refuse("first-light scan: the points must form a full grid of drive amplitudes and frequencies, each once")
    if not 5 <= len(xs) <= 1001:
        _refuse("first-light scan: 5 to 1001 frequency points")
    xs = _uniform(xs, "frequencies", FREQUENCY_TOLERANCE_HZ)
    ladder = None
    if transition != "readout":
        scale = settings.spec_amplitude_12_scale if transition == "f12" else 1.0
        low, high = scale*settings.spec_amplitude_min, scale*settings.spec_amplitude_max
        most = int(settings.spec_amplitudes(transition).size)
        if len(rows) > most or rows[0] < low*(1 - 1e-9) or rows[-1] > high*(1 + 1e-9):
            _refuse(f"first-light scan: up to {most} drive amplitudes in [{low:g}, {high:g}] for the "
                    f"{transition[1:]} transition")
        rows = _uniform(rows, "drive amplitudes", 1e-9)
        if not (len(rows) == settings.spec_amplitudes(transition).size and np.allclose(rows, settings.spec_amplitudes(transition), rtol=1e-9, atol=0)):
            ladder = (float(rows[0]), float(rows[-1]), int(len(rows)))
    column = {float(x): i for i, x in enumerate(xs)}
    row = {None if a is None else float(a): i for i, a in enumerate(rows)}
    bins = [Bin(p["bin"]["channel"], p["bin"]["index"], "average", p["bin"]["shots"], None, None,
                (row[p["a"]], column[p["x"]])) for p in points]
    action = {"qubit": qubit, "node": NODE_OF[transition],
              "sweeps": {"frequencies": [float((xs[0] + xs[-1])/2), float(xs[-1] - xs[0]), int(len(xs))]},
              "shots": int(points[0]["bin"]["shots"])}
    seconds = DISCOVERY_OVERHEAD_S + doc["duration_ns"]*1e-9*doc["repetitions"] + LO_CHANGE_S*len(reader.lo_changes)
    return Plan("discovery", doc, None, (None,), False, reader.lo_changes, [], bins, [], len(points), float(seconds),
                {"action": action, "transition": transition, "ladder": ladder, "frequencies": [float(x) for x in xs]})


def build(doc, lab: Lab) -> Plan:
    """The plan of a validated event list, or ``Rejected`` with the reason."""
    reader = _Reader(doc, lab)
    return _discovery_plan(reader) if reader.kind == "discovery" else _cell_plan(reader)
