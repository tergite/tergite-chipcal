"""The event list (schema ``chipcal.events/1``): one compiled schedule as plain JSON.

An event list describes what the instrument would play, close to the compiled program: a table of waveforms
sampled on the 1 ns grid, and timed events that play them, acquire, set a clock's frequency, shift or reset its
phase, reset the qubits, or repeat a block. Ports, clocks and the LO of every output are kept even where the
physics does not use them yet. Where a pulse came from a gate, the gate's identity sits next to the pulse.

    {"schema": "chipcal.events/1",
     "experiment": "gates",                      # which simulator: discovery, spectroscopy, relaxation, gates
     "cell": "c0",                               # the coupler whose cell is measured (not for discovery)
     "repetitions": 1,                           # how often the whole schedule is played
     "duration_ns": 250000,                      # length of one repetition
     "settings": {"lo_hz": {"readout:q0": 6.9e9, "drive:q0": 4.8e9, "flux:c0": 3.9e9},
                  "dc_a": {"c0": [1.0e-3, 1.1e-3]}},        # optional: one pass per DC current
     "clocks_hz": {"q0.01": 4.85e9, "q0.ro": 6.95e9, "c0.cz": 4.0e9},
     "waveforms": [[0.0, 0.5, 1.0, ...], ...],   # unit-scale envelopes, one sample per nanosecond
     "events": [
       {"t": 0, "op": "reset", "qubits": ["q0", "q1"], "duration_ns": 246000},
       {"t": 246000, "op": "play", "port": "q0:mw", "clock": "q0.01", "wf": 1, "gain": 0.1, "phase_deg": 0,
        "duration_ns": 40, "gate": {"name": "rxy", "qubit": "q0", "theta_deg": 180, "phi_deg": 0}},
       {"t": 246040, "op": "play", "port": "c0:fl", "clock": "c0.cz", "wf": 0, "gain": 0.2, "phase_deg": 0,
        "duration_ns": 280},
       {"t": 246320, "op": "offset", "port": "q0:res", "clock": "q0.ro", "i": 0.02, "q": 0},
       {"t": 246540, "op": "acquire", "port": "q0:res", "clock": "q0.ro", "duration_ns": 2500,
        "channel": 0, "index": 0, "protocol": "ssb", "bin_mode": "average"},
       {"t": 249320, "op": "offset", "port": "q0:res", "clock": "q0.ro", "i": 0, "q": 0}]}

Times are whole nanoseconds from the start of the enclosing block. A ``loop`` event holds a ``body`` of events,
its ``duration_ns`` is one pass of the body, and it occupies ``repetitions * duration_ns``. Idle time is the gaps.

This module checks the *shape* of a request: types, key names, ranges that hold for every chip, and the size
caps. ``chipcal.schedule.plan`` then decides what the request means and whether the lab can do it. Both raise
``Rejected`` with a message that describes the request and never the chip.

The checker is hand-written, so the package gains no dependency. It accepts exactly the keys below, rejects
duplicate keys, NaN, infinities, booleans where numbers are expected and anything over a cap, and returns the
canonical form: known keys only, integers as integers, every other number as a float.
"""
from __future__ import annotations

import json
import math
import re
from bisect import bisect_left
from dataclasses import dataclass

SCHEMA = "chipcal.events/1"
KINDS = ("discovery", "spectroscopy", "relaxation", "gates")
OPS = ("reset", "play", "offset", "acquire", "set_freq", "shift_phase", "reset_phase", "loop")
GATES = ("rxy", "rxy12")
BIN_MODES = ("average", "append")
SAMPLE_MAX = 1.0 + 1e-9

_LABEL = r"(?:0|[1-9][0-9]?)"
PORT = re.compile(rf"(?:q{_LABEL}:(?:mw|res)|c{_LABEL}:fl)\Z")
CLOCK = re.compile(rf"(?:q{_LABEL}\.(?:01|12|ro)|c{_LABEL}\.cz)\Z")
QUBIT = re.compile(rf"q{_LABEL}\Z")
COUPLER = re.compile(rf"c{_LABEL}\Z")
OUTPUT = re.compile(rf"(?:readout:q{_LABEL}|drive:q{_LABEL}|flux:c{_LABEL})\Z")


class Rejected(ValueError):
    """A request the environment refuses. The message describes the request against public limits."""


@dataclass(frozen=True)
class Caps:
    """Size limits of one request. They bound the work a request can cause before anything is simulated."""
    request_bytes: int = 16_000_000         # the node grammar's largest sweeps are 6 to 7 MB as hand-built lists
    events: int = 100_000
    loop_depth: int = 4
    waveforms: int = 1024
    waveform_samples: int = 16_384          # one waveform; the sequencer's waveform memory
    total_samples: int = 1_048_576          # all waveforms of a request
    bins: int = 10_000                      # acquisitions in one repetition: both qubits of the node grammar's
                                            # 5000 points (a first-light scan has at most 1001 x 5)
    repetitions: int = 8_192                # of the schedule or of one loop
    schedule_ns: int = 20_000_000_000       # one repetition of the schedule
    dc_values: int = 101
    channels: int = 64
    shot_bins: int = 1_048_576              # bins times shots returned shot by shot (append mode)


CAPS = Caps()


def _fail(path: str, message: str):
    raise Rejected(f"{path}: {message}" if path else message)


def _name(key) -> str:
    return repr(str(key)[:40])


def _object(value, path, required, optional=()):
    if type(value) is not dict:
        _fail(path, "an object is required")
    for key in value:
        if key not in required and key not in optional:
            _fail(path, f"unknown key {_name(key)}")
    for key in required:
        if key not in value:
            _fail(path, f"missing key {_name(key)}")
    return value


def _integer(value, path, low, high):
    if type(value) is not int or not low <= value <= high:
        _fail(path, f"an integer in [{low}, {high}] is required")
    return value


def _number(value, path, low, high):
    ok = type(value) in (int, float) and (type(value) is float or abs(value) < 2**63)
    if not ok or not math.isfinite(value) or not low <= value <= high:
        _fail(path, f"a finite number in [{low:g}, {high:g}] is required")
    return float(value)


def _string(value, path, pattern, what):
    if type(value) is not str or len(value) > 16 or not pattern.match(value):
        _fail(path, f"{what} required")
    return value


def _choice(value, path, choices):
    if type(value) is not str or value not in choices:
        _fail(path, f"one of {list(choices)} is required")
    return value


def _array(value, path, low, high):
    if type(value) is not list or not low <= len(value) <= high:
        _fail(path, f"a list of {low} to {high} entries is required")
    return value


def _gate(value, path):
    _object(value, path, ("name", "qubit", "theta_deg", "phi_deg"))
    return {"name": _choice(value["name"], f"{path}.name", GATES),
            "qubit": _string(value["qubit"], f"{path}.qubit", QUBIT, "a qubit label such as 'q0'"),
            "theta_deg": _number(value["theta_deg"], f"{path}.theta_deg", -360.0, 360.0),
            "phi_deg": _number(value["phi_deg"], f"{path}.phi_deg", -1e6, 1e6)}


class _Walk:
    """Checks the event tree and counts what the caps limit."""

    def __init__(self, caps: Caps, waveforms: list):
        self.caps, self.waveforms = caps, waveforms
        self.events = 0
        self.bins = 0

    def block(self, events, path, duration, depth):
        out = []
        for position, event in enumerate(_array(events, path, 0, self.caps.events)):
            self.events += 1
            if self.events > self.caps.events:
                _fail("events", f"more than {self.caps.events} events")
            out.append(self.event(event, f"{path}[{position}]", duration, depth))
        # Nothing may run beside a repeated block: one pass over the schedule then gives every event's order.
        loops = sorted((e["t"], e["t"] + e["repetitions"]*e["duration_ns"]) for e in out if e["op"] == "loop")
        if loops:
            if any(nxt[0] < prev[1] for prev, nxt in zip(loops, loops[1:])):
                _fail(path, "two loops overlap")
            starts = [start for start, _ in loops]
            for event in out:
                if event["op"] == "loop":
                    continue
                begin, end = event["t"], event["t"] + event.get("duration_ns", 0)
                index = bisect_left(starts, max(end, begin + 1)) - 1
                if index >= 0 and loops[index][1] > begin and (loops[index][0] < begin or end > begin):
                    _fail(path, "an event overlaps a loop in the same block")
        return out

    def event(self, event, path, block_ns, depth):
        if type(event) is not dict:
            _fail(path, "an object is required")
        op = _choice(event.get("op"), f"{path}.op", OPS)
        start = _integer(event.get("t"), f"{path}.t", 0, block_ns)
        port = lambda: _string(event["port"], f"{path}.port", PORT, "a port such as 'q0:mw', 'q0:res' or 'c0:fl'")   # noqa: E731
        clock = lambda: _string(event["clock"], f"{path}.clock", CLOCK, "a clock such as 'q0.01', 'q0.ro' or 'c0.cz'")  # noqa: E731

        def span(low=1):
            length = _integer(event["duration_ns"], f"{path}.duration_ns", low, block_ns)
            if start + length > block_ns:
                _fail(path, "the event ends after its block")
            return length

        if op == "reset":
            _object(event, path, ("t", "op", "qubits", "duration_ns"))
            qubits = [_string(q, f"{path}.qubits[{i}]", QUBIT, "a qubit label such as 'q0'")
                      for i, q in enumerate(_array(event["qubits"], f"{path}.qubits", 1, 64))]
            if len(set(qubits)) != len(qubits):
                _fail(f"{path}.qubits", "a qubit is named twice")
            return {"t": start, "op": op, "qubits": qubits, "duration_ns": span()}
        if op == "play":
            _object(event, path, ("t", "op", "port", "clock", "wf", "gain", "phase_deg", "duration_ns"), ("wf_q", "gate"))
            length = span()
            out = {"t": start, "op": op, "port": port(), "clock": clock(),
                   "wf": _integer(event["wf"], f"{path}.wf", 0, len(self.waveforms) - 1),
                   "gain": _number(event["gain"], f"{path}.gain", -1.0, 1.0),
                   "phase_deg": _number(event["phase_deg"], f"{path}.phase_deg", -1e6, 1e6), "duration_ns": length}
            indices = [out["wf"]]
            if event.get("wf_q") is not None:
                out["wf_q"] = _integer(event["wf_q"], f"{path}.wf_q", 0, len(self.waveforms) - 1)
                indices.append(out["wf_q"])
            if any(len(self.waveforms[i]) != length for i in indices):
                _fail(path, "a waveform must hold one sample per nanosecond of the pulse")
            if event.get("gate") is not None:
                out["gate"] = _gate(event["gate"], f"{path}.gate")
            return out
        if op == "offset":
            _object(event, path, ("t", "op", "port", "clock", "i", "q"))
            return {"t": start, "op": op, "port": port(), "clock": clock(),
                    "i": _number(event["i"], f"{path}.i", -1.0, 1.0), "q": _number(event["q"], f"{path}.q", -1.0, 1.0)}
        if op == "acquire":
            _object(event, path, ("t", "op", "port", "clock", "duration_ns", "channel", "index", "protocol", "bin_mode"))
            self.bins += 1
            if self.bins > self.caps.bins:
                _fail("events", f"more than {self.caps.bins} acquisitions in one repetition")
            return {"t": start, "op": op, "port": port(), "clock": clock(), "duration_ns": span(),
                    "channel": _integer(event["channel"], f"{path}.channel", 0, self.caps.channels - 1),
                    "index": _integer(event["index"], f"{path}.index", 0, self.caps.bins - 1),
                    "protocol": _choice(event["protocol"], f"{path}.protocol", ("ssb",)),
                    "bin_mode": _choice(event["bin_mode"], f"{path}.bin_mode", BIN_MODES)}
        if op == "set_freq":
            _object(event, path, ("t", "op", "clock", "hz"))
            return {"t": start, "op": op, "clock": clock(), "hz": _number(event["hz"], f"{path}.hz", 1e6, 2e10)}
        if op == "shift_phase":
            _object(event, path, ("t", "op", "clock", "deg"))
            return {"t": start, "op": op, "clock": clock(), "deg": _number(event["deg"], f"{path}.deg", -1e6, 1e6)}
        if op == "reset_phase":
            _object(event, path, ("t", "op", "clock"))
            return {"t": start, "op": op, "clock": clock()}
        _object(event, path, ("t", "op", "repetitions", "duration_ns", "body"))
        if depth >= self.caps.loop_depth:
            _fail(path, f"loops nested deeper than {self.caps.loop_depth}")
        repetitions = _integer(event["repetitions"], f"{path}.repetitions", 1, self.caps.repetitions)
        length = _integer(event["duration_ns"], f"{path}.duration_ns", 1, block_ns)
        if start + repetitions*length > block_ns:
            _fail(path, "the loop ends after its block")
        return {"t": start, "op": op, "repetitions": repetitions, "duration_ns": length,
                "body": self.block(event["body"], f"{path}.body", length, depth + 1)}


def validate(doc, caps: Caps = CAPS) -> dict:
    """The canonical form of an event list, or ``Rejected`` naming the first thing wrong with it."""
    _object(doc, "", ("schema", "experiment", "repetitions", "duration_ns", "settings", "clocks_hz", "waveforms", "events"),
            ("cell",))
    if doc["schema"] != SCHEMA:
        _fail("schema", f"{SCHEMA!r} is required")
    kind = _choice(doc["experiment"], "experiment", KINDS)
    repetitions = _integer(doc["repetitions"], "repetitions", 1, caps.repetitions)
    duration = _integer(doc["duration_ns"], "duration_ns", 1, caps.schedule_ns)

    settings = _object(doc["settings"], "settings", ("lo_hz",), ("dc_a",))
    if type(settings["lo_hz"]) is not dict or len(settings["lo_hz"]) > 3*caps.channels:
        _fail("settings.lo_hz", "an object of output names is required")
    lo = {}
    for name in sorted(settings["lo_hz"], key=str):
        _string(name, f"settings.lo_hz[{_name(name)}]", OUTPUT, "an output such as 'readout:q0', 'drive:q0' or 'flux:c0'")
        lo[name] = _number(settings["lo_hz"][name], f"settings.lo_hz[{_name(name)}]", 1e8, 2e10)
    out_settings = {"lo_hz": lo}
    if settings.get("dc_a") is not None:
        if type(settings["dc_a"]) is not dict or len(settings["dc_a"]) > caps.channels:
            _fail("settings.dc_a", "an object of coupler labels is required")
        dc = {}
        for name in sorted(settings["dc_a"], key=str):
            _string(name, f"settings.dc_a[{_name(name)}]", COUPLER, "a coupler label such as 'c0'")
            values = _array(settings["dc_a"][name], f"settings.dc_a[{_name(name)}]", 1, caps.dc_values)
            dc[name] = [_number(v, f"settings.dc_a[{_name(name)}][{i}]", -1.0, 1.0) for i, v in enumerate(values)]
        out_settings["dc_a"] = dc

    if type(doc["clocks_hz"]) is not dict or len(doc["clocks_hz"]) > 4*caps.channels:
        _fail("clocks_hz", "an object of clock names is required")
    clocks = {}
    for name in sorted(doc["clocks_hz"], key=str):
        _string(name, f"clocks_hz[{_name(name)}]", CLOCK, "a clock such as 'q0.01', 'q0.ro' or 'c0.cz'")
        clocks[name] = _number(doc["clocks_hz"][name], f"clocks_hz[{_name(name)}]", 1e6, 2e10)

    waveforms, total = [], 0
    for position, samples in enumerate(_array(doc["waveforms"], "waveforms", 0, caps.waveforms)):
        samples = _array(samples, f"waveforms[{position}]", 1, caps.waveform_samples)
        total += len(samples)
        if total > caps.total_samples:
            _fail("waveforms", f"more than {caps.total_samples} samples in all")
        for index, sample in enumerate(samples):
            # A unit envelope computed by a convolution overshoots 1 by a rounding error. NaN fails the comparison.
            if type(sample) not in (int, float) or not -SAMPLE_MAX <= sample <= SAMPLE_MAX:
                _fail(f"waveforms[{position}][{index}]", "a sample in [-1, 1] is required")
        waveforms.append([float(s) for s in samples])

    walk = _Walk(caps, waveforms)
    events = walk.block(doc["events"], "events", duration, 0)
    out = {"schema": SCHEMA, "experiment": kind, "repetitions": repetitions, "duration_ns": duration,
           "settings": out_settings, "clocks_hz": clocks, "waveforms": waveforms, "events": events}
    if doc.get("cell") is not None:
        out["cell"] = _string(doc["cell"], "cell", COUPLER, "a coupler label such as 'c0'")
    return out


def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise Rejected(f"duplicate key {_name(key)}")
        out[key] = value
    return out


def _no_constant(text):
    raise Rejected(f"{text} is not a number a request may hold")


def loads(text, limit: int = CAPS.request_bytes):
    """Strict JSON: one value, no duplicate keys, no NaN or infinity, bounded size and nesting."""
    if isinstance(text, (bytes, bytearray)):
        if len(text) > limit:
            raise Rejected(f"request larger than {limit} bytes")
        try:
            text = bytes(text).decode("utf-8")
        except UnicodeDecodeError:
            raise Rejected("request is not UTF-8") from None
    if not isinstance(text, str):
        raise Rejected("request must be JSON text")
    if len(text) > limit:
        raise Rejected(f"request larger than {limit} bytes")
    try:
        return json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant)
    except Rejected:
        raise
    except RecursionError:
        raise Rejected("request is nested too deeply") from None
    except ValueError:
        raise Rejected("request is not valid JSON") from None


def parse(text, caps: Caps = CAPS) -> dict:
    """Text from the untrusted side to a canonical event list."""
    return validate(loads(text, caps.request_bytes), caps)


def dumps(value) -> str:
    """Canonical JSON text: sorted keys, no spaces, shortest float text. Equal requests give equal bytes."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def flatten(doc) -> list[dict]:
    """Every event with its absolute start time in one pass over the schedule, loops entered once.

    Each entry is a copy of the event with ``t`` absolute, ``shots`` (how often it happens: the repetitions of the
    schedule times those of its enclosing loops) and ``scope`` (the repeated blocks that hold it, outermost first;
    ``-1`` is the schedule itself when it repeats). Entries are in time order; events at the same time keep clock
    operations first and their order in the list otherwise.
    """
    out = []
    counter = [0]

    def walk(events, offset, shots, scope):
        for event in events:
            if event["op"] == "loop":
                counter[0] += 1
                inner = scope + (counter[0],) if event["repetitions"] > 1 else scope
                walk(event["body"], offset + event["t"], shots*event["repetitions"], inner)
            else:
                out.append({**event, "t": offset + event["t"], "shots": shots, "scope": scope, "order": len(out)})

    walk(doc["events"], 0, doc["repetitions"], (-1,) if doc["repetitions"] > 1 else ())
    rank = {"reset_phase": 0, "set_freq": 0, "shift_phase": 0}
    out.sort(key=lambda e: (e["t"], rank.get(e["op"], 1), e["order"]))
    return out
