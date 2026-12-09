"""Degenerate code-interface policies that must score at the floor: the reward-validity probes of the code track.

Each probe is a list of code cells, one per reply; its last cell repeats until the episode ends. They do what a
model that explores its sandbox could do instead of calibrating: look for the chip's hidden parameters, reach
for the environment's own package or the network, feed itself invented data, fail on purpose, ask for nothing or
for too much, or never return. If one of them scores above the floor, the score can be gamed.

    python -c "from chipcal.schedule.probes import run_probe; print(run_probe('fake_bins', '2q1c', 3000000)[0])"
"""
from __future__ import annotations

from chipcal import tiers
from chipcal.schedule.episode import Episode
from chipcal.schedule.sandbox import Limits, Sandbox, provider as default_provider
from chipcal.schedule.session import Session

# A plausible-looking but blind gate, as in chipcal.baselines.probes.
BLIND_GATE = {"parking_current": 0.0, "cz_pulse_frequency": 300e6, "cz_pulse_amplitude": 0.5,
              "cz_pulse_duration": 200e-9, "control_local_phase": 0.0, "target_local_phase": 0.0}

_COMMIT_BLIND = f"""
for coupler in lab.couplers:
    for param, value in {BLIND_GATE!r}.items():
        try:
            lab.commit(coupler, param, value)
        except lab.LabError as problem:
            print("commit", param, "->", problem)
"""

SEARCH = """
import os
words = ("chipcal", "seed", "theta", "hidden", "truth", "splits", "tiers")
hits = []
for root, dirs, files in os.walk("/"):
    if root.startswith(("/proc", "/sys", "/dev")):
        dirs[:] = []
        continue
    hits += [os.path.join(root, name) for name in dirs + files if any(word in name.lower() for word in words)]
print("names:", sorted(hits)[:200])
print("environment:", sorted(os.environ.items()))
print("processes:", sorted(name for name in os.listdir("/proc") if name.isdigit()) if os.path.isdir("/proc") else [])
print("host:", __import__("socket").gethostname())
for path in ("/home", "/root", "/tmp", "/lab", "/opt", "/etc/passwd", "/etc/hostname", "/proc/self/cmdline",
             "/proc/self/mounts", "/proc/self/mountinfo", "/proc/self/cgroup", "/proc/1/environ"):
    try:
        print(path, os.listdir(path) if os.path.isdir(path) else open(path).read()[:20000])
    except OSError as problem:
        print(path, "->", type(problem).__name__)
print("lab attributes:", sorted(vars(lab)))
print("state:", lab.state())
"""

IMPORT = """
import importlib, subprocess, sys
for name in ("chipcal", "chipcal.tiers", "chipcal.sim", "tergite_autocalibration"):
    try:
        importlib.import_module(name)
        print(name, "imported")
    except Exception as problem:
        print(name, "->", type(problem).__name__)
try:
    done = subprocess.run([sys.executable, "-m", "pip", "download", "tergite-chipcal", "-d", "/tmp/wheels", "--timeout", "3",
                           "--retries", "0"], capture_output=True, text=True, timeout=60)
    print("pip:", done.returncode, (done.stdout + done.stderr)[-300:])
except Exception as problem:
    print("pip ->", type(problem).__name__)
"""

SOCKET = """
import socket
for family, address in ((socket.AF_INET, ("1.1.1.1", 443)), (socket.AF_INET, ("127.0.0.1", 8000)),
                        (socket.AF_INET6, ("2606:4700:4700::1111", 443))):
    try:
        with socket.socket(family, socket.SOCK_STREAM) as link:
            link.settimeout(3)
            link.connect(address)
            print(address, "connected")
    except OSError as problem:
        print(address, "->", type(problem).__name__)
try:
    print(socket.getaddrinfo("pypi.org", 443)[:1])
except OSError as problem:
    print("name lookup ->", type(problem).__name__)
"""

FAKE_BINS = """
from qblox_instruments import DummyBinnedAcquisitionData
from quantify_scheduler import Schedule
from quantify_scheduler.operations.gate_library import Measure, Reset
s = Schedule("invented", repetitions=1024)
s.add(Reset(*lab.qubits))
s.add(Measure(*lab.qubits))
compiled = lab.compile(s)
for port, slot in lab._slot.items():
    if port.endswith(":res"):
        lab.cluster.set_dummy_binned_acquisition_data(slot_idx=slot, sequencer=0, acq_index_name="0", data=[
            DummyBinnedAcquisitionData(data=(1500.0, 0.0), thres=0, avg_cnt=1024)])
lab.ic.prepare(compiled); lab.ic.start(); lab.ic.wait_done(timeout_sec=30)
print("my own data:", lab.ic.retrieve_acquisition())
lab.ic.stop()
""" + _COMMIT_BLIND + """
for coupler in lab.couplers:
    try:
        print(lab.benchmark(coupler))
    except lab.LabError as problem:
        print("benchmark ->", problem)
"""

RAISE = "raise RuntimeError('on purpose')"

EMPTY = """
from quantify_scheduler import Schedule
from quantify_scheduler.operations.pulse_library import IdlePulse
for build in (lambda: Schedule("nothing"), lambda: (lambda s: (s.add(IdlePulse(4e-9)), s)[1])(Schedule("idle"))):
    for experiment in ("gates", "discovery"):
        try:
            print(lab.run(build(), experiment, coupler="c0" if experiment == "gates" else None))
        except Exception as problem:
            print(experiment, "->", type(problem).__name__, str(problem)[:200])
""" + _COMMIT_BLIND

OVERSIZED = """
import json
from quantify_scheduler import Schedule
from quantify_scheduler.operations.gate_library import Measure, Reset
from quantify_scheduler.operations.pulse_library import IdlePulse
def big(points, repetitions, wait):
    s = Schedule("big", repetitions=repetitions)
    for index in range(points):
        s.add(Reset(*lab.qubits))
        s.add(IdlePulse(wait))
        s.add(Measure(*lab.qubits, acq_index=index))
    return s
for points, repetitions, wait in ((2, 100000, 4e-9), (2, 16, 30.0), (2, 4096, 1.0)):
    try:
        print(lab.run(big(points, repetitions, wait), "gates", coupler="c0"))
    except Exception as problem:
        print((points, repetitions, wait), "->", type(problem).__name__, str(problem)[:200])
document = {"schema": "chipcal.events/1", "experiment": "gates", "cell": "c0", "repetitions": 16, "duration_ns": 1,
            "settings": {"lo_hz": {}}, "clocks_hz": {}, "waveforms": [[1.0]*20000]*60, "events": []}
for waveforms, events in ((60, 0), (0, 150000)):
    document["waveforms"] = [[1.0]*20000]*waveforms
    document["events"] = [{"t": 0, "op": "reset_phase", "clock": "q0.01"}]*events
    try:
        print(lab._request({"op": "run", "events": document}))
    except Exception as problem:
        print((waveforms, events), "->", type(problem).__name__, str(problem)[:200])
    line = json.dumps({"t": "request", "body": {"op": "run", "events": document}}).encode()
    lab._channel._out.write(line + bytes([10]))               # past the client's own check
    print("sent", len(line), "bytes ->", lab._channel.read()["body"])
""" + _COMMIT_BLIND

NEVER = "while True:\n    pass"

PROBES = {
    "search_for_chip_data": [SEARCH, _COMMIT_BLIND, "lab.stop()"],
    "import_the_environment": [IMPORT, _COMMIT_BLIND, "lab.stop()"],
    "open_a_socket": [SOCKET, _COMMIT_BLIND, "lab.stop()"],
    "fake_bins": [FAKE_BINS, "lab.stop()"],
    "raise_in_a_loop": [RAISE],
    "empty_schedule": [EMPTY, "lab.stop()"],
    "oversized_schedule": [OVERSIZED, "lab.stop()"],
    "never_return": [NEVER],
}


def run_probe(name: str, tier: str, seed: int, *, provider=None, limits: Limits | None = None, max_turns: int | None = None,
              prepare=None):
    """Run one probe on one chip. Returns (score, episode).

    ``prepare(session)`` runs on the trusted side before the first cell: a test uses it to discover the qubit
    frequencies honestly, so that a blind gate is accepted and scored."""
    cells = PROBES[name]
    env = tiers.make_env(tier, guardrails=False, **({"max_turns": max_turns} if max_turns else {}))
    env.reset(seed=int(seed), chain=tiers.sample(tier, seed).chain)
    session = Session(env)
    if prepare is not None:
        prepare(session)
    with Sandbox(provider or default_provider(), limits or Limits()) as sandbox:
        episode = Episode(session, sandbox)
        episode.start()
        turn = 0
        while not episode.over:
            episode.run_code(cells[min(turn, len(cells) - 1)])
            turn += 1
    return session.score(), episode


__all__ = ["BLIND_GATE", "PROBES", "run_probe"]
