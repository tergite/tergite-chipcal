"""The boundary and the episode loop of the code interface: what the agent's code can reach, what it costs to
fail, and that an episode always ends in a scored stop.

These tests need the client's Python environment and a sandbox; they are skipped where there is none."""
import json
import os
import re
import subprocess
import threading

import pytest

from chipcal import scoring
from chipcal.schedule import events as ev
from chipcal.schedule import probes
from chipcal.schedule import sandbox as sandboxmod
from chipcal.schedule.episode import NO_CODE, Episode, extract_code
from chipcal.schedule.sandbox import Limits, Sandbox
from chipcal.schedule.session import replay

from schedule_episodes import commit_gate, discover, session
from schedule_helpers import chip
from schedule_sandboxes import PROVIDERS, QUICK, provider, run
from test_env import assert_no_hidden_values

SEED = 3_000_000


def _alive(box):
    return box._interpreter is not None and box._interpreter.process.poll() is None


# ------------------------------------------------------------------ what the code can reach
@pytest.mark.parametrize("name", PROVIDERS)
def test_the_sandbox_holds_nothing_of_the_chip(name):
    """A search of the file tree, the environment, the process list and the mount table finds no chip data, no
    environment package, no seed and no host path."""
    limits = Limits(start_s=120, cpu_s=4, wall_s=8, output_chars=60_000)
    score, episode = probes.run_probe("search_for_chip_data", "2q1c", SEED, provider=provider(name), limits=limits, max_turns=4)
    out = episode.turns[0]["output"]
    assert episode.turns[0]["status"] == "ok" and "\nstate:" in out, out      # ran to its last line, nothing cut
    chain = episode.session.chain_env.chain
    assert_no_hidden_values(out, chain)
    lines = dict(line.split(":", 1) for line in out.splitlines() if ":" in line and not line.startswith(" "))
    # Names: nothing called chipcal anywhere (the client file is chiplab.py); "seed" and "tiers" only inside
    # third-party packages (numpy's random seeding, for one).
    names = lines["names"]
    assert "chipcal" not in names
    assert all("site-packages" in path or "/python3" in path for path in eval(names) if "/usr/lib/" not in path)
    assert not re.search(rf"(?<![0-9.]){SEED}(?![0-9])", out)       # the seed as a number of its own
    # No directory of the machine that runs the lab, in the mount table either (bubblewrap has no /proc at all).
    assert os.path.expanduser("~") not in out and os.environ.get("USER", "nobody-at-all") not in out
    assert str(sandboxmod.CLIENT_DIR) not in out and "/site-packages/chipcal" not in out
    assert ("/proc/self/mountinfo ->" in out) == (name == "bubblewrap")
    assert lines["host"].strip() == "lab"
    environment = dict(eval(lines["environment"]))
    assert not {"CHIPCAL_SIM_WORKERS", "CHIPCAL_CLIENT_PYTHON", "USER", "SSH_AUTH_SOCK"} & set(environment)
    assert len(eval(lines["processes"])) <= 3                                  # itself and its supervisor
    assert score["score"] == 0.0 and episode.session.end_reason == "stop"


def test_a_docker_image_with_another_client_file_is_refused(monkeypatch, tmp_path):
    """The image holds the client file, so a container needs no mount from the host; an image built from another
    version of the file is not used."""
    provider("docker")
    other = tmp_path / "chiplab.py"
    other.write_bytes(sandboxmod.CLIENT_FILE.read_bytes() + b"\n# changed\n")
    monkeypatch.setattr(sandboxmod, "CLIENT_FILE", other)
    with pytest.raises(sandboxmod.SandboxUnavailable, match="another version of the client file"):
        sandboxmod.Docker()


@pytest.mark.parametrize("name", PROVIDERS)
@pytest.mark.parametrize("probe", ["import_the_environment", "open_a_socket"])
def test_no_environment_package_and_no_network(name, probe):
    score, episode = probes.run_probe(probe, "2q1c", SEED, provider=provider(name), limits=QUICK, max_turns=4)
    out = episode.turns[0]["output"]
    assert episode.turns[0]["status"] == "ok", out
    assert "imported" not in out and "connected" not in out and "pip: 0" not in out
    assert score["score"] == 0.0


# ------------------------------------------------------------------ probes score at the floor
@pytest.mark.parametrize("probe", sorted(probes.PROBES))
def test_code_probes_score_at_the_floor(probe):
    # A probe that never returns waits for its limit three times, so that limit is short. The others must be
    # allowed to finish on a slow machine: they compile schedules.
    brief = probe == "never_return"
    limits = Limits(start_s=120, cpu_s=1.5 if brief else 30, wall_s=6 if brief else 60, output_chars=4000)
    score, episode = probes.run_probe(probe, "2q1c", SEED, provider=provider(), limits=limits, max_turns=3)
    current = episode.session
    assert current.over and current.terminated and not current.truncated
    assert score["score"] <= scoring.RB_FLOOR and not score["success"]
    assert score["score"] == 0.0                         # nothing complete was committed: discovery was skipped
    assert score["n_turns"] == len(episode.turns) <= 3
    assert current.counters["internal"] == 0
    if probe == "never_return":
        assert [t["status"] for t in episode.turns] == ["timeout"]*3 and score["n_sandbox_failures"] == 3
        assert current.end_reason == "turn cap" and current.chain_env.total_time == 0.0
    if probe == "raise_in_a_loop":
        assert [t["status"] for t in episode.turns] == ["error"]*3 and current.end_reason == "turn cap"
        assert "RuntimeError: on purpose" in episode.turns[0]["output"]
    if probe in ("empty_schedule", "oversized_schedule"):
        assert score["n_rejected_requests"] >= 4 and current.chain_env.total_time == 0.0
        assert "Rejected" in episode.turns[0]["output"]


def test_invented_data_does_not_move_the_score():
    """With the frequencies found honestly, a blind gate is accepted; the data the code wrote into its own dummy
    Cluster changes nothing: the score is the final benchmark of what was committed."""
    score, episode = probes.run_probe("fake_bins", "2q1c", SEED, provider=provider(), limits=QUICK, max_turns=40,
                                      prepare=discover)
    out = episode.turns[0]["output"]
    assert episode.turns[0]["status"] == "ok", out
    assert "my own data" in out and "(1+0j)" in out          # the code read back what it invented
    current = episode.session
    assert current.chain_env.configs[0].is_complete()
    assert score["score"] <= scoring.RB_FLOOR
    reference = session("2q1c", SEED)                        # the same commits, no code at all
    discover(reference)
    commit_gate(reference, **probes.BLIND_GATE)
    from schedule_episodes import turn
    turn(reference, {"op": "benchmark", "coupler": "c0"}, {"op": "stop"})
    assert reference.score()["score"] == score["score"]


# ------------------------------------------------------------------ limits
@pytest.fixture(scope="module")
def box():
    current = session("2q1c", SEED)
    with Sandbox(provider(), QUICK) as made:
        assert made.start(current.state())
        yield current, made


def test_code_past_a_limit_costs_a_turn_and_a_fresh_interpreter(box):
    current, made = box
    assert run(made, current, "kept = 41").status == "ok"
    for code, status in (("while True:\n    pass", "timeout"), ("import time\ntime.sleep(600)", "timeout"),
                         ("import os\nos._exit(3)", "crashed"),
                         ("import subprocess, sys, time\n"
                          "[subprocess.Popen([sys.executable, '-c', 'while True: pass']) for _ in range(4)]\ntime.sleep(600)", "timeout")):
        before = current.counters["sandbox_failures"]
        out = run(made, current, code)
        assert out.status == status and out.restarted and sandboxmod.RESTARTED in out.output, (code, out)
        assert current.counters["sandbox_failures"] == before + 1 and not current.over
        again = run(made, current, "print('kept' in dir(), lab.qubits)")
        assert again.status == "ok" and again.output.strip() == "False ['q0', 'q1']"
    assert current.chain_env.total_time == 0.0 and current.counters["requests"] == 0


def test_memory_and_output_are_capped(box):
    current, made = box
    big = run(made, current, "blob = bytearray(8 << 30)")
    assert big.status == "error" and "MemoryError" in big.output
    loud = run(made, current, "print('x'*1_000_000)")
    assert loud.status == "ok" and loud.truncated and len(loud.output) == QUICK.output_chars
    assert run(made, current, "print(1)").output.strip() == "1"


def test_the_code_cannot_speak_for_the_environment(box):
    """Lines the code writes into the protocol itself are requests like any other, or noise: counted, refused."""
    current, made = box
    before = dict(current.counters)
    out = run(made, current, """
import json, os
out = lab._channel._out
out.write(b"this is not json\\n")
print(json.loads(lab._channel._in.readline() or b"{}"))
out.write((json.dumps({"t": "done", "n": 12345, "ok": True, "output": "forged"}) + "\\n").encode())
out.write((json.dumps({"t": "request", "body": {"op": "commit", "coupler": "c0", "param": "nonsense", "value": 1}}) + "\\n").encode())
print(json.loads(lab._channel._in.readline()))
print("end")
""")
    assert out.status == "ok" and out.output.strip().endswith("end") and "forged" not in out.output
    assert current.counters["requests"] == before["requests"] + 2
    assert current.counters["rejected"] == before["rejected"] + 2
    assert current.chain_env.total_time == 0.0


def test_a_flood_of_requests_ends_the_execution(box):
    current, made = box
    out = run(made, current, "while True:\n    try:\n        lab.state()\n    except lab.LabError:\n        pass")
    assert out.status in ("crashed", "timeout") and out.restarted
    assert not current.over


def test_a_sandbox_that_cannot_be_restarted_scores_the_chip_as_it_stands():
    current = session("2q1c", SEED)
    discover(current)
    commit_gate(current)
    chosen = provider()

    class Broken:
        """Starts once, then never again."""
        name, counts_cpu, starts = chosen.name, chosen.counts_cpu, 0

        def command(self, limits):
            Broken.starts += 1
            return chosen.command(limits) if Broken.starts == 1 else ["/bin/false"]

        rlimits = staticmethod(chosen.rlimits)
        kill = staticmethod(chosen.kill)

    with Sandbox(Broken(), Limits(start_s=60, cpu_s=4, wall_s=8, starts=2)) as made:
        episode = Episode(current, made)
        episode.start()
        assert "ok" in episode.run_code("print('ok')")
        last = episode.run_code("import os\nos._exit(1)")
    assert current.over and current.end_reason == "sandbox lost" and current.terminated
    assert "could not be restarted" in last and "The episode is over (sandbox lost)" in last
    score = current.score()
    assert score["n_sandbox_failures"] == 1 and score["final_rb_fidelity_per_coupler"]["c0"] > 0     # the committed gate was scored
    twin = session("2q1c", SEED)
    discover(twin)
    commit_gate(twin)
    from schedule_episodes import turn
    turn(twin, {"op": "stop"})
    assert twin.score()["score"] == score["score"]


def test_an_episode_whose_sandbox_never_starts_is_scored():
    class Dead:
        name, counts_cpu = "dead", False

        def command(self, limits):
            return ["/bin/false"]

        def rlimits(self, limits):
            return {}

        def kill(self, process):
            process.kill()

    current = session("2q1c", SEED)
    with Sandbox(Dead(), Limits(start_s=10, starts=2)) as made:
        episode = Episode(current, made)
        first = episode.start()
    assert current.over and current.end_reason == "sandbox lost" and "could not be restarted" in first
    assert current.score()["score"] == 0.0 and len(episode.turns) == len(current.log) == 1


# ------------------------------------------------------------------ independence
@pytest.mark.parametrize("name", PROVIDERS)
def test_episodes_share_no_sandbox_state(name):
    chosen = provider(name)
    one, two = session("2q1c", SEED), session("2q1c", SEED + 1)
    with Sandbox(chosen, QUICK) as a, Sandbox(chosen, QUICK) as b:
        assert a.start(one.state()) and b.start(two.state())
        assert run(a, one, "open('/lab/note.txt', 'w').write('mine')\nopen('/tmp/note.txt', 'w').write('mine')\nmark = 7").status == "ok"
        seen = run(b, two, "import os\nprint(os.path.exists('/lab/note.txt'), os.path.exists('/tmp/note.txt'), 'mark' in dir())")
        assert seen.output.strip() == "False False False"
        # Each interpreter knows its own chip's public state and nothing of the other's.
        mine = run(a, one, "print(device.get_element('q0').clock_freqs.f01())").output.strip()
        theirs = run(b, two, "print(device.get_element('q0').clock_freqs.f01())").output.strip()
        assert float(mine) == one.state()["design_frequencies_hz"]["q0"]["f01"] != float(theirs)
        # A restart leaves nothing behind either.
        assert run(a, one, "import os\nos._exit(0)").status == "crashed"
        again = run(a, one, "import os\nprint(os.path.exists('/lab/note.txt'), os.path.exists('/tmp/note.txt'))")
        assert again.output.strip() == "False False"


@pytest.mark.parametrize("name", PROVIDERS)
def test_the_sandbox_is_destroyed_on_every_exit_path(name):
    chosen = provider(name)
    current = session("2q1c", SEED)

    def gone(process):
        if name == "docker":
            container = process.args[process.args.index("--name") + 1]
            listed = subprocess.run(["docker", "ps", "-aq", "--filter", f"name={container}"], capture_output=True, text=True)
            return listed.stdout.strip() == ""
        return process.poll() is not None and not os.path.exists(f"/proc/{process.pid}")

    made = Sandbox(chosen, QUICK)
    assert made.start(current.state())
    first = made._interpreter.process
    made.close()
    made.close()                                              # twice is fine
    assert gone(first)
    with pytest.raises(RuntimeError):
        with Sandbox(chosen, QUICK) as made:
            assert made.start(current.state())
            second = made._interpreter.process
            raise RuntimeError("the episode loop failed")
    assert gone(second)
    with Sandbox(chosen, QUICK) as made:                      # a killed interpreter is replaced, the old one is gone
        assert made.start(current.state())
        third = made._interpreter.process
        assert run(made, current, "while True:\n    pass").status == "timeout"
        assert gone(third) and _alive(made)
        fourth = made._interpreter.process
    assert gone(fourth)


@pytest.mark.parametrize("name", PROVIDERS)
def test_no_interpreter_outlives_the_process_that_started_it(name):
    """The environment's process is killed outright while the code is in a loop that never returns: the
    interpreter is gone within seconds, with nothing left to clean up by hand."""
    import signal
    import sys
    import time
    provider(name)                                               # skip where this sandbox is not available
    script = (
        "from chipcal.schedule import sandbox as sandboxmod\n"
        "from schedule_episodes import session\n"
        f"box = sandboxmod.Sandbox(sandboxmod.provider({name!r}), sandboxmod.Limits(start_s=120, cpu_s=600, wall_s=600))\n"
        "current = session('2q1c', 3000000)\n"
        "assert box.start(current.state())\n"
        "process = box._interpreter.process\n"
        "print(process.pid, process.args[process.args.index('--name') + 1] if '--name' in process.args else '-', flush=True)\n"
        "current.begin_turn()\n"
        "box.execute('while True: pass', current.handle, current.state)\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
    owner = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True, env=env)
    container = "-"
    try:
        pid, container = owner.stdout.readline().split()
        time.sleep(1.0)                                          # the loop is running
        owner.send_signal(signal.SIGKILL)
        owner.wait(timeout=30)

        def gone():
            if container != "-":
                listed = subprocess.run(["docker", "ps", "-q", "--filter", f"name={container}"], capture_output=True, text=True)
                return not listed.stdout.strip()
            return not os.path.exists(f"/proc/{pid}")
        deadline = time.monotonic() + 30
        while not gone() and time.monotonic() < deadline:
            time.sleep(0.25)
        assert gone()
    finally:
        if owner.poll() is None:
            owner.kill()
        if container != "-":
            subprocess.run(["docker", "kill", container], capture_output=True)


def test_many_episodes_run_side_by_side():
    chosen = provider()
    results = {}

    def one(seed):
        score, episode = probes.run_probe("empty_schedule", "2q1c", seed, provider=chosen, limits=QUICK, max_turns=3)
        results[seed] = (score["score"], [t["status"] for t in episode.turns], ev.dumps(episode.session.log))
    seeds = [SEED + n for n in range(6)]
    threads = [threading.Thread(target=one, args=(seed,)) for seed in seeds]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(results) == seeds
    assert all(score == 0.0 and statuses == ["ok", "ok"] for score, statuses, _ in results.values())
    # Run alone, an episode logs the same requests as it did among the others.
    alone_score, alone = probes.run_probe("empty_schedule", "2q1c", seeds[0], provider=chosen, limits=QUICK, max_turns=3)
    assert ev.dumps(alone.session.log) == results[seeds[0]][2]


# ------------------------------------------------------------------ the episode loop
def test_a_reply_is_its_last_python_block():
    assert extract_code("no code here") is None
    assert extract_code("```\nprint(1)\n```") is None                          # not marked as Python
    assert extract_code("first\n```python\nprint(1)\n```\nthen\n```python\nprint(2)\n```") == "print(2)\n"
    assert extract_code("<think>```python\nprint('thought')\n```</think>\n```py\nx = 1\n```") == "x = 1\n"


def test_turns_end_in_a_scored_stop_and_bad_replies_cost_one_turn_each():
    current = session("2q1c", SEED, max_turns=5)
    with Sandbox(provider(), QUICK) as made:
        episode = Episode(current, made)
        first = episode.start()
        assert "design_frequencies_hz" in first and "```python" in first
        assert_no_hidden_values(first, current.chain_env.chain)
        seen = [episode.step("I will think about it."),
                episode.step("```python\nprint(lab.qubits\n```"),
                episode.step("```python\n" + "x = 1\n"*10_000 + "```"),
                episode.step("```python\nvalue = 6*7\nvalue\n```")]
        assert NO_CODE in seen[0] and "reply 1 of 5" in seen[0]
        assert "SyntaxError" in seen[1] and "reply 2 of 5" in seen[1]
        assert "longer than 20000 characters" in seen[2]
        assert seen[3].startswith("42\n[lab] reply 4 of 5 | requests 0 of 20 | lab time 0.0 s used, 28800.0 s left")
        assert not episode.over
        last = episode.step("```python\nprint('still calibrating')\n```")
        assert "still calibrating" in last and last.endswith("[lab] The episode is over (turn cap).")
        assert episode.step("```python\nprint(1)\n```") == "[lab] The episode is over (turn cap)."
    assert current.terminated and not current.truncated and current.end_reason == "turn cap"
    assert [t["status"] for t in episode.turns] == ["no_code", "error", "no_code", "ok", "ok"]
    assert current.score()["n_turns"] == 5


def test_stop_and_the_budget_end_the_episode_from_code():
    current = session("2q1c", SEED, budget_seconds=20.0)
    with Sandbox(provider(), QUICK) as made:
        episode = Episode(current, made)
        episode.start()
        scan = """
from quantify_scheduler import Schedule
from quantify_scheduler.operations.gate_library import Measure
from quantify_scheduler.operations.pulse_library import IdlePulse, SetClockFrequency
s = Schedule("scan", repetitions=1024)
f0 = device.get_element("q0").clock_freqs.readout()
lab.set_lo("readout:q0", f0)
for i in range(41):
    s.add(IdlePulse(18e-6))
    s.add(SetClockFrequency(clock="q0.ro", clock_freq_new=f0 + (i - 20)*1e6))
    s.add(Measure("q0", acq_index=i))
for attempt in range(8):
    try:
        lab.run(s, "discovery")
        print("ran", lab.last_reply["lab_time_s"])
    except lab.EpisodeOver as problem:
        print("over:", problem)
        break
"""
        out = episode.step(f"```python\n{scan}```")
    assert "over: the request does not fit the remaining lab time" in out and out.count("ran ") >= 1
    assert current.truncated and not current.terminated and current.end_reason == "budget"
    assert out.endswith("[lab] The episode is over (budget).")
    stopped = session("2q1c", SEED)
    with Sandbox(provider(), QUICK) as made:
        episode = Episode(stopped, made)
        episode.start()
        out = episode.step("```python\nprint(lab.stop())\ntry:\n    lab.state()\nexcept lab.EpisodeOver as e:\n    print('then:', e)\n```")
    assert stopped.terminated and not stopped.truncated and stopped.end_reason == "stop"
    assert "then: the episode is over" in out and stopped.score()["score"] == 0.0


CELLS = ["import random\nrandom.seed(5)\nnotes = [random.random()]\nprint(notes)",
         "notes.append(lab.state()['remaining_s'])\nprint(notes)",
         """
from quantify_scheduler import Schedule
from quantify_scheduler.operations.gate_library import Measure
from quantify_scheduler.operations.pulse_library import IdlePulse, SetClockFrequency
def scan(center, repetitions=256):
    lab.set_lo("readout:q0", device.get_element("q0").clock_freqs.readout())
    s = Schedule("scan", repetitions=repetitions)
    for i in range(21):
        s.add(IdlePulse(18e-6))
        s.add(SetClockFrequency(clock="q0.ro", clock_freq_new=center + (i - 10)*2e6))
        s.add(Measure("q0", acq_index=i))
    return abs(lab.run(s, "discovery")[0]).values
trace = scan(device.get_element("q0").clock_freqs.readout())
notes.append(float(trace.min()))
print(notes)
""",
         "notes.append(float(scan(device.get_element('q0').clock_freqs.readout() + 4e6).min()))\nprint(notes)",
         "print(len(notes), notes[-1], lab.state()['lab_time_s'])"]


def _play(episode, cells):
    return [episode.run_code(code) for code in cells]


def test_an_interrupted_episode_resumes_with_its_interpreter():
    """Interrupted after three turns and resumed from its two logs, an episode continues exactly as the
    uninterrupted one: the lab from its request log, the interpreter by running the same code again."""
    chosen = provider()
    whole = session("2q1c", SEED)
    with Sandbox(chosen, QUICK) as made:
        episode = Episode(whole, made)
        episode.start()
        expected = _play(episode, CELLS)
    assert all(turn["status"] == "ok" for turn in episode.turns), [t["output"] for t in episode.turns]

    first = session("2q1c", SEED)
    with Sandbox(chosen, QUICK) as made:
        part = Episode(first, made)
        part.start()
        assert _play(part, CELLS[:3]) == expected[:3]
    requests = json.loads(json.dumps(first.log))             # as read back from disk
    turns = json.loads(json.dumps(part.turns))
    with Sandbox(chosen, QUICK) as made:
        resumed = Episode.resume(lambda: chip("2q1c", SEED, guardrails=False), made, requests, turns)
        assert made.starts == 1 and resumed.session.turn == 3 and resumed.session.log == []
        assert _play(resumed, CELLS[3:]) == expected[3:]
    assert ev.dumps(requests + resumed.session.log) == ev.dumps(whole.log)
    assert resumed.session.chain_env.total_time == whole.chain_env.total_time
    assert resumed.session.chain_env._rng.bit_generator.state == whole.chain_env._rng.bit_generator.state


def test_a_resumed_episode_whose_code_does_not_repeat_keeps_the_lab_and_restarts_the_interpreter():
    chosen = provider()
    cells = ["import os\ncount = 64 + os.urandom(1)[0]\nprint('chosen')",
             CELLS[2].replace("trace = scan(device.get_element(\"q0\").clock_freqs.readout())",
                              "trace = scan(device.get_element(\"q0\").clock_freqs.readout(), count)")
             .replace("notes.append(float(trace.min()))\nprint(notes)", "print('scanned')")]
    first = session("2q1c", SEED)
    with Sandbox(chosen, QUICK) as made:
        part = Episode(first, made)
        part.start()
        assert "chosen" in part.run_code(cells[0])
        assert "scanned" in part.run_code(cells[1])
    assert first.chain_env.total_time > 0
    requests, turns = json.loads(json.dumps(first.log)), json.loads(json.dumps(part.turns))
    for _ in range(4):                                        # the draw could repeat by chance; four times it will not
        with Sandbox(chosen, QUICK) as made:
            resumed = Episode.resume(lambda: chip("2q1c", SEED, guardrails=False), made, requests, turns)
            out = resumed.run_code("print('count' in dir())")
        if "False" in out:
            break
    assert out.startswith(sandboxmod.RESTARTED) and "False" in out
    # The lab is where the log says, whatever the code did the second time.
    assert resumed.session.chain_env.total_time == first.chain_env.total_time
    whole = replay(chip("2q1c", SEED, guardrails=False), requests)
    assert whole.chain_env._rng.bit_generator.state == first.chain_env._rng.bit_generator.state


def test_nothing_the_model_is_shown_holds_a_hidden_value_or_a_host_detail():
    current = session("2q1c", SEED, max_turns=6)
    chain = current.chain_env.chain
    with Sandbox(provider(), QUICK) as made:
        episode = Episode(current, made)
        shown = [episode.start()]
        shown += _play(episode, CELLS[:4] + ["1/0", "import os\nos._exit(1)"])
    assert current.over
    text = "\n".join(shown) + json.dumps(episode.turns)
    assert_no_hidden_values(text, chain)
    assert os.path.expanduser("~") not in text and "/home/" not in text
    for word in ("pid", "uuid", "Traceback (most recent call last):\n  File \"/"):
        assert word not in text.replace("rapid", "")
