"""The code interface end to end: a model's replies in, logs out, and the logs replayed without the model.

The model here is a script of canned replies. The tests that run its code need a sandbox and are skipped where
there is none; the test of the conversation window needs nothing."""
import gzip
import json
import sys
from pathlib import Path

import pytest

from chipcal.schedule import events as ev
from chipcal.schedule import runner
from chipcal.schedule import sandbox as sandboxmod
from chipcal.schedule.sandbox import Limits

from schedule_episodes import GATE, found, scan_request, session, turn
from schedule_sandboxes import guided, node_call, node_spec
from test_env import assert_no_hidden_values

SEED = 3_000_000
FIXTURE = (Path(__file__).parent / "schedule_qblox_nodes.py").read_text()
LIMITS = Limits(start_s=120, cpu_s=30, wall_s=60)
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))


class Completion:
    def __init__(self, text):
        self.text, self.raw = text, {"completion_tokens": len(text)//4}


class Scripted:
    """A model that says what it was told to say; it can be made to fail at one call, as a lost connection would."""

    def __init__(self, replies, fail_at=None):
        self.replies, self.calls, self.fail_at, self.seen = list(replies), 0, fail_at, []

    def generate(self, messages, *, temperature=0.0, **_):
        if self.calls == self.fail_at:
            raise ConnectionError("the model server went away")
        self.seen.append(messages)
        self.calls += 1
        return Completion(self.replies[len(messages)//2 - 1])


def block(code):
    return f"<think>\nI think, therefore\n```python\nprint('not this')\n```\n</think>\n\nNext step.\n```python\n{code}\n```"


def calibration_replies(seed=SEED):
    """Replies that find every frequency with qblox-scheduler scans, commit a gate, benchmark it and stop.

    The values come from a twin session that runs the hand-built lists of the same scans: the two give the same
    bins, so the environment's analysis finds the same lines."""
    twin = session("2q1c", seed)
    ce = twin.chain_env
    replies = [block(FIXTURE + "\nprint('ready')")]
    for qubit in ce.qubit_labels():
        for transition in ("readout", "f01", "f12"):
            center = round(float(ce.discovery._truth[qubit][transition])/1e6)*1e6 + 2e6
            action, listing, request = scan_request(twin, qubit, transition, center)
            los = "\n".join(f"lab.set_lo({output!r}, {hz!r})" for output, hz in listing.doc["settings"]["lo_hz"].items())
            spec = node_spec(twin.lab(), action, {})
            assert turn(twin, request)[0]["ok"]
            value = found(ce, qubit, transition)
            assert turn(twin, {"op": "commit_frequency", "qubit": qubit, "transition": transition, "frequency_hz": value})[0]["ok"]
            replies.append(block(f"{los}\n{node_call(spec)}\nprint(lab.commit_frequency({qubit!r}, {transition!r}, {value!r})['ok'])"))
    commits = "\n".join(f"lab.commit('c0', {param!r}, {value!r})" for param, value in GATE.items())
    replies.append(block(commits + "\nprint(lab.benchmark('c0')['passed'])"))
    replies.append(block("print(lab.state()['committed'])\nlab.stop()"))
    return replies


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """One whole episode run from canned replies: (folder, transcript, the model)."""
    out = tmp_path_factory.mktemp("episode")
    model = Scripted(calibration_replies())
    transcript = runner.run("2q1c", SEED, out, client=model, sandbox=guided(), limits=LIMITS)
    return out, transcript, model


def test_an_episode_leaves_logs_that_replay_to_its_score(finished):
    out, transcript, model = finished
    score = transcript["score"]
    assert transcript["end_reason"] == "stop" and score["interface"] == "schedule"
    assert [t["status"] for t in transcript["turns"]] == ["ok"]*9
    assert score["n_turns"] == 9 and score["n_rejected_requests"] == 0 and score["n_sandbox_failures"] == 0
    assert score["discovery_fraction"] == 1.0 and score["final_rb_fidelity_per_coupler"]["c0"] > 0
    assert sorted(p.name for p in out.iterdir()) == ["measurements", "replies.jsonl.gz", "requests.jsonl.gz", "run.json",
                                                     "transcript.json", "turns.jsonl"]
    run = json.loads((out / "run.json").read_text())
    assert run["status"] == "complete" and run["interface"] == "schedule" and run["client"]["qblox-scheduler"] == "1.1.1"
    # The libraries that drew the counts and fitted the score are on record: a replay needs a NumPy that draws alike.
    import numpy
    import scipy
    assert run["libraries"] == {"python": sys.version.split()[0], "numpy": numpy.__version__, "scipy": scipy.__version__}
    # The default level of guidance is "full"; the run says which reference material its sandbox held.
    assert run["guidance"] == {"level": "full", "reference": sandboxmod.reference_pins()} and transcript["guidance"] == "full"
    assert "REFERENCE MATERIAL" in transcript["system_prompt"]
    # The request log alone gives the score again: no model, no sandbox, none of the model's code.
    requests = runner.read_requests(out)
    assert len(requests) == 9 and "code" not in json.dumps(requests) and "print(" not in json.dumps(requests)
    again = runner.replay_score("2q1c", SEED, requests)
    assert again["score"] == score["score"] and again["final_rb_details"] == score["final_rb_details"]
    assert again["lab_time_s"] == score["lab_time_s"] and again["n_protocol_requests"] == score["n_protocol_requests"]


def test_an_episode_keeps_what_the_lab_answered(finished, tmp_path):
    """Every reply the code received is in replies.jsonl.gz, in the order of the request log, and the values of
    every run are in measurements/. A replay of the request log writes the same files, byte for byte (this episode
    has no refused request; test_schedule_session.py replays one that has)."""
    out, transcript, _ = finished
    requests, replies = runner.read_requests(out), runner.read_replies(out)
    logged = [(record["turn"], k, request["op"]) for record in requests for k, request in enumerate(record["requests"], 1)]
    assert [(r["turn"], r["request"], r["op"]) for r in replies] == logged and len(logged) == transcript["score"]["n_protocol_requests"]
    assert json.loads((out / "run.json").read_text())["measurements"] is True
    runs = [r for r in replies if r["op"] == "run"]
    assert len(runs) == 6 and all(r["ok"] and "bins" not in r and r["lab_time_s"] > 0 for r in runs)
    assert sorted(p.name for p in (out / "measurements").iterdir()) == sorted(r["measurement"] for r in runs)
    kept = json.loads(gzip.open(out / "measurements" / runs[0]["measurement"], "rt").read())
    assert (kept["turn"], kept["request"], kept["kind"]) == (runs[0]["turn"], runs[0]["request"], "discovery")
    channel, index, i, q = kept["bins"][0][0]
    assert len(kept["bins"]) == 1 and len(kept["bins"][0]) == 81 and (channel, index) == (0, 0) and isinstance(i, float) and isinstance(q, float)
    # What a benchmark answered is on record, not only what the code chose to print of it.
    (benchmark,) = [r for r in replies if r["op"] == "benchmark"]
    assert benchmark["ok"] and {"F_hat", "F_lcb", "passed", "lab_time_s", "remaining_s"} <= set(benchmark)
    assert replies[-1]["op"] == "stop" and replies[-1]["ended"] and replies[-1]["end_reason"] == "stop"
    again = runner.keep_replies("2q1c", SEED, requests, tmp_path / "again")
    assert again["score"] == transcript["score"]["score"] and sorted(p.name for p in (tmp_path / "again").iterdir()) == ["measurements", "replies.jsonl.gz"]
    assert (tmp_path / "again" / "replies.jsonl.gz").read_bytes() == (out / "replies.jsonl.gz").read_bytes()
    for path in (out / "measurements").iterdir():
        assert (tmp_path / "again" / "measurements" / path.name).read_bytes() == path.read_bytes()


def test_a_listener_that_fails_costs_its_record_and_nothing_else():
    """Keeping the replies must never change an episode: the listener's errors stop at the session."""
    quiet, loud = session("2q1c", SEED), session("2q1c", SEED)
    heard = []

    def listener(turn_number, k, logged, reply):
        heard.append((turn_number, k, logged["op"], reply["ok"]))
        raise OSError("the disk is full")
    loud.on_reply = listener
    requests = [{"op": "state"}, {"op": "nonsense"}, scan_request(quiet, "q0", "readout", 6.6e9)[2]]
    assert ev.dumps(turn(loud, *requests)) == ev.dumps(turn(quiet, *requests))
    assert heard == [(1, 1, "state", True), (1, 2, "malformed", False), (1, 3, "run", True)]
    assert ev.dumps(loud.log) == ev.dumps(quiet.log) and loud.counters == quiet.counters
    problems, records = [], []
    keeper = runner.reply_keeper(Path("/nonexistent/folder"), records.append, problems)
    keeper(1, 1, {"op": "run"}, {"ok": True, "kind": "discovery", "bins": [[[0, 0, 0.0, 0.0]]]})
    assert problems == ["turn 1 request 1: FileNotFoundError"] and records == []


def test_a_finished_episode_is_returned_as_recorded(finished):
    out, transcript, _ = finished
    nobody = Scripted([])
    assert runner.run("2q1c", SEED, out, client=nobody, sandbox=guided(), limits=LIMITS) == transcript
    assert nobody.calls == 0
    with pytest.raises(FileExistsError):
        runner.run("2q1c", SEED, out, client=nobody, sandbox=guided(), limits=LIMITS, resume=False)


def test_what_the_model_saw_holds_no_hidden_value_and_no_clock(finished):
    out, transcript, model = finished
    chain = session("2q1c", SEED).chain_env.chain
    shown = json.dumps(model.seen)
    assert_no_hidden_values(shown, chain)
    logs = (out / "turns.jsonl").read_text() + gzip.open(out / "requests.jsonl.gz", "rt").read()
    logs += gzip.open(out / "replies.jsonl.gz", "rt").read()
    logs += "".join(gzip.open(path, "rt").read() for path in sorted((out / "measurements").iterdir()))
    assert_no_hidden_values(logs, chain)
    for text in (shown, logs):
        assert str(Path.home()) not in text
        for word in ("timestamp", "started", "finished", "pid", "uuid"):
            assert f'"{word}"' not in text
    # The model's thinking is not fed back to it, and only its last code block ran.
    assert "I think, therefore" not in json.dumps(model.seen[-1]) and "not this" not in transcript["turns"][0]["output"]
    assert transcript["turns"][0]["output"].strip() == "ready"


def test_two_runs_of_the_same_replies_are_the_same_episode(finished, tmp_path):
    out, transcript, model = finished
    again = runner.run("2q1c", SEED, tmp_path / "again", client=Scripted(model.replies), sandbox=guided(), limits=LIMITS)
    assert again["turns"] == transcript["turns"] and again["score"] == transcript["score"]
    assert runner.read_requests(tmp_path / "again") == runner.read_requests(out)


def test_the_packed_log_is_the_same_bytes_every_time(finished, tmp_path):
    out, _, _ = finished
    text = gzip.open(out / "requests.jsonl.gz", "rt").read()
    runner.write_gz(tmp_path / "again.gz", text)
    assert (tmp_path / "again.gz").read_bytes() == (out / "requests.jsonl.gz").read_bytes()
    assert (out / "requests.jsonl.gz").read_bytes()[4:8] == bytes(4)           # no time in the gzip header


def test_a_run_interrupted_while_finishing_is_finished_without_the_model_or_a_sandbox(finished, tmp_path, monkeypatch):
    """The episode ended, its log was packed, and the run died before it said so. The logs hold the whole episode:
    the next run replays them on the trusted side, starts no interpreter and asks the model nothing."""
    import shutil
    out, transcript, _ = finished
    folder = tmp_path / "run"
    shutil.copytree(out, folder)
    state = json.loads((folder / "run.json").read_text())
    (folder / "run.json").write_text(json.dumps({**state, "status": "running"}))
    (folder / "transcript.json").unlink()
    box = guided()

    def forbidden(*args, **kwargs):
        raise AssertionError("a finished episode needs no interpreter")
    monkeypatch.setattr(sandboxmod.subprocess, "Popen", forbidden)
    nobody = Scripted([])
    again = runner.run("2q1c", SEED, folder, client=nobody, sandbox=box, limits=LIMITS)
    assert nobody.calls == 0 and again["turns"] == transcript["turns"] and again["score"] == transcript["score"]
    assert (folder / "requests.jsonl.gz").read_bytes() == (out / "requests.jsonl.gz").read_bytes()
    assert not (folder / "requests.jsonl").exists() and json.loads((folder / "run.json").read_text())["status"] == "complete"


def test_an_interrupted_run_resumes_from_its_logs(finished, tmp_path):
    """The model server fails before the fifth reply; the next run continues, and the episode is the whole one."""
    out, transcript, model = finished
    broken = Scripted(model.replies, fail_at=4)
    with pytest.raises(ConnectionError):
        runner.run("2q1c", SEED, tmp_path / "run", client=broken, sandbox=guided(), limits=LIMITS)
    state = json.loads((tmp_path / "run" / "run.json").read_text())
    assert state["status"] == "failed" and len((tmp_path / "run" / "turns.jsonl").read_text().splitlines()) == 4
    # A turn that was being written when the run died: its line is cut off.
    with open(tmp_path / "run" / "turns.jsonl", "a") as handle:
        handle.write('{"turn": 5, "code": "half a rec')
    rest = Scripted(model.replies)
    resumed = runner.run("2q1c", SEED, tmp_path / "run", client=rest, sandbox=guided(), limits=LIMITS)
    assert rest.calls == 5 and resumed["turns"] == transcript["turns"] and resumed["score"] == transcript["score"]
    assert runner.read_requests(tmp_path / "run") == runner.read_requests(out)
    assert json.loads((tmp_path / "run" / "run.json").read_text())["segments"] == 2
    # The replies of the two segments are the whole episode's, once each.
    assert (tmp_path / "run" / "replies.jsonl.gz").read_bytes() == (out / "replies.jsonl.gz").read_bytes()
    assert {p.name: p.read_bytes() for p in (tmp_path / "run" / "measurements").iterdir()} \
        == {p.name: p.read_bytes() for p in (out / "measurements").iterdir()}


def test_the_leaderboard_verifies_a_code_entry_from_its_requests_alone(finished, tmp_path, monkeypatch):
    import leaderboard
    out, transcript, _ = finished
    folder = tmp_path / "2026-12-09-scripted-code"
    folder.mkdir()
    row = {"tier": "2q1c", "seed": SEED, "sample": 0, "policy": "model", "interface": "schedule", "guidance": "full",
           **{k: transcript["score"].get(k) for k in ("score", "success", "n_turns", "n_invalid_actions")},
           "final_rb_fidelity_per_coupler": transcript["score"]["final_rb_fidelity_per_coupler"]}
    meta = {"name": "Scripted code", "kind": "model", "model": "none", "track": "raw", "tier": "2q1c", "benchmark": "v0.2",
            "chipcal_version": "0.2.1", "date": "2026-12-09", "submitter": "a test", "interface": "schedule",
            "guidance": "full"}
    (folder / "meta.json").write_text(json.dumps(meta))
    (folder / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    with gzip.open(folder / "requests.jsonl.gz", "wt") as handle:
        handle.write(json.dumps({"seed": SEED, "sample": 0, "turns": runner.read_requests(out)}) + "\n")
    assert leaderboard.validate(folder) == []
    # An entry states the level of guidance its episodes ran at, and every episode ran at it.
    (folder / "meta.json").write_text(json.dumps({k: v for k, v in meta.items() if k != "guidance"}))
    assert any("states its guidance" in problem for problem in leaderboard.validate(folder))
    (folder / "meta.json").write_text(json.dumps({**meta, "guidance": "none"}))
    assert any("ran with guidance 'full'" in problem for problem in leaderboard.validate(folder))
    (folder / "meta.json").write_text(json.dumps(meta))

    def forbidden(*args, **kwargs):
        raise AssertionError("verification must not start a process")
    monkeypatch.setattr(sandboxmod.subprocess, "Popen", forbidden)
    monkeypatch.setattr(sandboxmod.subprocess, "run", forbidden)
    assert leaderboard.verify(folder, 1) == []
    (folder / "episodes.jsonl").write_text(json.dumps({**row, "score": row["score"] + 0.01}) + "\n")
    assert len(leaderboard.verify(folder, 1)) == 1
    # A mismatch on a machine with another NumPy than the entry's comes with a line that says so: releases before
    # and after 2.5.0 draw other counts from the same seed.
    assert leaderboard.library_note(meta) is None                                 # nothing on record
    assert leaderboard.library_note({**meta, "settings": {"libraries": runner.libraries()}}) is None
    other = {**meta, "settings": {"libraries": {**runner.libraries(), "numpy": "2.4.6-other"}}}
    assert "NumPy 2.4.6-other" in leaderboard.library_note(other)
    (folder / "requests.jsonl.gz").unlink()
    assert any("requests.jsonl.gz" in problem for problem in leaderboard.validate(folder))


def test_a_request_log_can_live_outside_the_entry(finished, tmp_path, monkeypatch):
    """A request log too large for the repository: the entry holds its address, size and SHA-256 in its place.
    Validation stays offline, verification takes the log from this machine or downloads it, and a file with another
    hash is never used."""
    import hashlib
    import urllib.request
    import leaderboard
    out, transcript, _ = finished
    folder = tmp_path / "2026-12-10-scripted-code"
    folder.mkdir()
    row = {"tier": "2q1c", "seed": SEED, "sample": 0, "policy": "model", "interface": "schedule", "guidance": "full",
           **{k: transcript["score"].get(k) for k in ("score", "success", "n_turns", "n_invalid_actions")},
           "final_rb_fidelity_per_coupler": transcript["score"]["final_rb_fidelity_per_coupler"]}
    meta = {"name": "Scripted code", "kind": "model", "model": "none", "track": "raw", "tier": "2q1c", "benchmark": "v0.2",
            "chipcal_version": "0.2.1", "date": "2026-12-10", "submitter": "a test", "interface": "schedule",
            "guidance": "full"}
    (folder / "meta.json").write_text(json.dumps(meta))
    (folder / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    runner.write_gz(folder / "requests.jsonl.gz", json.dumps({"seed": SEED, "sample": 0, "turns": runner.read_requests(out)},
                                                              separators=(",", ":")) + "\n")
    packed = (folder / "requests.jsonl.gz").read_bytes()
    monkeypatch.setenv("CHIPCAL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(leaderboard, "STAGING", tmp_path / "no-dataset-build")
    # The repository keeps small logs only.
    assert leaderboard.validate(folder) == []
    monkeypatch.setattr(leaderboard, "REPOSITORY_LOG_BYTES", len(packed) - 1)
    assert any("kept in the dataset of runs" in problem for problem in leaderboard.validate(folder))
    kept = leaderboard.detach(folder)
    pointer = json.loads((folder / "requests.json").read_text())
    assert not (folder / "requests.jsonl.gz").exists() and kept.read_bytes() == packed and kept.parent == tmp_path / "cache" / "requests"
    assert pointer == {"url": f"https://huggingface.co/datasets/tergite/tergite-chipcal-runs/resolve/main/2q1c/{folder.name}/requests.jsonl.gz",
                       "sha256": hashlib.sha256(packed).hexdigest(), "bytes": len(packed)}
    assert leaderboard.validate(folder) == [] and leaderboard.verify(folder, 1) == []          # the log is in the cache
    assert leaderboard.load_requests(folder, only={(SEED, 1)}) == {} and list(leaderboard.load_requests(folder)) == [(SEED, 0)]

    def offline(*args, **kwargs):
        raise AssertionError("no network here")
    # Not on this machine: validation checks the pointer and asks for nothing; verification downloads the log.
    served = tmp_path / "dataset" / "requests.jsonl.gz"
    served.parent.mkdir()
    kept.rename(served)
    with monkeypatch.context() as patch:
        patch.setattr(leaderboard, "POINTER_PREFIXES", ("file://",))
        (folder / "requests.json").write_text(json.dumps({**pointer, "url": served.as_uri()}))
        with monkeypatch.context() as cut_off:
            cut_off.setattr(urllib.request, "urlopen", offline)
            assert leaderboard.validate(folder) == [] and leaderboard.request_keys(folder) is None
        assert leaderboard.verify(folder, 1) == [] and kept.read_bytes() == packed
        # A file that is not the one the entry names is refused, and nothing of it is kept.
        kept.unlink()
        served.write_bytes(packed[:-1] + bytes([packed[-1] ^ 1]))
        with pytest.raises(ValueError, match="SHA-256 differs"):
            leaderboard.load_requests(folder)
        assert list(kept.parent.iterdir()) == []
        served.write_bytes(packed + b"more")
        with pytest.raises(ValueError, match="size or SHA-256 differs"):
            leaderboard.load_requests(folder)
        assert list(kept.parent.iterdir()) == []
        # The copy in the local build of the dataset is used when it is the file, and passed over when it is not.
        patch.setattr(leaderboard, "STAGING", tmp_path / "build")
        staged = tmp_path / "build" / "2q1c" / folder.name / "requests.jsonl.gz"
        staged.parent.mkdir(parents=True)
        staged.write_bytes(packed[:-1])
        assert leaderboard.request_log(folder, fetch=False) is None
        staged.write_bytes(packed)
        assert leaderboard.request_log(folder, fetch=False) == staged
    # A pointer leads to the dataset of runs and nowhere else; an entry holds the log or the pointer.
    assert any("url must name" in problem for problem in leaderboard.validate(folder))
    (folder / "requests.json").write_text(json.dumps({**pointer, "sha256": "0" * 63}))
    assert any("64 hexadecimal digits" in problem for problem in leaderboard.validate(folder))
    (folder / "requests.json").write_text(json.dumps(pointer))
    (folder / "requests.jsonl.gz").write_bytes(packed)
    monkeypatch.setattr(leaderboard, "REPOSITORY_LOG_BYTES", len(packed))
    assert leaderboard.validate(folder) == ["an entry holds requests.jsonl.gz or requests.json, not both"]


def test_a_code_run_is_exported_with_what_was_written_executed_and_answered(finished, tmp_path, monkeypatch):
    """scripts/export_runs.py: the dataset folder of a code-interface entry, its card, and the replay that writes
    the replies of a run that kept none."""
    import shutil
    import export_runs
    import leaderboard
    out, transcript, _ = finished
    results, hub = tmp_path / "results", tmp_path / "hub"
    shutil.copytree(out, results / "episodes" / f"2q1c-{SEED}-0")
    statuses = [t["status"] for t in transcript["turns"]]
    row = {"tier": "2q1c", "seed": SEED, "sample": 0, "policy": "model", "interface": "schedule", "guidance": "full",
           "parse_failures": statuses.count("no_code"), "code_errors": 0, "normalized_score": 0.5,
           **{k: transcript["score"].get(k) for k in ("score", "success", "n_turns", "n_invalid_actions", "lab_time_s",
                                                      "min_true_fidelity", "discovery_fraction", "final_rb_fidelity_per_coupler",
                                                      "n_protocol_requests", "n_rejected_requests", "end_reason")}}
    (results / "model.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(sys, "argv", ["leaderboard.py", "new", "--from", str(results), "--kind", "model", "--interface", "schedule",
                                      "--model", "org/model", "--name", "A model", "--track", "raw", "--submitter", "a test",
                                      "--settings", '{"temperature": 1.0}', "--out", str(tmp_path / "2026-12-10-a-model-code")])
    leaderboard.main()
    submission = tmp_path / "2026-12-10-a-model-code"
    assert leaderboard.validate(submission) == []
    # Without --chipcal-version the entry declares the installed release, which a replay of it installs.
    assert json.loads((submission / "meta.json").read_text())["chipcal_version"] == leaderboard.installed_version()
    # The entry takes over what the episodes recorded about the libraries that drew their counts.
    assert json.loads((submission / "meta.json").read_text())["settings"] == {"temperature": 1.0, "libraries": runner.libraries()}
    # The entry may hold a pointer in place of its request log; the dataset holds the log either way.
    monkeypatch.setenv("CHIPCAL_CACHE", str(tmp_path / "cache"))
    packed = (submission / "requests.jsonl.gz").read_bytes()
    leaderboard.detach(submission)
    export_runs.add(submission, results, hub)
    run = hub / "2q1c" / submission.name
    assert (run / "requests.jsonl.gz").read_bytes() == packed and not (run / "requests.json").exists()
    episode = run / "episodes" / f"2q1c-{SEED}-0"
    assert sorted(p.name for p in run.iterdir()) == ["episodes", "episodes.jsonl", "meta.json", "requests.jsonl.gz"]
    assert sorted(p.name for p in episode.iterdir()) == ["measurements", "replies.jsonl.gz", "requests.jsonl.gz", "run.json",
                                                         "session.py", "transcript.json.gz"]
    assert json.loads(gzip.open(episode / "transcript.json.gz", "rt").read()) == transcript
    # The code the model wrote, a cell per reply, in the order it ran, with what each cell printed.
    script = (episode / "session.py").read_text()
    assert script.count("# %% reply ") == len(transcript["turns"]) and "# %% reply 9: ok" in script
    assert all(turn["code"].rstrip("\n") in script for turn in transcript["turns"])
    assert "# ready" in script and "lab.stop()" in script and "I think, therefore" not in script
    compile(script, "session.py", "exec")                                  # a Python file a reader can open
    kept = {p.name: p.read_bytes() for p in (episode / "measurements").iterdir()} | {"replies": (episode / "replies.jsonl.gz").read_bytes()}
    # A run that kept no replies: the replay writes them, the same bytes, and confirms the score.
    (episode / "replies.jsonl.gz").unlink()
    shutil.rmtree(episode / "measurements")
    assert export_runs.measure(submission, hub) == []
    assert {p.name: p.read_bytes() for p in (episode / "measurements").iterdir()} | {"replies": (episode / "replies.jsonl.gz").read_bytes()} == kept
    # A run that kept them: the replay confirms the score, and what the run kept stays as the run wrote it.
    (episode / "replies.jsonl.gz").write_bytes(b"what the run kept")
    assert export_runs.measure(submission, hub) == [] and (episode / "replies.jsonl.gz").read_bytes() == b"what the run kept"
    lost = sorted((episode / "measurements").iterdir())[0]
    lost.unlink()
    assert export_runs.measure(submission, hub) == [f"chip {SEED}: the run kept 5 measurements, its request log gives 6"]
    assert not lost.exists() and (episode / "replies.jsonl.gz").read_bytes() == b"what the run kept"
    lost.write_bytes(kept[lost.name])
    (episode / "replies.jsonl.gz").write_bytes(kept["replies"])
    card = export_runs.card(hub)
    assert "## Runs of the code interface" in card and f"| [A model](2q1c/{submission.name}) | [org/model]" in card
    assert f"| {SEED} | {row['score']:.3f} |" in card and "session.py" in card and "replies.jsonl.gz" in card
    assert f"- config_name: {submission.name}" in card
    assert f"| libraries on the environment's side | `python {sys.version.split()[0]}, numpy " in card


def test_an_episode_runs_at_one_level_of_guidance(finished, tmp_path):
    """The level is the episode's: it decides the prompt and what the sandbox holds, it is recorded, and an
    episode's folder is not continued or returned at another level."""
    out, _, _ = finished
    nobody = Scripted([])
    with pytest.raises(ValueError, match="guidance 'full'"):
        runner.run("2q1c", SEED, out, client=nobody, sandbox=guided(), limits=LIMITS, guidance="none")
    with pytest.raises(ValueError, match="guidance is one of"):
        runner.run("2q1c", SEED, tmp_path / "x", client=nobody, sandbox=guided(), limits=LIMITS, guidance="some")
    assert not (tmp_path / "x").exists()
    look = "import os\nprint('ref' in dir(), os.path.isdir('/opt/reference') and len(os.listdir('/opt/reference')))"
    seen = {}
    for level in ("none", "full"):
        folder = tmp_path / level
        made = runner.run("2q1c", SEED, folder, client=Scripted([block(look), block("lab.stop()")]), sandbox=guided(),
                          limits=LIMITS, guidance=level, save_measurements=level == "full")
        run = json.loads((folder / "run.json").read_text())
        # Keeping the lab's replies is a switch of the run; without it the folder holds the two logs only.
        assert run["measurements"] == (level == "full") == (folder / "replies.jsonl.gz").exists()
        assert not (folder / "measurements").exists() and len(runner.read_replies(folder)) == (1 if level == "full" else 0)
        assert made["guidance"] == level == runner.guidance_of(run) and ("reference" in run["guidance"]) == (level == "full")
        assert ("REFERENCE MATERIAL" in made["system_prompt"]) == (level == "full")
        seen[level] = made["turns"][0]["observation"].splitlines()[0]
    assert seen["none"] in ("False False", "False 0")            # no folder (bubblewrap) or an empty one (docker)
    assert seen["full"] == "True 5"
    assert runner.guidance_of({}) == "none" and runner.guidance_of({"guidance": {"level": "full"}}) == "full"


def test_the_code_interface_is_offered_on_the_single_coupler_tier_only(tmp_path):
    with pytest.raises(ValueError, match="tier 2q1c only"):
        runner.run("3q2c", 3_000_000, tmp_path / "x", client=Scripted([]), sandbox=object())
    assert not (tmp_path / "x").exists()


# ------------------------------------------------------------------ what the model is shown again
def test_the_conversation_is_a_function_of_the_transcript():
    turns = [{"reply": f"<think>secret {n}</think>reply {n} " + "r"*500, "observation": f"output {n} " + "o"*700} for n in range(40)]
    whole = runner.conversation("system", "first", turns)
    assert len(whole) == 2 + 2*40 and whole[2]["content"].startswith("reply 0") and "secret" not in json.dumps(whole)
    assert [m["role"] for m in whole[:4]] == ["system", "user", "assistant", "user"]
    short = runner.conversation("system", "first", turns, history_chars=6000, clipped_chars=200)
    assert short == runner.conversation("system", "first", turns, history_chars=6000, clipped_chars=200)
    assert short[-1]["content"] == turns[-1]["observation"] and short[-2]["content"] == "reply 39 " + "r"*500
    assert sum(len(m["content"]) for m in short[2:]) <= 6000
    assert "characters not shown" in json.dumps(short) and "replies and their outputs are no longer shown" in short[1]["content"]
    assert ev.dumps(short) == ev.dumps(runner.conversation("system", "first", json.loads(json.dumps(turns)), 6000, 200))
