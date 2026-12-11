"""Run one episode of the code interface with an LLM behind an OpenAI-compatible server.

    python -m chipcal.run --interface schedule --tier 2q1c --seed 3000000 --out runs/demo \\
        --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3.8-27B

The episode's folder holds two logs, written turn by turn: ``requests.jsonl``, what the trusted side executed (one
record per turn: its protocol requests, an event list for every run), and ``turns.jsonl``, what the model wrote
and saw. The first is the episode for every purpose of scoring: replayed on the chip it gives the same lab state
and the same score, without the model and without its code. The second is the transcript. An interrupted
episode resumes from the two (``chipcal.schedule.episode.Episode.resume``). A finished one leaves
``requests.jsonl.gz``, ``transcript.json`` and ``run.json``.

Unless told not to, a run also keeps what the lab answered, so that an episode can be studied and published
without simulating it again: ``replies.jsonl`` (``.gz`` when finished), one record per request with the reply the
code received, and ``measurements/turn_<n>_run_<k>.json.gz``, the values each run returned. Nothing reads these
files back; ``keep_replies`` writes them again from a request log.

An episode runs at one level of guidance (``chipcal.schedule.prompt``): ``full``, the default, gives the model the
reference material of the sandbox and the guidance sections of the prompt; ``none`` is the bare interface.
``run.json`` records the level and, for ``full``, which material it was. It also records the versions of the
numerical libraries on both sides: ``client``, the sandbox's instrument stack, and ``libraries``, this side's.
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import time
from pathlib import Path

from chipcal import tiers
from chipcal.schedule import events as ev
from chipcal.schedule import sandbox as sandboxmod
from chipcal.schedule.episode import CODE_CHARS, Episode, visible
from chipcal.schedule.prompt import first_message, system_prompt
from chipcal.schedule.session import Session

TIER = "2q1c"
HISTORY_CHARS = 200_000           # the conversation shown to the model, older turns clipped first
CLIPPED_CHARS = 1_500             # what is left of one clipped reply or observation


def code_client(model, base_url, *, api_key="EMPTY", thinking_tokens=4096, code_tokens=4096, top_p=.8, timeout=1800,
                reasoning_effort=None):
    """An OpenAI-compatible client for the code interface: one free reply per turn, the model's thinking first."""
    from chipcal.llm.client import OpenAIClient
    return OpenAIClient(model=model, base_url=base_url, api_key=api_key, timeout=timeout,
                        max_tokens=thinking_tokens + code_tokens, top_p=top_p, top_k=20, json_mode=False,
                        chat_template_kwargs={"enable_thinking": True}, include_reasoning_in_text=True,
                        reasoning_effort=reasoning_effort, two_pass_reasoning=False)


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit//2
    return text[:half] + f"\n... ({len(text) - 2*half} characters not shown) ...\n" + text[-half:]


def conversation(system: str, first: str, turns: list, history_chars: int = HISTORY_CHARS,
                 clipped_chars: int = CLIPPED_CHARS) -> list[dict]:
    """The messages of the next model call: the system prompt, the first message and the turns so far.

    The newest turns are shown in full. Once ``history_chars`` is used up, older replies and observations are
    clipped to their two ends, and the oldest are left out and counted. The rule reads the transcript only, so
    the same transcript always gives the same messages."""
    kept, budget = [], int(history_chars)
    for turn in reversed(turns):
        reply, observation = visible(turn.get("reply") or ""), turn["observation"]
        if len(reply) + len(observation) > budget:
            reply, observation = _clip(reply, clipped_chars), _clip(observation, clipped_chars)
            if len(reply) + len(observation) > budget:
                break
        budget -= len(reply) + len(observation)
        kept.append((reply, observation))
    left_out = len(turns) - len(kept)
    if left_out:
        first += f"\n\n[The first {left_out} replies and their outputs are no longer shown.]"
    messages = [{"role": "system", "content": system}, {"role": "user", "content": first}]
    for reply, observation in reversed(kept):
        messages += [{"role": "assistant", "content": reply or "(empty reply)"}, {"role": "user", "content": observation}]
    return messages


def _append(path: Path, also=None):
    def sink(record):
        with open(path, "a") as handle:
            handle.write(ev.dumps(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        if also is not None:
            also.append(record)
    return sink


def _records(path: Path) -> list:
    """The records of a log; a last line cut off by an interruption is dropped."""
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                out.append(json.loads(line))
            except ValueError:
                break
    return out


def _rewrite(path: Path, records: list) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(ev.dumps(record) + "\n" for record in records))
    temporary.replace(path)


def write_gz(path, text: str, level: int = 9) -> None:
    """``text`` gzipped at ``path``; the same text always gives the same bytes (no time or name in the header)."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=level, mtime=0) as handle:
        handle.write(text.encode())
    temporary.replace(path)


def reply_keeper(out, sink, problems=None):
    """A listener for ``Session.on_reply`` that keeps what the lab answers in the episode folder ``out``.

    ``sink(record)`` receives one record per request: its turn, its number in the turn, the request's op and the
    reply the code received, without the values of a run. Those go to ``measurements/turn_<n>_run_<k>.json.gz``
    ({"turn", "request", "kind", "bins"}: one list per pass of [channel, index, I, Q], lists of shots where the
    schedule kept them) and the record names the file. The event list that produced them is request ``k`` of turn
    ``n`` in the request log. A reply that cannot be written is counted in ``problems`` (a list) and dropped."""
    folder = Path(out) / "measurements"

    def keep(turn, k, logged, reply):
        try:
            record = {"turn": turn, "request": k, "op": logged.get("op"),
                      **{key: value for key, value in reply.items() if key != "bins"}}
            if "bins" in reply:
                name = f"turn_{turn:03d}_run_{k:02d}.json.gz"
                folder.mkdir(exist_ok=True)
                write_gz(folder / name, ev.dumps({"turn": turn, "request": k, "kind": reply.get("kind"),
                                                  "bins": reply["bins"]}), level=6)
                record["measurement"] = name
            sink(record)
        except Exception as error:            # noqa: BLE001 - the episode goes on without this record
            if problems is not None:
                problems.append(f"turn {turn} request {k}: {type(error).__name__}")
    return keep


def read_replies(folder) -> list:
    """The reply log of an episode folder, finished or not; empty for a run that kept none."""
    folder = Path(folder)
    if (folder / "replies.jsonl").exists():
        return _records(folder / "replies.jsonl")
    if not (folder / "replies.jsonl.gz").exists():
        return []
    with gzip.open(folder / "replies.jsonl.gz", "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def keep_replies(tier, seed, turns, out, max_turns=None) -> dict:
    """Write the replies and measurements of an episode into ``out`` from its request log alone, and return the
    replayed score: for a run that kept none, or to check one that did. On the machine that ran the episode the
    files come out byte for byte; another machine rounds differently in the last digits. A log from before the
    reason of a refusal was kept gives the reply of a refused request one fixed sentence (``session.REFUSED``)."""
    from chipcal.schedule.session import replay
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(out / "measurements", ignore_errors=True)
    records, problems = [], []
    session = replay(make_env(tier, seed, max_turns), turns, on_reply=reply_keeper(out, records.append, problems))
    session.on_reply = None                   # the stop of a log that ends early is not a reply of the episode
    session.finish()
    if problems:
        raise RuntimeError(f"replies not written: {problems[:3]}")
    (out / "replies.jsonl").unlink(missing_ok=True)
    write_gz(out / "replies.jsonl.gz", "".join(ev.dumps(record) + "\n" for record in records))
    return session.score()


def read_requests(folder) -> list:
    """The request log of an episode folder, finished or not."""
    folder = Path(folder)
    if (folder / "requests.jsonl").exists():
        return _records(folder / "requests.jsonl")
    with gzip.open(folder / "requests.jsonl.gz", "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def make_env(tier, seed, max_turns=None):
    """A reset environment for the code interface on one chip: discovery on, nothing repaired."""
    env = tiers.make_env(tier, guardrails=False, **({"max_turns": int(max_turns)} if max_turns else {}))
    env.reset(seed=int(seed), chain=tiers.sample(tier, seed).chain)
    return env


def guidance_of(metadata: dict) -> str:
    """The level of guidance a ``run.json`` records; runs from before the levels existed had none."""
    return ((metadata or {}).get("guidance") or {}).get("level", "none")


def libraries() -> dict:
    """The versions of Python, NumPy and SciPy on this side: the one that simulates the chip, draws every count
    and fits the final benchmark. ``run.json`` records them, because a replay gives the recorded numbers only with
    a NumPy that draws the same counts from a seed (docs/schedule-protocol.md, "Logs, replay and the leaderboard")."""
    import platform

    import numpy
    import scipy
    return {"python": platform.python_version(), "numpy": numpy.__version__, "scipy": scipy.__version__}


def run(tier, seed, out, *, client, temperature=.7, max_turns=None, resume=True, sandbox=None, limits=None,
        history_chars=HISTORY_CHARS, guidance="full", save_measurements=True) -> dict:
    """One episode of the code interface on chip ``seed``; returns the transcript (``transcript.json``).

    ``sandbox`` is a provider from ``chipcal.schedule.sandbox`` (the first that works here when None). With
    ``resume`` an interrupted episode continues from its logs and a finished one is returned as recorded.
    ``guidance`` is "full" (reference material in the sandbox, guidance sections in the prompt) or "none".
    ``save_measurements`` keeps the lab's replies and the values of every run in the folder (``reply_keeper``);
    an interrupted episode goes on as it started, with them or without."""
    from chipcal.run import atomic_json
    out, tier = Path(out), tiers.get(tier)
    if tier.name != TIER:
        raise ValueError(f"the code interface runs on tier {TIER} only: couplers are simulated in isolated cells, so a "
                         "schedule on a larger chip has no defined physics yet")
    if guidance not in sandboxmod.GUIDANCE:
        raise ValueError(f"guidance is one of {list(sandboxmod.GUIDANCE)}, not {guidance!r}")
    previous = json.loads((out / "run.json").read_text()) if (out / "run.json").exists() else None
    if previous is not None and not resume:
        raise FileExistsError(out)
    if previous is not None and guidance_of(previous) != guidance:
        raise ValueError(f"{out} holds an episode run with guidance {guidance_of(previous)!r}; it cannot go on with "
                         f"guidance {guidance!r}")
    if previous is not None and previous.get("status") == "complete" and (out / "transcript.json").exists():
        return json.loads((out / "transcript.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    provider = sandbox or sandboxmod.provider()
    limits = limits or sandboxmod.Limits()
    material = {"level": guidance, **({"reference": sandboxmod.reference_pins()} if guidance == "full" else {})}
    # An episode keeps the lab's replies from its first turn or not at all: a folder goes on as it started.
    keeping = bool(save_measurements) if previous is None else bool(previous.get("measurements"))
    metadata = dict(tier=tier.name, seed=int(seed), split=tiers.split_of(seed), generator=tiers.GENERATOR_VERSION,
                    interface="schedule", temperature=temperature, started=time.time(), status="running",
                    resumed=bool(previous), segments=int((previous or {}).get("segments", 0)) + 1,
                    sandbox=provider.name, client=sandboxmod.pins(), libraries=libraries(), guidance=material,
                    measurements=keeping,
                    limits=dict(cpu_s=limits.cpu_s, wall_s=limits.wall_s, memory_bytes=limits.memory_bytes,
                                output_chars=limits.output_chars))
    atomic_json(out / "run.json", metadata)
    requests_path, turns_path, packed = out / "requests.jsonl", out / "turns.jsonl", out / "requests.jsonl.gz"
    replies_path, replies_packed = out / "replies.jsonl", out / "replies.jsonl.gz"
    for path, gz in ((requests_path, packed), (replies_path, replies_packed)):
        if gz.exists() and not path.exists():              # interrupted between packing the log and finishing
            with gzip.open(gz, "rt") as handle:
                path.write_text(handle.read())

    def fresh():
        return make_env(tier, seed, max_turns)
    try:
        turns = []
        with sandboxmod.Sandbox(provider, limits, guidance) as box:
            stored_requests, stored_turns = _records(requests_path), _records(turns_path)
            count = min(len(stored_requests), len(stored_turns))
            if previous is not None and count:
                _rewrite(requests_path, stored_requests[:count])
                _rewrite(turns_path, stored_turns[:count])
                if keeping:                                 # without what a turn cut short left behind
                    _rewrite(replies_path, [r for r in _records(replies_path) if r["turn"] <= count])
                    for path in (out / "measurements").glob("turn_*_run_*.json.gz"):
                        if int(path.name.split("_")[1]) > count:
                            path.unlink()
                turns = stored_turns[:count]
                first = first_message(Session(fresh()).state())
                episode = Episode.resume(fresh, box, stored_requests[:count], turns, request_sink=_append(requests_path),
                                         sink=_append(turns_path, turns))
            else:
                for path in (requests_path, turns_path):
                    path.write_text("")
                for path in (packed, out / "transcript.json", replies_path, replies_packed):
                    path.unlink(missing_ok=True)
                shutil.rmtree(out / "measurements", ignore_errors=True)
                episode = Episode(Session(fresh(), sink=_append(requests_path)), box, sink=_append(turns_path, turns))
                first = episode.start()
            session = episode.session
            lost = []
            if keeping:
                replies_path.touch()
                session.on_reply = reply_keeper(out, _append(replies_path), lost)
            system = system_prompt(max_turns=session.max_turns, limits=limits, code_chars=CODE_CHARS, guidance=guidance)
            while not episode.over:
                completion = client.generate(conversation(system, first, turns, history_chars), temperature=temperature)
                episode.step(completion.text, usage=completion.raw)
                last = turns[-1]
                print(json.dumps({"turn": last["turn"], "status": last["status"], "requests": last["requests"],
                                  "lab_time_s": last["lab_time_s"]}), flush=True)
        score = session.score()
        transcript = {"interface": "schedule", "tier": tier.name, "seed": int(seed), "guidance": guidance,
                      "system_prompt": system,
                      "first_message": first, "turns": turns, "score": score, "end_reason": session.end_reason,
                      "final_config": [config.as_dict() for config in session.chain_env.configs]}
        atomic_json(out / "transcript.json", transcript)
        write_gz(packed, requests_path.read_text())
        requests_path.unlink()
        if keeping:
            write_gz(replies_packed, replies_path.read_text())
            replies_path.unlink()
            if lost:
                metadata["measurements_lost"] = lost[:20]
        metadata.update(status="complete", finished=time.time(), score=score)
        atomic_json(out / "run.json", metadata)
        return transcript
    except BaseException as error:
        metadata.update(status="failed", finished=time.time(), error=f"{type(error).__name__}: {error}")
        atomic_json(out / "run.json", metadata)
        raise


def replay_score(tier, seed, turns, max_turns=None) -> dict:
    """The score of an episode replayed from its request log: no model, no sandbox, no submitted code."""
    from chipcal.schedule.session import replay
    session = replay(make_env(tier, seed, max_turns), turns)
    session.finish()                          # a log that ends before its episode did is scored as stopped there
    return session.score()


__all__ = ["code_client", "conversation", "guidance_of", "keep_replies", "make_env", "read_replies", "read_requests",
           "replay_score", "reply_keeper", "run", "write_gz"]
