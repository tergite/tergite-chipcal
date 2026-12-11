"""The public leaderboard: build, validate and verify submissions, and render LEADERBOARD.md.

    python scripts/leaderboard.py new --from results/my-model --name "My model" --kind model --model org/model \\
        --track raw --submitter "My lab" --out leaderboard/submissions/2026-11-01-my-model
    python scripts/leaderboard.py validate
    python scripts/leaderboard.py verify leaderboard/submissions/2026-11-01-my-model --chips 2
    python scripts/leaderboard.py render            # LEADERBOARD.md + docs/leaderboard-*.svg; --check: fail if stale

A submission is a folder in leaderboard/submissions/ holding meta.json, episodes.jsonl (the rows of
scripts/evaluate.py) and, for a model, actions.jsonl (every episode's actions, taken from its transcripts). Every
number on the board is recomputed here from the rows. The simulator is deterministic given a chip and an action
sequence, so verify replays the actions of a few chips (a model) or reruns the policy on them (code) and checks the
recorded scores. See leaderboard/README.md for the rules.

A model entry of the code interface ("interface": "schedule" in meta.json) holds requests.jsonl.gz in place of
actions.jsonl: for every episode the protocol requests the environment executed, an event list for each schedule.
verify replays those requests and nothing else; the code the model wrote is never run. Such an entry states the
level of guidance its episodes ran at ("guidance": "full" or "none"; chipcal.schedule.prompt). Entries of the code
interface have a board of their own, a section of LEADERBOARD.md per tier, and a chart of their own: the chips and
the score are those of the other entries, the task is not, so the two are not ranked together.

A request log is megabytes per episode, too much for the repository once an entry has more than a few chips. Such
an entry holds requests.json in place of the log: its address in the dataset of runs, its SHA-256 and its size.

    python scripts/leaderboard.py detach leaderboard/submissions/2026-11-01-my-model      # the log leaves the folder

validate needs no network: it checks the pointer, and the log too when it is on this machine. verify downloads the
log if it must, and uses no file whose hash differs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
from importlib import metadata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import bootstrap_ci, run_one  # noqa: E402

from chipcal import splits, tiers  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUBMISSIONS = ROOT / "leaderboard" / "submissions"
BOARD = ROOT / "LEADERBOARD.md"
KINDS = ("model", "code")
INTERFACES = ("json", "schedule")
SCHEDULE_TIER = "2q1c"
TRACKS = {"raw": "task description only", "guided": "with a strategy prompt, identified by its sha256",
          "baseline": "code baseline, no model"}
REQUIRED = ("name", "kind", "track", "tier", "benchmark", "chipcal_version", "date", "submitter")
# v0.2 kept the v0.1 chips and recomputed only ceilings, so an episode run on either is an episode on the same chip.
SAME_CHIPS = ("v0.1", "v0.2")
SCORE_TOLERANCE = 1e-6
# The request log of a code-interface entry: the file in its folder, or a pointer to the file in the dataset of runs.
REQUESTS, POINTER = "requests.jsonl.gz", "requests.json"
RUNS = "https://huggingface.co/datasets/tergite/tergite-chipcal-runs"
POINTER_PREFIXES = (RUNS + "/resolve/",)          # a pointer leads to the maintainers' dataset and nowhere else
STAGING = ROOT / "build" / "hf-runs"              # where scripts/export_runs.py builds that dataset
REPOSITORY_LOG_BYTES = 5 * 1024**2                # a larger log is not kept in the repository
MAX_LOG_BYTES = 2 * 1024**3


def load(folder: Path) -> tuple[dict, list[dict], dict]:
    meta = json.loads((folder / "meta.json").read_text())
    rows = [json.loads(line) for line in (folder / "episodes.jsonl").read_text().splitlines() if line.strip()]
    actions = {}
    if (folder / "actions.jsonl").exists():
        for line in (folder / "actions.jsonl").read_text().splitlines():
            if line.strip():
                a = json.loads(line)
                actions[(a["seed"], a["sample"])] = a["actions"]
    return meta, rows, actions


def cache_dir() -> Path:
    """Where request logs taken out of an entry, or downloaded, are kept on this machine."""
    base = os.environ.get("CHIPCAL_CACHE") or Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "chipcal"
    return Path(base) / "requests"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_pointer(folder: Path) -> dict | None:
    """What requests.json of an entry says, or None for an entry without one."""
    return json.loads((folder / POINTER).read_text()) if (folder / POINTER).exists() else None


def pointer_problems(pointer) -> list[str]:
    if not isinstance(pointer, dict):
        return [f"{POINTER}: must be an object with url, sha256 and bytes"]
    problems = []
    url, digest, size = pointer.get("url"), pointer.get("sha256"), pointer.get("bytes")
    if not (isinstance(url, str) and url.startswith(POINTER_PREFIXES) and url.endswith("/" + REQUESTS)):
        problems.append(f"{POINTER}: url must name a {REQUESTS} under {' or '.join(POINTER_PREFIXES)}")
    if not (isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)):
        problems.append(f"{POINTER}: sha256 must be 64 hexadecimal digits")
    if not (isinstance(size, int) and not isinstance(size, bool) and 0 < size <= MAX_LOG_BYTES):
        problems.append(f"{POINTER}: bytes must be the size of the file")
    return problems


def request_log(folder: Path, fetch: bool = True) -> Path | None:
    """The request log of a code-interface entry: the file in its folder, or the file its pointer names.

    A pointed-to log is taken from the local build of the dataset (build/hf-runs) or from the cache, and
    downloaded into the cache when ``fetch``. A file whose size or SHA-256 is not the pointer's is never used.
    None: the log is not on this machine and was not to be fetched."""
    if (folder / REQUESTS).exists():
        return folder / REQUESTS
    pointer = read_pointer(folder)
    if pointer is None:
        raise FileNotFoundError(f"{folder.name} holds neither {REQUESTS} nor {POINTER}")
    problems = pointer_problems(pointer)
    if problems:
        raise ValueError("; ".join(problems))
    cached = cache_dir() / f"{pointer['sha256']}.jsonl.gz"
    tier = str(json.loads((folder / "meta.json").read_text()).get("tier", ""))
    for candidate in (STAGING / tier / folder.name / REQUESTS, cached):
        if candidate.is_file() and candidate.stat().st_size == pointer["bytes"] and sha256_of(candidate) == pointer["sha256"]:
            return candidate
    if not fetch:
        return None
    import urllib.request
    cached.parent.mkdir(parents=True, exist_ok=True)
    partial = cached.with_name(cached.name + ".part")
    digest, size = hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(pointer["url"], timeout=120) as response, open(partial, "wb") as handle:
            while size <= pointer["bytes"] and (block := response.read(1 << 20)):
                size += len(block)
                digest.update(block)
                handle.write(block)
        if size != pointer["bytes"] or digest.hexdigest() != pointer["sha256"]:
            raise ValueError(f"{pointer['url']} is not the file {POINTER} describes: its size or SHA-256 differs")
        partial.replace(cached)
    finally:
        partial.unlink(missing_ok=True)
    return cached


def _episodes(path: Path):
    """((seed, sample), line) for every episode of a packed request log. The line is left unparsed: one episode is
    megabytes of JSON, and most readers want a few of them or only their names."""
    import gzip
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.strip():
                head = re.match(r'\{"seed":\s*(\d+),\s*"sample":\s*(\d+),', line)
                if head is None:
                    record = json.loads(line)
                    yield (record["seed"], record["sample"]), line
                else:
                    yield (int(head[1]), int(head[2])), line


def request_keys(folder: Path, fetch: bool = False) -> set | None:
    """The (seed, sample) of every episode in an entry's request log; None when the log is not on this machine."""
    path = request_log(folder, fetch)
    return None if path is None else {key for key, _ in _episodes(path)}


def load_requests(folder: Path, only=None) -> dict:
    """{(seed, sample): the episode's turns} of a code-interface entry: each turn's protocol requests. ``only``
    names the episodes to read (all of them when None)."""
    return {key: json.loads(line)["turns"] for key, line in _episodes(request_log(folder))
            if only is None or key in only}


def detach(folder: Path, url: str | None = None) -> Path:
    """Take the request log out of an entry. The folder keeps requests.json (address, SHA-256, size); the file
    moves to the cache, where verify and scripts/export_runs.py find it. Returns the file's new place."""
    held = folder / REQUESTS
    if not held.exists():
        raise SystemExit(f"{folder} holds no {REQUESTS}")
    tier = json.loads((folder / "meta.json").read_text())["tier"]
    pointer = {"url": url or f"{RUNS}/resolve/main/{tier}/{folder.name}/{REQUESTS}",
               "sha256": sha256_of(held), "bytes": held.stat().st_size}
    problems = pointer_problems(pointer)
    if problems:
        raise SystemExit("; ".join(problems))
    kept = cache_dir() / f"{pointer['sha256']}.jsonl.gz"
    kept.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(held), str(kept))
    (folder / POINTER).write_text(json.dumps(pointer, indent=2) + "\n")
    return kept


def validate(folder: Path) -> list[str]:
    """Problems with one submission (empty when it is valid)."""
    problems = []
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}-[a-z0-9][a-z0-9.-]*", folder.name):
        problems.append("folder name must be YYYY-MM-DD-<lowercase-slug>")
    try:
        meta, rows, actions = load(folder)
    except (OSError, ValueError, KeyError) as error:
        return problems + [f"unreadable submission: {error}"]
    problems += [f"meta.json: missing {k}" for k in REQUIRED if not meta.get(k)]
    if meta.get("kind") not in KINDS:
        problems.append(f"meta.json: kind must be one of {KINDS}")
    if meta.get("track") not in TRACKS:
        problems.append(f"meta.json: track must be one of {list(TRACKS)}")
    if meta.get("kind") == "model" and not meta.get("model"):
        problems.append("meta.json: a model entry names its model")
    if meta.get("kind") == "code" and not meta.get("policy"):
        problems.append("meta.json: a code entry names its scripts/evaluate.py --policy")
    if meta.get("track") == "guided" and not meta.get("prompt_addendum_sha256"):
        problems.append("meta.json: the guided track discloses prompt_addendum_sha256")
    if meta.get("benchmark") not in SAME_CHIPS:
        problems.append(f"meta.json: benchmark must be one of {SAME_CHIPS}")
    tier = meta.get("tier")
    if tier not in tiers.TIERS:
        return problems + [f"meta.json: tier must be one of {sorted(tiers.TIERS)}"]
    frozen = {c["seed"] for c in splits.benchmark(tier)}
    keys = [(r.get("seed"), r.get("sample")) for r in rows]
    if not rows:
        problems.append("episodes.jsonl is empty")
    if len(set(keys)) != len(keys):
        problems.append("episodes.jsonl repeats an episode (seed, sample)")
    for r in rows:
        if r.get("tier") != tier or r.get("seed") not in frozen:
            problems.append(f"episode {r.get('tier')} {r.get('seed')} is not a frozen {tier} chip")
        if any(k not in r for k in ("score", "success", "n_turns", "n_invalid_actions")):
            problems.append(f"episode {r.get('seed')} lacks score, success, n_turns or n_invalid_actions")
    interface = meta.get("interface", "json")
    if interface not in INTERFACES:
        problems.append(f"meta.json: interface must be one of {INTERFACES}")
    elif interface == "schedule":
        from chipcal.schedule.sandbox import GUIDANCE
        if meta.get("kind") != "model" or tier != SCHEDULE_TIER:
            problems.append(f"meta.json: the schedule interface takes model entries on tier {SCHEDULE_TIER}")
        if meta.get("guidance") not in GUIDANCE:
            problems.append(f"meta.json: an entry of the schedule interface states its guidance, one of {GUIDANCE}")
        problems += [f"episode {r.get('seed')} ran with guidance {r.get('guidance')!r}, the entry states {meta.get('guidance')!r}"
                     for r in rows if r.get("guidance") != meta.get("guidance")]
        held = folder / REQUESTS
        if held.exists() and (folder / POINTER).exists():
            problems.append(f"an entry holds {REQUESTS} or {POINTER}, not both")
        if held.exists() and held.stat().st_size > REPOSITORY_LOG_BYTES:
            problems.append(f"{REQUESTS} is {held.stat().st_size / 1024**2:.0f} MB; a log above "
                            f"{REPOSITORY_LOG_BYTES // 1024**2} MB is kept in the dataset of runs (leaderboard.py detach)")
        try:
            logged = request_keys(folder)
        except (OSError, ValueError, KeyError) as error:
            return problems + [f"requests.jsonl.gz: unreadable: {error}"]
        if logged is not None:                    # None: the log is in the dataset and not here; verify fetches it
            problems += [f"requests.jsonl.gz: no requests for episode {k}" for k in keys if k not in logged]
    elif meta.get("kind") == "model":
        problems += [f"actions.jsonl: no actions for episode {k}" for k in keys if k not in actions]
    return problems


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % Wilson interval of a rate k / n."""
    p, d = k / n, 1 + z * z / n
    centre, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - half) / d), min(1.0, (centre + half) / d)


def summary(meta: dict, rows: list[dict]) -> dict:
    """The board's numbers, recomputed from the episode rows. The headline is the calibration rate: the fraction of
    episodes whose every final gate reaches f_star = 0.95."""
    tier = meta["tier"]
    per_chip: dict[int, list[float]] = {}
    for r in rows:
        per_chip.setdefault(r["seed"], []).append(r["score"])
    mean, lo, hi = bootstrap_ci([np.mean(v) for v in per_chip.values()])
    normalized = []
    for r in rows:
        ceilings = splits.ceiling(tier, r["seed"])
        finals = r.get("final_rb_fidelity_per_coupler") or ({"c0": r["score"]} if len(ceilings) == 1 else None)
        if finals is not None:
            normalized.append(splits.normalized_score(finals, ceilings))
    turns = sum(r["n_turns"] or 0 for r in rows) or 1
    calibrated = sum(bool(r["success"]) for r in rows)
    rate_lo, rate_hi = wilson(calibrated, len(rows))
    return {"chips": len(per_chip), "samples": round(len(rows) / len(per_chip)), "mean": mean, "lo": lo, "hi": hi,
            "normalized": float(np.mean(normalized)) if normalized else None,
            "calibrated": calibrated, "episodes": len(rows), "rate": calibrated / len(rows),
            "rate_lo": rate_lo, "rate_hi": rate_hi,
            "invalid": sum(r["n_invalid_actions"] or 0 for r in rows) / turns,
            "parse": sum(r.get("parse_failures", 0) for r in rows) / turns,
            # Code interface: the replies whose code stopped with an error, ran out of its limits or lost its sandbox.
            "code_errors": (sum(r["code_errors"] for r in rows) / turns if all("code_errors" in r for r in rows) else None),
            "complete": set(per_chip) == {c["seed"] for c in splits.benchmark(tier)}}


def replay(tier: str, seed: int, actions: list, discovery: bool = True) -> float:
    """The score of an episode replayed from its actions, without its model."""
    env = tiers.make_env(tier, discovery=discovery)
    env.reset(seed=int(seed), chain=tiers.sample(tier, seed).chain)
    for action in actions:
        if env._terminated or env.step(action).terminated:
            break
    if not env._terminated:
        env.step({"stop": True})
    return float(env.score()["score"])


def replay_requests(tier: str, seed: int, turns: list) -> float:
    """The score of a code-interface episode replayed from its stored requests: event lists and commits go to the
    environment again, in order. Nothing the model wrote is run, and no sandbox is started."""
    from chipcal.schedule.runner import replay_score
    return float(replay_score(tier, seed, turns)["score"])


def verify(folder: Path, chips: int) -> list[str]:
    """Recompute the scores of ``chips`` episodes, chosen from the folder name, and compare them with the rows."""
    meta, rows, actions = load(folder)
    rng = random.Random(int(hashlib.sha256(folder.name.encode()).hexdigest(), 16))
    chosen = rng.sample(rows, min(chips, len(rows)))
    requests = (load_requests(folder, only={(r["seed"], r["sample"]) for r in chosen})
                if meta.get("interface") == "schedule" else {})
    problems = []
    for r in chosen:
        if meta.get("interface") == "schedule":
            got = replay_requests(meta["tier"], r["seed"], requests[(r["seed"], r["sample"])])
        elif meta["kind"] == "model":
            got = replay(meta["tier"], r["seed"], actions[(r["seed"], r["sample"])], meta.get("discovery", True))
        else:
            got = run_one(dict(tier=meta["tier"], seed=r["seed"], chain=tiers.sample(meta["tier"], r["seed"]).chain,
                               sample=r["sample"], policy=meta["policy"]))["score"]
        ok = abs(got - r["score"]) <= SCORE_TOLERANCE
        print(f"{folder.name}: chip {r['seed']} sample {r['sample']}: recorded {r['score']:.6f}, "
              f"recomputed {got:.6f} {'ok' if ok else 'MISMATCH'}", flush=True)
        if not ok:
            problems.append(f"chip {r['seed']}: recorded {r['score']} but the episode scores {got}")
    if problems and library_note(meta):
        print(library_note(meta), flush=True)
    return problems


def library_note(meta: dict) -> str | None:
    """A line for a verification that failed on a machine whose NumPy is not the entry's. NumPy 2.5.0 corrected its
    binomial sampler: releases before and after it draw other counts from the same seed in a small share of the
    draws, and the final benchmark is made of such draws (docs/schedule-protocol.md). None when the entry did not
    record its libraries or this NumPy is the same."""
    ran = (meta.get("settings") or {}).get("libraries")
    if not isinstance(ran, dict) or not ran.get("numpy") or ran["numpy"] == np.__version__:
        return None
    return (f"note: the entry's episodes ran with NumPy {ran['numpy']}, this is NumPy {np.__version__}. Releases before "
            "and after 2.5.0 draw other counts from the same seed in a small share of the draws; that alone can move "
            "a score. Verify with the entry's NumPy before reading a mismatch as a wrong score.")


def rank_key(entry: tuple[dict, dict, str]):
    """Calibration rate first, mean score as the tie-break."""
    meta, s, _ = entry
    return -s["rate"], -s["mean"], meta["name"]


def load_entries() -> list[tuple[dict, dict, str]]:
    """Every submission as (meta, summary, path relative to the repository)."""
    entries = []
    for folder in sorted(p for p in SUBMISSIONS.iterdir() if p.is_dir()):
        meta, rows, _ = load(folder)
        entries.append((meta, summary(meta, rows), folder.relative_to(ROOT).as_posix()))
    return entries


def interface_of(meta: dict) -> str:
    """The interface an entry ran on: "json" (calibration nodes as JSON actions) unless its meta.json says otherwise."""
    return meta.get("interface", "json")


def code_board(tier: str, entries: list[tuple[dict, dict, str]]) -> list[str]:
    """The lines of a tier's board of the code interface; none when it has no entry."""
    if not entries:
        return []
    chips = splits.benchmark(tier)
    ceilings = [min(c["ceiling"]) for c in chips]
    header = ["| # | Entry | Guidance | Chips × samples | Calibrated (every final F ≥ 0.95), 95 % CI "
              "| Min final-RB F, mean (95 % CI) | Score / ceiling | Code failed / reply | No code / reply "
              "| Refused requests / reply | Evidence | Date |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def row(rank, meta, s, path):
        name = f"[{meta['name']}]({path})"
        if meta.get("caveat"):
            name += f" ({meta['caveat']})"
        norm = f"{s['normalized']:.3f}" if s["normalized"] is not None else "–"
        failed = f"{s['code_errors']:.3f}" if s["code_errors"] is not None else "–"
        return (f"| {rank} | {name} | {meta['guidance']} | {s['chips']} × {s['samples']} "
                f"| **{s['calibrated']} / {s['episodes']}** ({100 * s['rate_lo']:.0f}–{100 * s['rate_hi']:.0f} %) "
                f"| {s['mean']:.3f} ({s['lo']:.3f}–{s['hi']:.3f}) | {norm} "
                f"| {failed} | {s['parse']:.3f} | {s['invalid']:.3f} | schedules, replayable | {meta['date']} |")

    complete = sorted((e for e in entries if e[1]["complete"]), key=rank_key)
    partial = sorted((e for e in entries if not e[1]["complete"]), key=rank_key)
    lines = [f"## {tier}, code interface ({len(chips)} frozen chips, benchmark {splits.VERSION})", "",
             "The same chips and the same score, another task: the model writes qblox-scheduler code, a sandbox compiles",
             "it and the simulator plays it ([docs/schedule-protocol.md](docs/schedule-protocol.md)); no calibration node",
             "is given. Guidance **full**: reference material to read in the sandbox and guidance in the prompt;",
             "**none**: the bare interface. These entries are ranked among themselves.", "", *header]
    lines += [row(i + 1, *e) for i, e in enumerate(complete)]
    lines += [f"| – | *Physics ceiling (privileged oracle, a lower bound)* | – | {len(chips)} | *{len(chips)} / {len(chips)}* "
              f"| *median {np.median(ceilings):.3f} ({min(ceilings):.3f}–{max(ceilings):.3f})* | *1* | – | – | – | – | – |", ""]
    if partial:
        lines += ["Partial entries (not every frozen chip; not ranked):", "", *header]
        lines += [row("–", *e) for e in partial]
        lines += [""]
    return lines


def render() -> str:
    entries = load_entries()
    lines = ["# Leaderboard", "",
             "Generated by `python scripts/leaderboard.py render` from [leaderboard/submissions](leaderboard/submissions);",
             "do not edit by hand. To add an entry, see [leaderboard/README.md](leaderboard/README.md). Every number is",
             "recomputed from the submitted episodes, and a model entry's actions can be replayed to verify its scores.", ""]
    for tier in sorted({m["tier"] for m, _, _ in entries}, key=list(tiers.TIERS).index):
        chips = splits.benchmark(tier)
        ceilings = [min(c["ceiling"]) for c in chips]
        header = ["| # | Entry | Track | Chips × samples | Calibrated (every final F ≥ 0.95), 95 % CI "
                  "| Min final-RB F, mean (95 % CI) | Score / ceiling | Invalid / turn | Parse fail / turn | Evidence | Date |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]

        def row(rank, meta, s, path):
            name = f"[{meta['name']}]({path})"
            if meta.get("caveat"):
                name += f" ({meta['caveat']})"
            evidence = "actions, replayable" if meta["kind"] == "model" else f"code: `{meta['policy']}`"
            parse = f"{s['parse']:.3f}" if meta["kind"] == "model" else "–"
            norm = f"{s['normalized']:.3f}" if s["normalized"] is not None else "–"
            track = meta["track"]
            return (f"| {rank} | {name} | {track} | {s['chips']} × {s['samples']} "
                    f"| **{s['calibrated']} / {s['episodes']}** ({100 * s['rate_lo']:.0f}–{100 * s['rate_hi']:.0f} %) "
                    f"| {s['mean']:.3f} ({s['lo']:.3f}–{s['hi']:.3f}) | {norm} "
                    f"| {s['invalid']:.3f} | {parse} | {evidence} | {meta['date']} |")

        tier_entries = [(m, s, p) for m, s, p in entries if m["tier"] == tier and interface_of(m) == "json"]
        complete = sorted((e for e in tier_entries if e[1]["complete"]), key=rank_key)
        partial = sorted((e for e in tier_entries if not e[1]["complete"]), key=rank_key)
        lines += [f"## {tier} ({len(chips)} frozen chips, benchmark {splits.VERSION})", "", *header]
        lines += [row(i + 1, *e) for i, e in enumerate(complete)]
        lines += [f"| – | *Physics ceiling (privileged oracle, a lower bound)* | – | {len(chips)} | *{len(chips)} / {len(chips)}* "
                  f"| *median {np.median(ceilings):.3f} ({min(ceilings):.3f}–{max(ceilings):.3f})* | *1* | – | – | – | – |", ""]
        if partial:
            lines += ["Partial entries (not every frozen chip; not ranked):", "", *header]
            lines += [row("–", *e) for e in partial]
            lines += [""]
        lines += code_board(tier, [e for e in entries if e[0]["tier"] == tier and interface_of(e[0]) == "schedule"])
    lines += ["Ranked by calibration rate (the fraction of chips whose every final gate reaches F ≥ 0.95), then by the "
              "mean score. Rates carry 95 % Wilson intervals, means 95 % bootstrap intervals.", "",
              "Tracks: " + "; ".join(f"**{k}**: {v}" for k, v in TRACKS.items()) + ".", ""]
    return "\n".join(lines)


PLOT_TIERS = ("2q1c",)
THEMES = {
    # Transparent background, so the chart sits on GitHub's own light or dark page.
    "light": {"primary": "#1f2328", "secondary": "#59636e", "muted": "#818b98", "grid": "#e1e6eb",
              "model": "#2a78d6", "baseline": "#59636e", "ring": "#ffffff", "band": "#2a78d6", "band_opacity": 0.14},
    "dark": {"primary": "#f0f6fc", "secondary": "#9198a1", "muted": "#7d8590", "grid": "#2a3038",
             "model": "#3987e5", "baseline": "#9198a1", "ring": "#0d1117", "band": "#3987e5", "band_opacity": 0.28},
}
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"


def plot_path(tier: str, theme: str, interface: str = "json") -> Path:
    return ROOT / "docs" / f"leaderboard-{tier}{'-code' if interface == 'schedule' else ''}-{theme}.svg"


def _text_width(text: str, size: float) -> float:
    """A conservative width estimate for the sans-serif stack (no font metrics in a static SVG)."""
    narrow, wide = set("ijlI.,:;'()[] |·1"), set("mwMW@%")
    return size * sum(0.3 if c in narrow else 0.85 if c in wide else 0.62 if c.isupper() else 0.55 for c in text)


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def plot(tier: str, entries: list[tuple[dict, dict, str]], theme: str, interface: str = "json") -> str:
    """The tier's board of one interface as a static SVG: every entry's calibration rate with its 95 % CI, beside the
    physics ceiling (every frozen chip admits a calibrated gate)."""
    c = THEMES[theme]
    chips = splits.benchmark(tier)
    ceilings = [min(ch["ceiling"]) for ch in chips]
    tier_entries = sorted((e for e in entries if e[0]["tier"] == tier and interface_of(e[0]) == interface), key=rank_key)
    code = interface == "schedule"
    rows = [{"name": "Physics ceiling (privileged oracle)",
             "sub": f"{len(chips)} chips · every chip admits F ≥ {min(ceilings):.3f}, a lower bound",
             "mean": 1.0, "lo": 1.0, "hi": 1.0, "kind": "ceiling",
             "value": "100 %", "note": f"median ceiling F {np.median(ceilings):.3f}"}]
    for meta, s, _ in tier_entries:
        scope = f"{s['chips']} chips" if s["complete"] else f"{s['chips']} of {len(chips)} chips, partial"
        label = f"{meta['guidance']} guidance" if code else meta["track"]
        rows.append({"name": meta["name"], "sub": f"{scope} · {label}", "mean": s["rate"], "lo": s["rate_lo"],
                     "hi": s["rate_hi"], "kind": meta["kind"], "value": f"{100 * s['rate']:.0f} %",
                     "note": f"mean F {s['mean']:.3f}", "caveat": meta.get("caveat")})

    pad, row_h, name_size, sub_size = 16, 44, 13, 11
    label_w = max(max(_text_width(r["name"], name_size), _text_width(r["sub"], sub_size),
                      _text_width(r.get("caveat") or "", sub_size)) for r in rows) + 24
    value_w = max(_text_width(r["note"], sub_size) for r in rows) + 28
    width = 880
    x0, x1 = pad + label_w, width - pad - value_w
    top = 96
    heights = [row_h + (14 if r.get("caveat") else 0) for r in rows]
    starts = [top + sum(heights[:i]) for i in range(len(rows))]
    height = top + sum(heights) + 52
    sx = lambda v: x0 + (x1 - x0) * v  # noqa: E731

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height:.0f}" '
           f'viewBox="0 0 {width} {height:.0f}" font-family="{FONT}" role="img" '
           f'aria-label="tergite-chipcal {tier} leaderboard{", code interface" if code else ""}: calibration rate with '
           f'95 % confidence interval per entry">']
    out.append(f'<text x="{pad}" y="26" font-size="15" font-weight="600" fill="{c["primary"]}">'
               f'tergite-chipcal leaderboard · {tier}{" · code interface" if code else ""}</text>')
    out.append(f'<text x="{pad}" y="46" font-size="12" fill="{c["secondary"]}">Chips calibrated: every final CZ '
               f'reaches RB fidelity ≥ 0.95, with 95 % CI. Higher is better.</text>')
    # Legend: model vs code baseline vs ceiling, marks beside text-coloured labels.
    lx = pad
    kinds = (("model", "language model"), ("baseline", "code baseline"), ("ceiling", "physics ceiling"))
    for kind, label in (kinds[::2] if code else kinds):                # the code interface has no code baseline
        cy = 70
        if kind == "ceiling":
            out.append(f'<rect x="{lx}" y="{cy - 5}" width="18" height="10" rx="2" fill="{c["band"]}" fill-opacity="{c["band_opacity"]}"/>')
            out.append(f'<line x1="{lx + 9}" y1="{cy - 5}" x2="{lx + 9}" y2="{cy + 5}" stroke="{c["band"]}" stroke-width="2"/>')
            lx += 24
        else:
            out.append(f'<circle cx="{lx + 5}" cy="{cy}" r="5" fill="{c[kind]}"/>')
            lx += 16
        out.append(f'<text x="{lx}" y="{cy + 4}" font-size="12" fill="{c["secondary"]}">{label}</text>')
        lx += _text_width(label, 12) + 22

    plot_top, plot_bottom = top, top + sum(heights)
    # Gridlines and reference lines span every row.
    for v in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{sx(v):.1f}" y1="{plot_top}" x2="{sx(v):.1f}" y2="{plot_bottom}" '
                   f'stroke="{c["grid"]}" stroke-width="1"/>')
        out.append(f'<text x="{sx(v):.1f}" y="{plot_bottom + 18}" font-size="11" text-anchor="middle" '
                   f'fill="{c["muted"]}">{100 * v:.0f} %</text>')
    out.append(f'<text x="{(x0 + x1) / 2:.1f}" y="{plot_bottom + 38}" font-size="11" text-anchor="middle" '
               f'fill="{c["secondary"]}">chips calibrated</text>')

    for i, r in enumerate(rows):
        cy = starts[i] + row_h / 2
        if i:
            out.append(f'<line x1="{pad}" y1="{starts[i]}" x2="{width - pad}" y2="{starts[i]}" '
                       f'stroke="{c["grid"]}" stroke-width="1" stroke-opacity="0.6"/>')
        style = ' font-style="italic"' if r["kind"] == "ceiling" else ""
        out.append(f'<text x="{pad}" y="{cy - 3}" font-size="{name_size}"{style} fill="{c["primary"]}">{_esc(r["name"])}</text>')
        out.append(f'<text x="{pad}" y="{cy + 12}" font-size="{sub_size}" fill="{c["muted"]}">{_esc(r["sub"])}</text>')
        if r.get("caveat"):
            out.append(f'<text x="{pad}" y="{cy + 26}" font-size="{sub_size}" font-style="italic" '
                       f'fill="{c["secondary"]}">{_esc(r["caveat"])}</text>')
        if r["kind"] == "ceiling":
            out.append(f'<rect x="{sx(r["lo"]):.1f}" y="{cy - 9}" width="{max(sx(r["hi"]) - sx(r["lo"]), 2):.1f}" '
                       f'height="18" rx="3" fill="{c["band"]}" fill-opacity="{c["band_opacity"]}"/>')
            out.append(f'<line x1="{sx(r["mean"]):.1f}" y1="{cy - 9}" x2="{sx(r["mean"]):.1f}" y2="{cy + 9}" '
                       f'stroke="{c["band"]}" stroke-width="2" stroke-linecap="round"/>')
        else:
            color = c["model"] if r["kind"] == "model" else c["baseline"]
            if sx(r["hi"]) - sx(r["lo"]) > 1:
                out.append(f'<line x1="{sx(r["lo"]):.1f}" y1="{cy}" x2="{sx(r["hi"]):.1f}" y2="{cy}" stroke="{color}" '
                           f'stroke-width="2" stroke-linecap="round" stroke-opacity="0.55"/>')
            if r.get("caveat"):  # provisional: hollow, so it reads as not yet a settled score
                out.append(f'<circle cx="{sx(r["mean"]):.1f}" cy="{cy}" r="4.5" fill="{c["ring"]}" stroke="{color}" '
                           f'stroke-width="2"/>')
            else:
                out.append(f'<circle cx="{sx(r["mean"]):.1f}" cy="{cy}" r="5" fill="{color}" stroke="{c["ring"]}" '
                           f'stroke-width="2"/>')
        vx = width - pad
        out.append(f'<text x="{vx}" y="{cy - 3}" font-size="{name_size}" font-weight="600" text-anchor="end" '
                   f'style="font-variant-numeric: tabular-nums" fill="{c["primary"]}">{r["value"]}</text>')
        out.append(f'<text x="{vx}" y="{cy + 12}" font-size="{sub_size}" text-anchor="end" '
                   f'fill="{c["muted"]}">{_esc(r["note"])}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def outputs() -> dict[Path, str]:
    """Everything render writes: LEADERBOARD.md and the README plots."""
    entries = load_entries()
    files = {BOARD: render() + "\n"}
    for tier in PLOT_TIERS:
        for interface in INTERFACES:
            if any(m["tier"] == tier and interface_of(m) == interface for m, _, _ in entries):
                for theme in THEMES:
                    files[plot_path(tier, theme, interface)] = plot(tier, entries, theme, interface)
    return files


def installed_version() -> str:
    """The tergite-chipcal version a new entry declares: the installed one, which ran its episodes, or without an
    installed distribution the version of this checkout. The check on a pull request replays the entry under it."""
    try:
        return metadata.version("tergite-chipcal")
    except metadata.PackageNotFoundError:
        found = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M)
        if not found:
            raise SystemExit("cannot tell which tergite-chipcal ran the episodes: pass --chipcal-version") from None
        return found.group(1)


def new(args) -> None:
    """A submission folder from a scripts/evaluate.py results directory."""
    src, out = Path(args.source), Path(args.out)
    version = args.chipcal_version or installed_version()
    rows = [r for f in sorted(src.glob("*.jsonl")) for r in map(json.loads, filter(str.strip, f.read_text().splitlines()))
            if "score" in r]
    if not rows:
        raise SystemExit(f"no episode rows in {src}/*.jsonl")
    tier = rows[0]["tier"]
    levels = sorted({r.get("guidance", "none") for r in rows}) if args.interface == "schedule" else []
    if len(levels) > 1:
        raise SystemExit(f"the episodes in {src} ran at different levels of guidance ({', '.join(levels)}); an entry has one")
    settings = json.loads(args.settings)
    if args.interface == "schedule":
        # What drew the counts and fitted the scores, when every episode recorded the same (run.json, "libraries").
        ran = [(json.loads(path.read_text()) if path.exists() else {}).get("libraries")
               for path in (src / "episodes" / f"{r['tier']}-{r['seed']}-{r['sample']}" / "run.json" for r in rows)]
        if ran[0] and all(libraries == ran[0] for libraries in ran):
            settings.setdefault("libraries", ran[0])
    out.mkdir(parents=True, exist_ok=False)
    meta = {"name": args.name, "kind": args.kind, "track": args.track, "tier": tier, "benchmark": splits.VERSION,
            "chipcal_version": version, "date": out.name[:10], "submitter": args.submitter,
            **({"model": args.model} if args.kind == "model" else {"policy": rows[0]["policy"]}),
            **({"prompt_addendum_sha256": args.prompt_sha256} if args.prompt_sha256 else {}),
            **({"interface": "schedule", "guidance": levels[0]} if args.interface == "schedule" else {}),
            "settings": settings, "notes": args.notes, "link": args.link}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sorted(rows, key=lambda r: (r["seed"], r["sample"]))))
    if args.interface == "schedule":
        import gzip
        from chipcal.schedule.runner import read_requests
        # One episode at a time: the logs of a hundred episodes are gigabytes of JSON. No time and no name in the
        # header, so the same episodes give the same file.
        with open(out / REQUESTS, "wb") as raw, \
                gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=9, mtime=0) as packed:
            for r in sorted(rows, key=lambda r: (r["seed"], r["sample"])):
                turns = read_requests(src / "episodes" / f"{r['tier']}-{r['seed']}-{r['sample']}")
                packed.write((json.dumps({"seed": r["seed"], "sample": r["sample"], "turns": turns},
                                         separators=(",", ":")) + "\n").encode())
        size = (out / REQUESTS).stat().st_size
        if size > REPOSITORY_LOG_BYTES:
            print(f"{REQUESTS} is {size / 1024**2:.0f} MB, too large for the repository: add the run to the dataset "
                  f"(scripts/export_runs.py add), then run: python scripts/leaderboard.py detach {out}")
    elif args.kind == "model":
        lines = []
        for r in sorted(rows, key=lambda r: (r["seed"], r["sample"])):
            transcript = src / "episodes" / f"{r['tier']}-{r['seed']}-{r['sample']}" / "transcript.json"
            actions = [turn["action"] for turn in json.loads(transcript.read_text())["turns"]]
            lines.append(json.dumps({"seed": r["seed"], "sample": r["sample"], "actions": actions}) + "\n")
        (out / "actions.jsonl").write_text("".join(lines))
    print(f"wrote {out} (tergite-chipcal {version}, the release a replay of the entry installs); "
          "check meta.json, then run validate, verify and render")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new")
    n.add_argument("--from", dest="source", required=True, help="a scripts/evaluate.py --out directory")
    n.add_argument("--out", required=True, help="leaderboard/submissions/YYYY-MM-DD-<slug>")
    n.add_argument("--name", required=True)
    n.add_argument("--kind", choices=KINDS, required=True)
    n.add_argument("--model")
    n.add_argument("--track", choices=list(TRACKS), required=True)
    n.add_argument("--interface", choices=INTERFACES, default="json", help="schedule: a code-interface run (requests.jsonl.gz)")
    n.add_argument("--submitter", required=True)
    n.add_argument("--chipcal-version", help="the tergite-chipcal release the episodes ran with, which the check on a "
                   "pull request installs to replay the entry (default: the installed one)")
    n.add_argument("--prompt-sha256", help="sha256 of the --prompt-addendum file (guided track)")
    n.add_argument("--settings", default="{}", help='JSON, e.g. {"temperature": 0.7, "thinking_tokens": 4096}')
    n.add_argument("--notes", default="")
    n.add_argument("--link", default=None)
    sub.add_parser("validate")
    d = sub.add_parser("detach", help="take a code entry's request log out of its folder and leave a pointer")
    d.add_argument("folder", type=Path)
    d.add_argument("--url", help="where the log will be in the dataset of runs (default: the entry's run folder)")
    v = sub.add_parser("verify")
    v.add_argument("folders", nargs="+", type=Path)
    v.add_argument("--chips", type=int, default=2)
    r = sub.add_parser("render")
    r.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.cmd == "new":
        new(args)
    elif args.cmd == "validate":
        problems = {f.name: validate(f) for f in sorted(SUBMISSIONS.iterdir()) if f.is_dir()}
        for name, found in problems.items():
            print(f"{name}: " + ("ok" if not found else "\n  " + "\n  ".join(found)))
        raise SystemExit(1 if any(problems.values()) else 0)
    elif args.cmd == "verify":
        problems = [p for folder in args.folders for p in verify(folder, args.chips)]
        raise SystemExit(1 if problems else 0)
    elif args.cmd == "detach":
        kept = detach(args.folder, args.url)
        print(f"{args.folder / POINTER} written; the log is now {kept}")
    else:
        files = outputs()
        if args.check:
            stale = [p.relative_to(ROOT).as_posix() for p, text in files.items() if not p.exists() or p.read_text() != text]
            if stale:
                raise SystemExit(f"{', '.join(stale)} out of date: run python scripts/leaderboard.py render")
            print("LEADERBOARD.md and the plots are up to date")
        else:
            for path, text in files.items():
                path.write_text(text)
                print(f"wrote {path}")


if __name__ == "__main__":
    main()
