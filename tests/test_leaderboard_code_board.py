"""Entries of the code interface have a board and a chart of their own; the other entries' board does not change."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import leaderboard  # noqa: E402

from chipcal import splits  # noqa: E402

TIER = "2q1c"


def entry(name, guidance, chips, calibrated, date="2026-12-10"):
    """A code-interface entry on the first ``chips`` frozen chips, the first ``calibrated`` of them calibrated."""
    seeds = [c["seed"] for c in splits.benchmark(TIER)][:chips]
    rows = [{"tier": TIER, "seed": seed, "sample": 0, "policy": "model", "interface": "schedule", "guidance": guidance,
             "score": 0.97 if i < calibrated else 0.25, "success": i < calibrated, "n_turns": 100, "n_invalid_actions": 3,
             "parse_failures": 2, "code_errors": 20,
             "final_rb_fidelity_per_coupler": {"c0": 0.97 if i < calibrated else 0.25}} for i, seed in enumerate(seeds)]
    meta = {"name": name, "kind": "model", "model": "org/model", "track": "raw", "tier": TIER, "benchmark": "v0.2",
            "chipcal_version": "0.3.0", "date": date, "submitter": "a test", "interface": "schedule", "guidance": guidance}
    return meta, leaderboard.summary(meta, rows), f"leaderboard/submissions/{date}-{name.lower().replace(' ', '-')}"


@pytest.fixture
def boards(monkeypatch):
    """(the board without code entries, the board with three of them, the entries of the second)."""
    existing = [e for e in leaderboard.load_entries() if leaderboard.interface_of(e[0]) == "json"]
    monkeypatch.setattr(leaderboard, "load_entries", lambda: existing)
    before = leaderboard.render()
    added = existing + [entry("Low full", "full", 100, 20), entry("High none", "none", 100, 30),
                        entry("Partial full", "full", 10, 9)]
    monkeypatch.setattr(leaderboard, "load_entries", lambda: added)
    return before, leaderboard.render(), added


def section(board: str, heading: str) -> str:
    start = board.index(heading)
    end = board.find("\n## ", start + 1)
    return board[start:end if end != -1 else board.index("Ranked by calibration rate")]


def test_code_entries_are_ranked_among_themselves_and_nowhere_else(boards):
    before, after, _ = boards
    code = section(after, f"## {TIER}, code interface")
    # Taking the code board out gives back the board as it was: no other line changed.
    assert after.replace(code, "") == before
    lines = [line for line in code.splitlines() if line.startswith("| ")]
    ranked = [line for line in lines if line.startswith(("| 1 |", "| 2 |"))]
    assert [line.split("|")[2].strip().split("]")[0] for line in ranked] == ["[High none", "[Low full"]
    assert [line.split("|")[3].strip() for line in ranked] == ["none", "full"]
    assert "**30 / 100**" in ranked[0] and "**20 / 100**" in ranked[1]
    # Failed code, replies without code and refused requests, each per reply.
    assert "| 0.200 | 0.020 | 0.030 | schedules, replayable |" in ranked[0]
    partial = code[code.index("Partial entries"):]
    assert "| – | [Partial full]" in partial and "10 × 1" in partial and "**9 / 10**" in partial
    assert "Physics ceiling" in code and "docs/schedule-protocol.md" in code
    assert "Low full" not in section(after, f"## {TIER} (") and "High none" not in section(after, f"## {TIER} (")


def test_a_row_without_the_failed_code_count_shows_a_dash(monkeypatch):
    meta, summary, path = entry("Older rows", "full", 100, 5)
    assert leaderboard.summary(meta, [{"tier": TIER, "seed": splits.benchmark(TIER)[0]["seed"], "sample": 0, "score": 0.25,
                                       "success": False, "n_turns": 10, "n_invalid_actions": 0}])["code_errors"] is None
    board = "\n".join(leaderboard.code_board(TIER, [(meta, {**summary, "code_errors": None}, path)]))
    assert "| – | 0.020 | 0.030 | schedules, replayable |" in board
    assert leaderboard.code_board(TIER, []) == []


def test_each_interface_has_its_chart(boards, monkeypatch):
    _, _, added = boards
    existing = [e for e in added if leaderboard.interface_of(e[0]) == "json"]
    for theme in leaderboard.THEMES:
        # The chart of the other entries is the one it was.
        assert leaderboard.plot(TIER, added, theme) == leaderboard.plot(TIER, existing, theme)
        code = leaderboard.plot(TIER, added, theme, "schedule")
        assert code.startswith("<svg") and code.rstrip().endswith("</svg>") and "nan" not in code.lower()
        assert "code interface" in code and all(name in code for name in ("Low full", "High none", "Partial full"))
        assert "full guidance" in code and "none guidance" in code and "10 of 100 chips, partial" in code
        assert "code baseline" not in code and not any(meta["name"] in code for meta, _, _ in existing)
    files = leaderboard.outputs()
    names = {path.name for path in files}
    assert {f"leaderboard-{TIER}-code-light.svg", f"leaderboard-{TIER}-code-dark.svg", f"leaderboard-{TIER}-light.svg"} <= names
    monkeypatch.setattr(leaderboard, "load_entries", lambda: existing)
    assert not any("-code-" in path.name for path in leaderboard.outputs())
