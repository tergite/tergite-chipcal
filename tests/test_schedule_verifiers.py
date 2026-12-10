"""The code interface in the verifiers environment: the same episode loop, reward and metrics, plus the protocol's
counters. The environment is driven here with a scripted seat in place of the framework's agent, so no model
server and nothing of the framework's own runtime is involved. Skipped where verifiers is not installed; the tests
that run code are also skipped where there is no sandbox."""
import asyncio
import contextlib
import importlib.util
import sys
import time
import types
from pathlib import Path

import pytest

if importlib.util.find_spec("verifiers") is None:
    pytest.skip("verifiers not installed", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).parents[1] / "environments" / "tergite_chipcal_env"))
import tergite_chipcal_env as hub                                                # noqa: E402

from chipcal.envs.chain_agent_env import default_chain_window_system_prompt    # noqa: E402
from chipcal.schedule import runner                                             # noqa: E402
from chipcal.schedule import sandbox as sandboxmod                              # noqa: E402
from chipcal.schedule.prompt import system_prompt                               # noqa: E402

from schedule_sandboxes import guided                                           # noqa: E402
from test_schedule_run import LIMITS, Scripted, block, calibration_replies      # noqa: E402

SEED = 3_000_000
COUNTERS = ("protocol_requests", "rejected_requests", "sandbox_failures")


def tasks(**options):
    return list(hub.ChipcalTaskset(hub.ChipcalTasksetConfig(id="tergite_chipcal_env", n_chips=2, **options)).load())


class Seat:
    """The agent seat: answers each turn with the next canned reply, then ends the conversation."""

    def __init__(self, replies, wait_at=None):
        self.replies, self.wait_at, self.seen = list(replies), wait_at, []
        self.trace = types.SimpleNamespace(state=hub.ChipcalState())
        self.waiting = asyncio.Event()

    @contextlib.asynccontextmanager
    async def interaction(self, task):
        yield self

    async def turn(self, message):
        self.seen.append(message)
        if len(self.seen) - 1 == self.wait_at:
            self.waiting.set()
            await asyncio.Event().wait()                        # a model call that never comes back
        if len(self.seen) > len(self.replies):
            return types.SimpleNamespace(terminated=True, last_reply="")
        return types.SimpleNamespace(terminated=False, last_reply=self.replies[len(self.seen) - 1])


def play(task, seat):
    env = object.__new__(hub.ChipcalEnv)
    asyncio.run(env.run(task, types.SimpleNamespace(agent=seat)))
    return seat.trace.state


@pytest.fixture
def boxes(monkeypatch):
    """Every sandbox the environment makes, so a test can see that none is left alive."""
    made = []

    class Recorded(sandboxmod.Sandbox):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)
    monkeypatch.setattr(sandboxmod, "Sandbox", Recorded)
    return made


def alive(box):
    return box._interpreter is not None


# ------------------------------------------------------------------ the tasks
def test_the_json_interface_tasks_are_as_before():
    first = tasks()[0]
    assert first.data.interface is None and first.data.sandbox is None and first.data.guidance is None
    assert not {"interface", "guidance"} & set(first.data.model_dump(exclude_none=True))
    assert first.data.system_prompt.startswith(default_chain_window_system_prompt(discovery=True))
    assert "Action grammar" in first.data.system_prompt and "lab.run(" not in first.data.system_prompt


def test_the_code_interface_tasks_carry_the_code_prompt():
    made = tasks(interface="schedule", sandbox="docker")
    assert [task.data.seed for task in made] == [task.data.seed for task in tasks()]
    assert all(task.data.interface == "schedule" and task.data.sandbox == "docker" and task.data.prompt is None for task in made)
    assert made[0].data.system_prompt == system_prompt(max_turns=150, guidance="full") and made[0].data.guidance == "full"
    assert tasks(interface="schedule", max_turns=40)[0].data.system_prompt == system_prompt(max_turns=40)
    bare = tasks(interface="schedule", guidance="none")[0]
    assert bare.data.guidance == "none" and bare.data.system_prompt == system_prompt(max_turns=150, guidance="none")
    with pytest.raises(ValueError, match="guidance is one of"):
        tasks(interface="schedule", guidance="some")
    with pytest.raises(ValueError, match="2q1c only"):
        tasks(interface="schedule", tier="3q2c")
    with pytest.raises(ValueError, match="unknown interface"):
        tasks(interface="quantify")


def test_the_counters_are_metrics_of_the_code_interface_only():
    task = tasks()[0]
    state = hub.ChipcalState()
    assert asyncio.run(task.protocol(types.SimpleNamespace(state=state))) == {}
    state.protocol = {name: 2.0 for name in COUNTERS}
    assert asyncio.run(task.protocol(types.SimpleNamespace(state=state))) == {name: 2.0 for name in COUNTERS}


# ------------------------------------------------------------------ episodes
def test_an_episode_gives_the_reward_and_metrics_of_the_same_episode_run_directly(boxes, tmp_path):
    """The same replies through the environment and through ``chipcal.schedule.runner``: one episode, one score."""
    guided()
    replies = calibration_replies()
    task = tasks(interface="schedule")[0]
    assert task.data.seed == SEED
    seat = Seat(replies)
    state = play(task, seat)
    assert len(boxes) == 1 and not alive(boxes[0])
    direct = runner.run("2q1c", SEED, tmp_path / "direct", client=Scripted(replies), sandbox=guided(), limits=LIMITS)
    score = direct["score"]
    assert state.score == score["score"] > 0 and state.min_true_fidelity == score["min_true_fidelity"]
    assert state.success == score["success"] and state.discovery_fraction == 1.0
    assert state.n_turns == score["n_turns"] == 9 and state.n_invalid == 0 and state.n_unparseable == 0
    assert state.lab_time_s == score["lab_time_s"] and state.certified_min_f_lcb == score["achieved_min_f_lcb"]
    assert state.protocol == {"protocol_requests": float(score["n_protocol_requests"]), "rejected_requests": 0.0,
                              "sandbox_failures": 0.0}
    # The seat saw what the model saw there: the first message, then each observation but the last.
    assert seat.seen == [direct["first_message"]] + [turn["observation"] for turn in direct["turns"][:-1]]


def test_a_seat_that_ends_first_is_scored_as_the_chip_stands(boxes):
    guided()
    task = tasks(interface="schedule")[0]
    state = play(task, Seat([block("print(lab.qubits)"), "no code in this one", block("lab.commit('c0', 'nothing', 1.0)")]))
    assert state.score == 0.0 and not state.success
    assert state.n_turns == 4                                    # three replies and the stop that closes the episode
    assert state.n_unparseable == 1 and state.n_invalid == 1
    assert state.protocol == {"protocol_requests": 2.0, "rejected_requests": 1.0, "sandbox_failures": 0.0}
    assert len(boxes) == 1 and not alive(boxes[0])


def test_a_crash_of_the_code_is_counted_and_the_episode_goes_on(boxes):
    guided()
    task = tasks(interface="schedule")[0]
    seat = Seat([block("import os\nos._exit(3)"), block("print('still here')"), block("lab.stop()")])
    state = play(task, seat)
    assert state.n_turns == 3 and state.protocol["sandbox_failures"] == 1.0 and state.score == 0.0
    assert "restarted" in seat.seen[1] and "still here" in seat.seen[2]
    assert len(boxes) == 1 and not alive(boxes[0])


def test_an_episode_that_fails_or_is_cancelled_leaves_no_sandbox(boxes):
    guided()
    task = tasks(interface="schedule")[0]

    class Broken(Seat):
        async def turn(self, message):
            if self.seen:
                raise ConnectionError("the model server went away")
            return await super().turn(message)
    with pytest.raises(ConnectionError):
        play(task, Broken([block("x = 1")]))
    assert len(boxes) == 1 and not alive(boxes[0])

    async def cancelled():
        seat = Seat([block("x = 1")], wait_at=1)
        env = object.__new__(hub.ChipcalEnv)
        running = asyncio.ensure_future(env.run(task, types.SimpleNamespace(agent=seat)))
        await seat.waiting.wait()
        assert alive(boxes[1])
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running
        deadline = time.monotonic() + 30
        while alive(boxes[1]) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
    asyncio.run(cancelled())
    assert len(boxes) == 2 and not alive(boxes[1])


def test_episodes_in_parallel_each_have_their_own_sandbox(boxes):
    guided()
    first, second = tasks(interface="schedule")
    replies = [block("mine = lab.state()['design_frequencies_hz']['q0']['f01']\nprint(mine)"),
               block("print('other' in dir(), mine)"), block("lab.stop()")]

    async def both():
        env = object.__new__(hub.ChipcalEnv)
        seats = [Seat(replies), Seat([replies[0], block("other = 1\nprint(mine)"), replies[2]])]
        await asyncio.gather(*(env.run(task, types.SimpleNamespace(agent=seat)) for task, seat in zip((first, second), seats)))
        return seats
    seats = asyncio.run(both())
    assert "False" in seats[0].seen[2]                           # the other episode's variable is not here
    assert seats[0].seen[1].splitlines()[0] != seats[1].seen[1].splitlines()[0]          # two chips
    assert len(boxes) == 2 and not any(alive(box) for box in boxes)
