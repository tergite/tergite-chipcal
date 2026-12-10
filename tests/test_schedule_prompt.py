"""What the model is told on the code interface: the instruments, the pinned API and the limits, and nothing else."""
import json

from chipcal.envs.chain_agent_env import default_chain_window_system_prompt
from chipcal.schedule import events as ev
from chipcal.schedule.prompt import first_message, system_prompt
from chipcal.schedule.sandbox import Limits

from schedule_episodes import session
from test_env import assert_no_hidden_values

SEED = 3_000_000


def test_the_code_prompt_has_no_strategy_playbook():
    """The raw track stays raw: the prompt describes the instruments and the pinned API, not how to calibrate."""
    prompt = system_prompt().lower()
    for phrase in ("playbook", "invariant", "abs(f01(target)-f12(control))", "earliest", "hypothesis", "measure_template",
                   "commit_candidate", "strategy", "recipe", "you should", "start by", "first find", "chevron", "ramsey",
                   "cz_parametrization", "cz_calibration", "cz_local_phases", "qubit_t1", "readout_calibration",
                   "coupler_dc_spectroscopy", "avoided crossing", "|11>", "|02>", "|20>", "conditional phase", "swap",
                   "tergite"):
        assert phrase not in prompt, phrase
    for required in ("minimum over couplers", "final interleaved randomized benchmark", "quantify-scheduler 0.21.2",
                     "qblox-instruments 0.14.2", "lab.run(", "lab.commit(", "lab.stop()", "```python"):
        assert required in prompt, required
    # The task statement is the JSON interface's, word for word where the two interfaces agree.
    shared = ("The environment then runs one final interleaved randomized benchmark of every coupler's final committed "
              "gate at the final bias currents, and the score is the MINIMUM over couplers of those fitted fidelities.")
    assert shared in system_prompt() and shared in default_chain_window_system_prompt(native_thinking=True, discovery=True)


def test_the_prompt_states_the_limits_the_code_meets():
    limits = Limits(cpu_s=33, wall_s=77, memory_bytes=3 << 30, output_chars=1234)
    prompt = system_prompt(max_turns=40, limits=limits, code_chars=999)
    for text in ("at most 40 replies", "33 s of CPU time", "77 s of wall time", "3 GiB", "at most 1234 characters",
                 "at most 999 characters", "at most 32 lab requests (160 in the episode)",
                 f"at most {ev.CAPS.shot_bins} values per request come back shot by shot"):
        assert text in prompt, text


def test_the_first_message_is_the_public_state():
    current = session("2q1c", SEED)
    text = first_message(current.state())
    assert_no_hidden_values(text, current.chain_env.chain)
    shown = json.loads(text[text.index("{"):text.rindex("}") + 1])
    assert shown["design_frequencies_hz"] == current.state()["design_frequencies_hz"]
    assert shown["committed_frequencies_hz"] == {"q0": {}, "q1": {}} and "seed" not in text.lower()
