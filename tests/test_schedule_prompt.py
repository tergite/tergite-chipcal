"""What the model is told on the code interface: the instruments, the pinned API and the limits, and at guidance
"full" also where the reference material is, two worked examples and common mistakes."""
import inspect
import json

import pytest

from chipcal.envs.chain_agent_env import default_chain_window_system_prompt
from chipcal.schedule import events as ev
from chipcal.schedule.prompt import EXAMPLES, first_message, system_prompt
from chipcal.schedule.sandbox import CLIENT_DIR, GUIDANCE, REFERENCE_HOME, Limits, reference_pins

from schedule_episodes import session
from test_env import assert_no_hidden_values

SEED = 3_000_000


def test_the_bare_prompt_has_no_strategy_playbook():
    """Without guidance the track stays raw: the prompt describes the instruments and the pinned API, not how to
    calibrate, and names no reference material."""
    prompt = system_prompt(guidance="none").lower()
    for phrase in ("playbook", "invariant", "abs(f01(target)-f12(control))", "earliest", "hypothesis", "measure_template",
                   "commit_candidate", "strategy", "recipe", "you should", "start by", "first find", "chevron", "ramsey",
                   "cz_parametrization", "cz_calibration", "cz_local_phases", "qubit_t1", "readout_calibration",
                   "coupler_dc_spectroscopy", "avoided crossing", "|11>", "|02>", "|20>", "conditional phase", "swap",
                   "tergite"):
        assert phrase not in prompt, phrase
    for absent in (REFERENCE_HOME, "ref.grep", "reference material", "worked example", "common mistakes", "example"):
        assert absent not in prompt, absent
    for required in ("minimum over couplers", "final interleaved randomized benchmark", "qblox-scheduler 1.1.1",
                     "qblox-instruments 1.1.1", "from qblox_scheduler import", "lab.run(", "lab.commit(", "lab.stop()",
                     "```python"):
        assert required in prompt, required
    # The task statement is the JSON interface's, word for word where the two interfaces agree.
    shared = ("The environment then runs one final interleaved randomized benchmark of every coupler's final committed "
              "gate at the final bias currents, and the score is the MINIMUM over couplers of those fitted fidelities.")
    for level in GUIDANCE:
        assert shared in system_prompt(guidance=level)
    assert shared in default_chain_window_system_prompt(native_thinking=True, discovery=True)


def test_full_guidance_adds_to_the_bare_prompt_and_changes_none_of_it():
    """The guidance sections are an insertion: every line of the bare prompt is in the full one, in order."""
    assert inspect.signature(system_prompt).parameters["guidance"].default == "full"
    bare, full = system_prompt(guidance="none").splitlines(), system_prompt(guidance="full").splitlines()
    rest = iter(full)
    assert all(line in rest for line in bare) and len(full) > len(bare)
    with pytest.raises(ValueError, match="guidance is one of"):
        system_prompt(guidance="some")


def test_full_guidance_says_what_the_reference_material_is_and_is_not():
    prompt = system_prompt(guidance="full")
    material = reference_pins()
    for text in (f"read-only files under {REFERENCE_HOME}", "Nothing in them is about this chip",
                 f"qblox-scheduler {material['qblox-scheduler']['version']}",
                 f"tergite-autocalibration {material['tergite-autocalibration']['version']}",
                 "OLDER software stack (quantify-scheduler 0.21, qblox-instruments 0.14",
                 "it cannot be imported or run here", "its numbers belong to other chips",
                 "tergite-autocalibration/READ_FIRST.md", "ref.grep(", "ref.read(", "ref.ls(", "ref.find(", "ref.text(",
                 "COMMON MISTAKES"):
        assert text in prompt, text
    # The worked examples are the files of the sandbox, word for word.
    for name in EXAMPLES:
        source = (CLIENT_DIR / "reference" / "examples" / name).read_text()
        assert f"--- {REFERENCE_HOME}/examples/{name} ---\n{source}" in prompt, name


def test_the_guidance_is_about_the_software_and_the_method_not_about_a_chip():
    """No session and no chip goes into the prompt, so it cannot hold a hidden value; and it has no number that
    is not a public limit of the interface: the mistakes it lists are stated with the limits of the bare prompt."""
    assert set(inspect.signature(system_prompt).parameters) == {"max_turns", "limits", "code_chars", "guidance"}
    full = system_prompt(guidance="full")
    mistakes = full[full.index("COMMON MISTAKES"):full.index("Units: SI base units")]
    for text in ("270 s of lab time", "More than 32 lab requests in one reply", "8 to 2000 ns in steps of 4 ns",
                 "a discovery point needs 20 us", "at most 2 MHz"):
        assert text in mistakes, text


def test_the_prompt_states_the_limits_the_code_meets():
    limits = Limits(cpu_s=33, wall_s=77, memory_bytes=3 << 30, output_chars=1234)
    for level in GUIDANCE:
        prompt = system_prompt(max_turns=40, limits=limits, code_chars=999, guidance=level)
        for text in ("at most 40 replies", "33 s of CPU time", "77 s of wall time", "3 GiB", "at most 1234 characters",
                     "at most 999 characters", "at most 32 lab requests (160 in the episode)",
                     f"at most {ev.CAPS.shot_bins} values per request come back shot by shot"):
            assert text in prompt, text
    assert "every reply is one of your 40" in system_prompt(max_turns=40, guidance="full")


def test_the_first_message_is_the_public_state():
    current = session("2q1c", SEED)
    text = first_message(current.state())
    assert_no_hidden_values(text, current.chain_env.chain)
    shown = json.loads(text[text.index("{"):text.rindex("}") + 1])
    assert shown["design_frequencies_hz"] == current.state()["design_frequencies_hz"]
    assert shown["committed_frequencies_hz"] == {"q0": {}, "q1": {}} and "seed" not in text.lower()
