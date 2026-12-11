# tergite-chipcal-env

Calibrate a simulated superconducting-qubit chip, from first light to CZ gates, as a multi-turn verifiers
environment. See the [tergite-chipcal repository](https://github.com/tergite/tergite-chipcal) for the task, the
score and the [leaderboard](https://github.com/tergite/tergite-chipcal/blob/main/LEADERBOARD.md).

The model can work on a chip in two ways. The chips, the lab-time budget, the final benchmark and the reward are
the same in both.

| Interface | A reply of the model holds | The environment answers with |
|---|---|---|
| `json` (default) | one JSON action: a calibration measurement from a fixed list, with its settings | the analysed result as text, and a plot |
| `schedule`, the code interface (new) | Python code that builds the pulse schedules itself with [qblox-scheduler](https://pypi.org/project/qblox-scheduler/) | what the code printed; the lab returns raw I/Q values, with no fit and no plot |

```bash
prime env install tergite/tergite-chipcal-env
vf-eval tergite-chipcal-env -m <model> --env.taskset.tier 2q1c --env.taskset.n-chips 30
vf-eval tergite-chipcal-env -m <model> --env.taskset.interface schedule --env.taskset.n-chips 10
```

verifiers 0.5 names the command `vf-run`; the options are the same.

| Taskset option | Default | Meaning |
|---|---|---|
| `tier` | `2q1c` | `2q1c`, `3q2c` or `5q4c`, or a procedural tier such as `8q-hard` |
| `split` | `test` | `train`, `validation` or `test` (the frozen benchmark: every chip certified calibratable) |
| `n_chips` | 100 | chips per eval |
| `first_seed` | split start | first chip seed |
| `visual` | true | attach a plot of each measurement (needs a vision-language model); JSON interface only |
| `max_turns` | tier cap | override the turn cap |
| `interface` | `json` | `json`: one JSON node action per reply. `schedule`: the code interface (below), tier `2q1c` only |
| `sandbox` | first that works | code interface: `bubblewrap` or `docker` |
| `guidance` | `full` | code interface: `full` gives the model reference material to read, `none` is the bare interface |

**Reward:** `chip_score` = the minimum over couplers of the fidelity from a final interleaved randomized
benchmark of each final committed gate. A benchmark that is not identifiable counts 0.25; an incomplete gate
counts 0.

**Metrics:** `normalized_score` (score / ceiling), `min_true_fidelity`, `success`, `discovery_fraction`, `invalid_action_rate`,
`parse_failure_rate`, `lab_time_h`.

**Turn cap:** set the agent seat's `max_turns` at least as high as the tier's turn cap. A lower value ends the
conversation early; the chip is then scored as it stands.

## The code interface

On the JSON interface the model picks a measurement from a list and reads the analysed result. On the code
interface it does what a person in the lab does: it writes the pulse schedule, runs it, and works out from the
raw numbers what the chip did. The task is the same: find the six frequencies of the two qubits, then find and
commit a CZ gate on the coupler between them.

### One reply

Each reply holds one fenced `python` block. It runs in a Python interpreter that stays alive for the whole
episode, so variables and functions carry over. The interpreter already holds `device` (a qblox-scheduler
`QuantumDevice` of the chip), `lab`, and numpy as `np`. This reply scans the readout resonator of one qubit:

```python
from qblox_scheduler import DType, IdlePulse, Measure, Schedule, SetClockFrequency, linspace

qubit = "q0"
design = device.get_element(qubit).clock_freqs.readout
lab.set_lo(f"readout:{qubit}", design)

schedule = Schedule("resonator scan", repetitions=512)
with schedule.loop(linspace(design - 200e6, design + 200e6, 401, dtype=DType.FREQUENCY)) as frequency:
    schedule.add(IdlePulse(18e-6))
    schedule.add(SetClockFrequency(clock=f"{qubit}.ro", frequency=frequency))
    schedule.add(Measure(qubit, coords={"frequency": frequency}))

data = lab.run(schedule, "discovery")[qubit]
signal = np.abs(data.values)
print("deepest point at", data["frequency"].values[signal.argmin()], "Hz")
```

The environment's answer is what the code printed and one status line:

```
deepest point at 6600000000.0 Hz
[lab] reply 1 of 150 | requests 1 of 600 | lab time 9.1 s used, 28790.9 s left
```

`lab.run` compiles the schedule with the real Qblox compiler for a dummy Cluster. The environment simulates what
the compiled program says and returns the dataset that qblox-scheduler itself would return. The calls of `lab`:

| Call | What it does |
|---|---|
| `lab.run(schedule, experiment)` | runs a schedule and returns integrated I/Q values; costs simulated lab time |
| `lab.set_lo(output, hz)` | moves the local oscillator of one line |
| `lab.commit_frequency(qubit, transition, hz)` | records a readout, 0-1 or 1-2 frequency the model found |
| `lab.commit(coupler, param, value)` | records the coupler's bias current, the CZ pulse (frequency, amplitude, duration) and the two phase corrections |
| `lab.benchmark(coupler)` | the environment's own randomized benchmark of the committed gate, as a measurement for the model |
| `lab.state()`, `lab.stop()` | the public state; the end of the episode |

Only committed values are scored. A reply without code, a syntax error or an exception costs that reply and
nothing else; the error text goes back to the model.

### Guidance: `full` or `none`

`--env.taskset.guidance full` (the default) puts reading material into the sandbox and tells the model where it
is: seven worked examples written for this lab, the documentation of the installed qblox-scheduler, and the public
source of [tergite-autocalibration](https://github.com/tergite/tergite-autocalibration), a calibration suite for
this kind of chip that is written for an older software stack. The model reads it from its code
(`ref.grep(...)`, `ref.read(...)`), which costs replies and no lab time. The system prompt adds two worked examples
and a list of common mistakes. Nothing in the guidance is about a particular chip.

`--env.taskset.guidance none` is the bare interface: the task, the instruments, the API and the limits. Scores at
the two levels are not comparable, and a result must say which level it used.

### Where the code runs

The code runs in a sandbox on the machine that runs the environment, one sandbox per episode. The sandbox has no
network and does not have chipcal, so the code cannot read the chip's hidden parameters. That machine needs
bubblewrap or docker, and the client's Python environment:

```bash
python -m chipcal.schedule.sandbox setup          # for bubblewrap: the client's environment and the reference material
docker build -t chipcal-client:2 "$(python -c 'from chipcal.schedule.sandbox import CLIENT_DIR; print(CLIENT_DIR)')"   # for docker
python -m chipcal.schedule.sandbox check          # says which one will be used, and whether it has the reference material
```

Both commands download the pinned packages (qblox-scheduler 1.1.1, qblox-instruments 1.1.1) and the reference
material from their public sources, so they need the network once.

No hosted sandbox is supported: the code must run with no network and without chipcal, which this environment can
only arrange where it starts the sandbox itself.

Two things to set on the model's side:

- **Room in each reply.** A reply holds the model's reasoning and up to 20 000 characters of code. The run
  below allowed 4096 tokens of reasoning and 6144 tokens of code.
- **A long context.** The conversation holds every reply and every answer, and an episode has up to 150 replies.
  In the run below the conversation of the median episode reached 406 000 characters, about 168 000 tokens for that
  model, and the longest 618 000 characters, about 256 000 tokens. `vf-eval` sends the whole conversation with every
  reply, so the model's context must hold it. `scripts/evaluate.py` of the repository shows older turns in a clipped
  form once the conversation passes 200 000 characters; with it the largest prompt of the run was 132 624 tokens.

### Metrics and results

`parse_failure_rate` counts the replies that held no code. Three more metrics are recorded per episode:
`protocol_requests` (requests the code sent to the lab), `rejected_requests` (requests the lab refused, with the
reason) and `sandbox_failures`.

One model has run on this interface so far, with `scripts/evaluate.py` of the repository: Qwen4-35B-A3B (FP8 weights,
text only, thinking on) at guidance `full`, one episode on each of the 100 frozen chips.

| Policy (2q1c, code interface) | Guidance | Chips × samples | Calibrated (every final F ≥ 0.95), 95 % CI | Min final-RB F, mean (95 % CI) | Code failed / reply | No code / reply |
|---|---|---|---|---|---|---|
| [Qwen4-35B-A3B (FP8)](https://github.com/tergite/tergite-chipcal/blob/main/leaderboard/submissions/2026-12-10-qwen4-35b-a3b-code) | full | 100 × 1 | **8 / 100** (4–15 %) | 0.472 (0.409–0.534) | 0.297 | 0.086 |

It found the qubits on 87 of 100 chips (all six committed frequencies within 1 MHz) and a gate at the bar on 8. 56
chips end with a committed gate that depolarises fully (score 0.25) and 6 without a complete gate (score 0), each
after it had held one. The median episode has 143 replies; 62 % of all replies ran without an error. Every reply, the
code and the lab's answers are in the
[runs dataset](https://huggingface.co/datasets/tergite/tergite-chipcal-runs/tree/main/2q1c/2026-12-10-qwen4-35b-a3b-code).

Results of the code interface have a board of their own in the
[leaderboard](https://github.com/tergite/tergite-chipcal/blob/main/LEADERBOARD.md): the chips and the score are
those of the JSON interface, the task is not, so the two are not ranked together. Every published run is in the
[runs dataset](https://huggingface.co/datasets/tergite/tergite-chipcal-runs) with each reply of the model, the code
that ran, what the lab answered and the measured values.

### What it is not

- **Not real hardware.** The compiled program goes to a simulator. Single-qubit gates are ideal, and each coupler
  is simulated with its two qubits only.
- **Not tool calling.** The code is text in the reply, as the JSON action is.
- **Not every tier.** The code interface runs on `2q1c`: two qubits and one coupler.

The full description, with the limits and what the simulator refuses, is
[docs/schedule-protocol.md](https://github.com/tergite/tergite-chipcal/blob/main/docs/schedule-protocol.md).

## Related work

This environment was inspired by NVIDIA's work on AI for quantum calibration: the QCalEval benchmark
(S. Cao et al., "QCalEval: Benchmarking Vision-Language Models for Quantum Calibration Plot Understanding",
[arXiv:2604.25884](https://arxiv.org/abs/2604.25884), 2026; [dataset](https://huggingface.co/datasets/nvidia/QCalEval))
and the NVIDIA Ising Calibration models
([Ising Calibration 1.5](https://huggingface.co/nvidia/Ising-Calibration-1.5-31B-BF16)). QCalEval asks a model to
interpret a single calibration plot; tergite-chipcal asks it to run the whole calibration of a chip, choosing each
measurement and acting on what it sees. No code, data or prompts from QCalEval or the Ising Calibration models are
used here.

## Development

Tergite is developed by a core group of collaborators. [Chalmers Next Labs AB (CNL)](https://chalmersnextlabs.se/) takes on the
role of managing and maintaining this project.

We are grateful for the collaboration of:

- [Chalmers Next Labs AB](https://chalmersnextlabs.se/) – WACQT Quantum Technology Testbed
- Chalmers University of Technology, MC2 –
  [Quantum Technology Laboratory (QTL)](https://www.chalmers.se/en/departments/mc2/research/quantum-technology/)
- Chalmers University of Technology, MC2 – [Applied Quantum Physics Laboratory (AQP)](https://github.com/aqp-mc2-chalmers)

## License

Apache-2.0.

Model and product names (such as NVIDIA Ising Calibration, Gemma and Qwen) belong to their respective owners. They
are used only to identify the work and the models referred to; no affiliation or endorsement is implied.
