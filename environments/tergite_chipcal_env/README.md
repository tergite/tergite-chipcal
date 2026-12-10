# tergite-chipcal-env

Calibrate a simulated superconducting-qubit chip, from first light to CZ gates, as a multi-turn verifiers
environment. See the [tergite-chipcal repository](https://github.com/tergite/tergite-chipcal) for the task, the action
grammar, the score and the [leaderboard](https://github.com/tergite/tergite-chipcal/blob/main/LEADERBOARD.md).

| Taskset option | Default | Meaning |
|---|---|---|
| `tier` | `2q1c` | `2q1c`, `3q2c` or `5q4c`, or a procedural tier such as `8q-hard` |
| `split` | `test` | `train`, `validation` or `test` (the frozen benchmark: every chip certified calibratable) |
| `n_chips` | 100 | chips per eval |
| `first_seed` | split start | first chip seed |
| `visual` | true | attach a plot of each measurement (needs a vision-language model) |
| `max_turns` | tier cap | override the turn cap |
| `interface` | `json` | `json`: one JSON node action per reply. `schedule`: the code interface (below) |
| `sandbox` | first that works | code interface: `bubblewrap` or `docker` |

**Reward:** `chip_score` = the minimum over couplers of the fidelity from a final interleaved randomized
benchmark of each final committed gate. A benchmark that is not identifiable counts 0.25; an incomplete gate
counts 0.

**Metrics:** `normalized_score` (score / ceiling), `min_true_fidelity`, `success`, `discovery_fraction`, `invalid_action_rate`,
`parse_failure_rate`, `lab_time_h`.

**Turn cap:** set the agent seat's `max_turns` at least as high as the tier's turn cap. A lower value ends the
conversation early; the chip is then scored as it stands.

## The code interface

With `--env.taskset.interface schedule` (tier 2q1c) each reply of the model holds one fenced `python` block that
builds qblox-scheduler schedules (version 1.x, the successor of quantify-scheduler). The environment runs the code
in a sandbox, simulates the compiled schedules and replies with what the code printed and one status line. The chips, the lab-time budget, the final benchmark,
the reward and the metrics are the same; `parse_failure_rate` counts the replies that held no code. Three more
metrics are recorded: `protocol_requests`, `rejected_requests` and `sandbox_failures` (counts per episode).

The sandbox runs on the machine that runs the environment, one per episode. That machine needs bubblewrap or
docker and the client's Python environment:

```bash
python -m chipcal.schedule.sandbox setup          # for bubblewrap: the client's environment and the reference material
docker build -t chipcal-client:2 "$(python -c 'from chipcal.schedule.sandbox import CLIENT_DIR; print(CLIENT_DIR)')"   # for docker
python -m chipcal.schedule.sandbox check          # says which one will be used, and whether it has the reference material
```

`--env.taskset.guidance` is `full` (the default) or `none`. At `full` the sandbox holds reference material for the
model to read (worked examples, the scheduler's documentation, the public source of the tergite-autocalibration
calibration suite) and the system prompt adds where it is, two worked examples and common mistakes; `none` is the
bare interface. Both commands above download that material from its pinned public sources, so they need the
network; the sandbox itself has none. Scores at the two levels are not comparable.

No hosted sandbox is supported: the model's code must run with no network and without chipcal, which this
environment can only arrange where it starts the sandbox itself. See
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
