# The code interface (schedule protocol)

The benchmark's interface is one JSON node action per turn ([README](../README.md#the-task)). The code interface
is a second way to work on the same chips: the agent writes Python that builds
[qblox-scheduler](https://pypi.org/project/qblox-scheduler/) schedules (the successor of quantify-scheduler), the
real Qblox compiler turns each schedule into a program for a dummy Cluster, and the environment simulates what that
program says.

- The chips, the lab-time budget, the commits, the final benchmark and the score are the ones of the JSON
  interface. Only the way a measurement is asked for changes.
- It runs on tier **2q1c** only.
- It is a separate track. The JSON interface, its leaderboard entries and their verification are unchanged.

> **Status: experimental.** The board of this track has one entry, a language model at guidance `full`
> ([LEADERBOARD.md](../LEADERBOARD.md)). The physics is the simulator's
> ([physics.md](physics.md)); the idealisations that are specific to this interface are listed
> [below](#idealisations).

## Run it

The agent's code runs in a sandbox with its own Python environment, which holds the pinned instrument stack and
of chipcal only the one client file. Set it up once:

```bash
pip install -e ".[llm]"
python -m chipcal.schedule.sandbox setup        # the client's environment, in ~/.cache/chipcal-client/venv
python -m chipcal.schedule.sandbox check        # says which sandbox will be used here, and whether it has the reference material
```

`setup` needs the network once: it installs the pinned packages and downloads the
[reference material](#guidance) of the track. The sandbox itself has no network.

The sandbox is [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap` on the PATH and unprivileged user
namespaces allowed) or docker (`docker build -t chipcal-client:2 src/chipcal/schedule/client`; build it again
after an upgrade, because an image that holds another version of the client file or of the reference material is
refused). `--sandbox` or `CHIPCAL_SANDBOX` picks one; without them the first that works is used.
`CHIPCAL_CLIENT_PYTHON` points bubblewrap at a client environment elsewhere.

```bash
python -m chipcal.run --interface schedule --tier 2q1c --seed 3000000 --out runs/code-demo \
    --base-url http://127.0.0.1:8000/v1 --model <model>
python scripts/evaluate.py --policy model --interface schedule --model <model> --base-url <endpoint> \
    --tier 2q1c --n 10 --out results/my-model-code
vf-eval tergite-chipcal-env -m <model> --env.taskset.interface schedule      # the verifiers environment
```

The run folder holds `transcript.json` (every turn: the model's reply, the code that ran, what it printed),
`requests.jsonl.gz` (what the environment executed: the episode, for every purpose of scoring), `run.json`
(the score) and what the lab answered: `replies.jsonl.gz` and `measurements/` ([below](#logs-replay-and-the-leaderboard)).

The pinned versions are qblox-scheduler 1.1.1 and qblox-instruments 1.1.1. The system prompt states them and the
argument names of this release, because models know the older quantify-scheduler better. The pins are in
`src/chipcal/schedule/client/requirements.txt`, which `setup` and the Dockerfile install, and again as the `client`
extra of the package. Two of them need a word:

- qblox-instruments is held at 1.1.1. The Q1ASM assembler of later releases needs glibc 2.38, which Rocky 9 and
  Ubuntu 22.04 do not have.
- The transmon element (`BasicTransmonElement`) is no longer part of qblox-scheduler 1.x. It is in
  qblox-applications, which has no release on PyPI: `requirements-nodeps.txt` installs the archive of one commit of
  its public repository, checked by hash and without its dependency list (which names development tools).

chipcal itself never imports these packages and keeps its four dependencies. The sandbox's environment is a
separate one on purpose: a provider refuses to start from an environment that has chipcal installed.

## A turn

Each reply of the model holds one fenced `python` block (the last one runs). It is executed in a Python
interpreter that stays alive for the whole episode, where these already exist: `device`, a qblox-scheduler
`QuantumDevice` of the chip, `lab`, the gate class `Rxy12` and numpy as `np`. The model gets back what the code
printed and one status line.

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

```
deepest point at 6600000000.0 Hz
[lab] reply 1 of 150 | requests 1 of 600 | lab time 9.1 s used, 28790.9 s left
```

`lab.run` compiles the schedule with the Qblox backend, sends the compiled program to the environment as an
[event list](#the-event-list), writes the returned values into the dummy Cluster and returns what
`HardwareAgent.run` of qblox-scheduler returns: an `xarray.Dataset` of integrated I/Q values with one complex
variable per measured qubit, named after the qubit, and the `coords` of the acquisitions as coordinates. The lab
returns nothing else: no state labels, no fits, no plots. The other calls are `lab.commit_frequency`,
`lab.commit`, `lab.benchmark` (the environment's own interleaved RB of the committed gate), `lab.state` and
`lab.stop`. The full text the model is given is `chipcal.schedule.prompt.system_prompt()`.

A commit can unset values committed before it, as on the JSON interface. A gate's settings are committed in four
steps: `parking_current`; `cz_pulse_frequency` and `cz_pulse_amplitude`; `cz_pulse_duration`; the two local
phases. A commit unsets every setting of a later step, also when it repeats the committed value (a
`parking_current` only when its value changes), and a frequency that changes unsets the qubit's later transitions.
A gate that lacks one of its first four settings scores 0. The JSON interface names what a commit unset in the
observation that follows it. Here the reply to a commit names the value it committed and not what it unset, and
the prompt states the rule for frequencies and not for a gate's settings: the code sees what is still committed in
`lab.state()`.

What can go wrong on the model's side costs that turn and nothing else: a reply without code, a syntax error, an
exception, code that runs past a limit or kills its interpreter (the interpreter is then replaced by an empty one
and the model is told). An exception is printed as Python prints it, from the code's own first line on and with
the exceptions that led to it. The episode ends as on the JSON interface, with `lab.stop()`, at the reply cap or
when the lab-time budget runs out, and also with the last request the episode's request cap allows (four requests
per allowed reply, 600 by default); always in a scored stop. The prompt gives the size of that cap and names the
first three as the ways an episode ends; the status line after every reply counts the requests. If the sandbox
cannot be restarted, the chip is scored as it stands.

## Guidance

An episode runs at one of two levels of guidance. `--guidance` of `chipcal.run` and `scripts/evaluate.py`, the
`guidance` argument of `chipcal.schedule.runner.run` and `--env.taskset.guidance` of the verifiers environment set
it; the default is `full`.

| | `full` (default) | `none` |
|---|---|---|
| System prompt | the task, the instruments, the pinned API and the limits, then three more sections: the reference material and how to read it, two worked examples, common mistakes | the task, the instruments, the pinned API and the limits |
| Sandbox | holds the reference material, read-only at `/opt/reference`, and the reader `ref` | holds neither |

Nothing in the guidance is about a chip: the prompt takes no chip, and the material is the same in every episode.
What to measure, in which order, and how to read the data remains the model's work at both levels. `none` is the
bare interface, kept as a control. Scores at the two levels are not comparable: `run.json` records the level and
the pins of the material, a run folder is not continued at another level, and a leaderboard entry states its
level.

The reference material is reading material. It has three parts:

| Folder | What it is | Where it comes from |
|---|---|---|
| `examples/` | seven short schedules written for this lab, one per kind of experiment; each runs as it stands (`tests/test_schedule_guidance.py`) | this repository (`src/chipcal/schedule/client/reference/`) |
| `qblox-scheduler/` | the reference documentation and the changelog of the pinned qblox-scheduler | the release's source archive |
| `tergite-autocalibration/` | the Python source and the documentation of one public release of [tergite-autocalibration](https://github.com/tergite/tergite-autocalibration), an open-source calibration suite for fixed-frequency transmons with tunable couplers: for every calibration node its schedule, its analysis and its sweep axes | the release on PyPI and its tag on GitHub |

tergite-autocalibration is written for an older software stack (quantify-scheduler 0.21, qblox-instruments 0.14, its
own runner and a Redis store). It cannot be imported or run in the sandbox, its argument names differ from the
installed qblox-scheduler, and its numbers belong to other chips. The prompt says so, and
`tergite-autocalibration/READ_FIRST.md` in the folder (written here) says where things are and how its schedules
translate. Its configuration templates and example data are left out.

**The third-party material is downloaded, never stored here.** `src/chipcal/schedule/client/reference.json` names
every source by URL, size and SHA-256, and `fetch_reference.py` (standard library only) downloads each one, checks
it, keeps the listed text files and checks them again against one hash per source. `sandbox setup` runs it for
bubblewrap (the folder sits next to the client's packages), `python -m chipcal.schedule.sandbox reference` runs it
alone, and the Dockerfile runs it during the image build. A sandbox whose material is missing or is not the one
this version of chipcal describes is refused at guidance `full`, with the command that builds it. `setup
--no-reference` skips the download for runs at guidance `none`.

The sandbox has Python and no shell tools, so `ref` stands in for `ls`, `find`, `grep` and `cat`:

```python
ref.ls("examples")
ref.find("chevron")
ref.grep("SetClockFrequency", "tergite-autocalibration", files="*measurement.py", context=2)
ref.read("examples/04_flux_pulse_sweep.py")
text = ref.text("tergite-autocalibration/READ_FIRST.md")
```

`ref.ls("installed")` also lists the source of the installed qblox-scheduler and qblox-applications. Reading costs
no lab time and no request. It does cost replies, which are capped.

The common mistakes in the prompt come from the first recorded episodes on this track: one point per request until
the request cap, the lab's benchmark used as a search probe, tool-call markup in place of a code block, tones
outside the band of their LO, quantify-scheduler argument names, acquisitions without their own `coords`. They are
about using the interface without wasting replies, requests and lab time; they do not say how to find a gate.

## Two sides

| | Trusted side | Untrusted side |
|---|---|---|
| Holds | the chip, the simulator, the lab clock, the budget, the commits, the score | the model's Python, qblox-scheduler, QCoDeS, the dummy Cluster; at guidance `full` the reference material |
| Runs in | the environment's process | the sandbox |
| Code | `chipcal.schedule` (`events`, `plan`, `executor`, `session`, `episode`, `sandbox`) | one file, `chipcal/schedule/client/chiplab.py`, copied into the sandbox |

The two sides share no process, no file system and no Python environment. The frozen chips are published and
`chipcal.tiers.sample(tier, seed)` returns a chip's hidden parameters, so the sandbox holds neither chipcal nor the
seed and has no network. A provider refuses to start from an environment that has chipcal installed.

Only JSON crosses the boundary, one object per line on two pipes. Every line from the sandbox is bounded in
length, parsed by a strict reader (no duplicate keys, no NaN) and checked key by key against the schema. The
trusted side never imports, unpickles or evaluates anything the sandbox produced, and it does not import
qblox-scheduler: waveforms cross as samples. What goes back is the public lab state, acquisition values, lab
times and error messages. An error describes the request, never the chip.

The boundary is the operating system's. Nothing filters, parses or restricts the code itself.

- **bubblewrap:** new user, pid, network, ipc and uts namespaces. The file tree holds, read-only and at fixed
  paths, the client's Python and packages, the host's shared libraries (`/usr/lib*`), one shell (the dummy Cluster
  starts its assembler through it) and the client file, plus an empty scratch directory; at guidance `full` also
  the reference material. No home directory, no repository, and no `/proc`: its mount table would name the host
  directories those trees are bound from. Memory and file size are limited per process, CPU time over the whole
  process tree. The shared libraries are the host's own, so code that lists them prints the names and versions
  of the software installed on the machine that runs the sandbox, and a transcript keeps what the code printed.
  Read transcripts before publishing them, or use docker, where the tree is the image's.
- **docker:** no network, read-only root, in-memory scratch space, every capability dropped, one CPU, a memory
  limit for the container and a data-size limit per process. The image holds Python, the pinned packages, the
  client file and the reference material, so a container has no mount from the host; at guidance `none` an empty
  read-only mount covers the material. An execution is bounded by wall time only: the container's CPU time is not
  read.

Each episode has its own sandbox, destroyed on every exit path. The interpreter also exits by itself when the
environment's end of its pipe closes, so none outlives a killed environment.

The threat model is a capable model that explores everything it can reach, not a malicious human submitter. The
score is computed on the trusted side from commits, so whatever the code does to its own dummy Cluster or its own
data can only mislead itself. `chipcal.schedule.probes` holds degenerate code policies that must score at the
floor (search the file system for chip data, import the environment, open a socket, invent the returned data,
raise in a loop, send an empty or an oversized schedule, never return); `python scripts/evaluate.py --policy
codeprobe:<name>` runs one.

The boundary does not hide time. Code in the sandbox has a clock, and the lab answers a request when its
simulation is done. That time depends on the request and also on the chip: a cell is simulated once per
charge-parity branch of its qubits (1, 2 or 4), and takes that much longer. Replies are not held back to a fixed
time. A Ramsey measurement shows the same splitting in its data, so no mitigation is built.

## The event list

An event list (schema `chipcal.events/1`, module `chipcal.schedule.events`) describes one compiled schedule, close
to what the instrument would play: a table of waveforms sampled on the 1 ns grid, and timed events that play them,
acquire, set a clock's frequency, shift or reset its phase, reset the qubits or repeat a block. Where a pulse came
from a gate, the gate's identity sits next to the pulse. Abbreviated:

```json
{"schema": "chipcal.events/1", "experiment": "gates", "cell": "c0", "repetitions": 128, "duration_ns": 250000,
 "settings": {"lo_hz": {"readout:q0": 6.9e9, "drive:q0": 4.8e9, "flux:c0": 3.9e9}},
 "clocks_hz": {"q0.01": 4.85e9, "q0.ro": 6.95e9, "c0.cz": 4.0e9},
 "waveforms": [[0.0, 0.5, 1.0, "..."]],
 "events": [
   {"t": 0, "op": "reset", "qubits": ["q0", "q1"], "duration_ns": 246000},
   {"t": 246000, "op": "play", "port": "q0:mw", "clock": "q0.01", "wf": 1, "gain": 0.1, "phase_deg": 0,
    "duration_ns": 40, "gate": {"name": "rxy", "qubit": "q0", "theta_deg": 180, "phi_deg": 0}},
   {"t": 246040, "op": "play", "port": "c0:fl", "clock": "c0.cz", "wf": 0, "gain": 0.2, "phase_deg": 0,
    "duration_ns": 280},
   {"t": 246540, "op": "acquire", "port": "q0:res", "clock": "q0.ro", "duration_ns": 2500, "channel": 0,
    "index": 0, "protocol": "ssb", "bin_mode": "average"}]}
```

**The event list is the action.** It is what the environment executes, prices, logs and replays. The model's code
is one way to produce it; the environment never sees the code. A request is checked in two steps. `events.validate`
checks its shape: types, key names and size caps. `plan.build` then reads it against the lab's public state and
decides what it means, whether the lab can do it and what it costs, before any random number is drawn. Both refuse
with a message that describes the request.

`chipcal.schedule.node_events.node_list(lab, action, config)` writes the event list of each calibration node by
hand. These lists are the executor's test oracles, and a scripted policy can speak the protocol with them without
qblox-scheduler.

`tests/schedule_reference.py` is such a policy: the scripted baseline's routine on request lines alone. It asks for
every acquisition shot by shot, measures each qubit's three pointer positions in its own readout calibration,
counts every later shot for the nearest position and fits its own sweeps. On the first ten frozen 2q1c chips it
finds every frequency and calibrates 5, as many as the baseline. The two draw different random numbers and do not
agree chip by chip (`pytest -m slow tests/test_schedule_reference.py`). A version of the policy that asked for
averages and solved each one for the three populations calibrated fewer chips: an average holds less than the
counts of the same shots.

## What the lab simulates

The `experiment` of a request names the model that runs it. Each accepts the schedules described here and refuses
others.

| Experiment | A shot is | Simulated by |
|---|---|---|
| `discovery` | one readout tone with one averaged acquisition, optionally after one long drive tone (and an X gate before a drive on the 1–2 clock); one qubit, one transition per request | the first-light line model of the JSON interface (`OneQubitDiscovery`), unchanged |
| `spectroscopy` | a reset, one soft-square drive pulse on a qubit of the cell (after an X gate for the 1–2 clock), the readout | the cell's driven, dissipative solver (`Cell.spectroscopy_many`) |
| `relaxation` | a reset, X gates on one or both qubits, a delay, the readout | `Cell.idle` |
| `gates` | a reset, then gates on the cell's two qubits, pulses on its coupler's flux line and delays, then one readout | the cell's flux-pulse solver, with the request's own envelope and carrier phase; `Cell.idle` for delays |

For a soft-square flux pulse at zero phase the `gates` executor is the nodes' solver number for number: each of
the nine cell nodes, run through its event list, gives the node's populations to rounding error on frozen chips of
every tier, and each first-light scan gives the JSON interface's data. With the same random stream the bins are
bit-identical, and so are the bins of the same schedules written with qblox-scheduler and compiled in the sandbox
(`tests/test_schedule_executor.py`, `tests/test_schedule_session.py`, `tests/test_schedule_client.py`).

**Readout.** An acquisition returns the mean (or, for a single-shot acquisition, every shot) of a point in the I/Q plane: one
pointer position per qubit state (0, 1 or 2), chosen shot by shot from the simulated populations through the
qubit's assignment matrix, plus Gaussian noise. The three positions of a qubit lie on one circle, and they move
with the coupler current. This is the dispersive I/Q model that sits under the JSON interface's classified counts:
a node counts each shot for the nearest of the three positions the qubit has at zero coupler current. On this
interface the classifier is the agent's job.

## Lab time

A request is priced from the schedule itself, before it runs:

| Experiment | Lab time |
|---|---|
| `discovery` | 3 s + duration × repetitions |
| `spectroscopy` | 15 s + duration × repetitions; when the request sweeps the bias, also the current ramps at 40 µA/s and 0.5 s of settling per current |
| `relaxation`, `gates` | 15 s + 2 ms per shot of the schedule + duration × repetitions; with DC currents of its own, 20 s per current, and the shots and the duration count once per current |
| any | + 2 s for every LO the request moves |

An LO takes the value a request names. It has moved when that is another value than the one it stood at, and one
last digit is enough: both values are in the request log, the same on every machine. An LO that no request has
named yet stands where the episode started. The state shows that value with the last digits of the machine that
computed it, a few microhertz apart from one machine to the next, so a request that names such an LO within
1 mHz of its starting value has not moved it, on that machine or on the one that replays the episode.

Commits and the benchmark cost what they cost on the JSON interface. The numbers come from `CostModel` and the
measurement profile, so a schedule laid out like a node costs what the node costs. The exceptions, all of them cases
where a node's price is not the time of its own schedule:

- `qubit_ramsey` runs two addressed experiments per delay and charges one; `readout_calibration` prepares three
  states and charges one point; T1 and Ramsey delays above about 48 µs do not fit the node's 250 µs shot. There
  the event list costs more.
- `cz_calibration` and `cz_local_phases` without a phase sweep of their own charge for 30 and 45 phase points and
  measure 25. There the event list, which holds 25, costs less.
- The JSON cell nodes have no LOs. An event list whose tones are outside the band of an LO has to move it, which
  costs 2 s, as `configure_lo` does for first-light scans.

A rejected request costs no lab time.

## Limits

| | Limit |
|---|---|
| One request | 16 MB of JSON, 100 000 events, loops nested 4 deep, 1024 waveforms of at most 16 384 samples (1 048 576 in all), 10 000 acquisitions per repetition, 8192 repetitions, 20 s of schedule per repetition, 101 DC currents, 1 048 576 values returned shot by shot (the single-shot acquisitions times their repetitions, counting every current) |
| Coupler experiments | 5000 shots per request counting every current; 16 to 4096 repetitions of every acquisition; a delay inside a shot of at most 500 µs; coupler currents within ±3.1 mA; the node grammar's spans and point counts for drive frequencies, flux tones, amplitudes and durations |
| First-light scans | 5 to 1001 evenly spaced frequencies; 64 to 8192 repetitions; at least 20 µs of schedule per point |
| One execution of code | 32 requests (16 rejected ones), 120 s of CPU time, 600 s of wall time (the lab's own time not counted), 6 GiB of memory per process, 64 MiB per file, 20 000 characters of output, 512 protocol lines |
| One reply | one code block of at most 20 000 characters |
| One episode | the tier's reply cap (150); four requests per reply of the cap (600); the lab-time budget |

A request over a limit is rejected with the reason. Code over a limit is stopped. The values of the coupler row are
the JSON grammar's (`chipcal.core.actions.LIMITS`) and are stated in the system prompt from the code, so the text
cannot drift. The request limits are sized so that the largest sweep the JSON grammar accepts (5000 points read on
both qubits) fits as an event list.

The instrument has a limit of its own, which the lab leaves as it is: a sequencer of the Cluster holds a program
of 12 288 instructions (a readout module) or 16 384 (a control module). A sweep written out point by point in
Python adds about ten instructions per point to the readout program, so it compiles up to roughly 1000 points; the
1107 points of a large `cz_parametrization` written that way are refused by the compiler. The same sweep written as
a real-time loop (`with schedule.loop(linspace(...)) as x:`) compiles to a few dozen instructions at any number of
points, and gives the same event list. The compiler's error suggests `rel_time=None` instead, which
[the client refuses](#what-the-client-refuses); the client passes the error on with the remedy that works here.
Event lists that are not made by the compiler (`node_list`) are not affected.

### What the client refuses

qblox-scheduler 1.x is more than a compiler: its `Schedule` may be cut into several programs that run one after
another, and its acquisition data is keyed by `coords`. In a few places it would hand back something other than
what the code asks for, without an error. The client stops there with the reason, before the lab is asked and at
no cost (`tests/test_schedule_client.py`):

| Code | What the library would do | The client |
|---|---|---|
| Two acquisitions of one qubit with the same `coords` (or none) | average them into one value | refuses; every acquisition needs its own `coords` |
| `rel_time=None` on an operation or a loop, with repetitions | run the program once, whatever the repetitions | refuses |
| A schedule that the library cuts into several parts (a loop with `rel_time=None`, a loop that sets a parameter) | run the parts one after another | refuses: one real-time program per `lab.run` |
| `Measure(q, acq_index=...)`, `bin_mode=...` and other keywords the gate does not take | ignore the keyword | refuses and names what the gate takes |
| A gate with a changed pulse (`X(q, amp180=...)`, a changed duration, port or clock) | play the changed pulse | refuses: the lab's gates are fixed 40 ns rotations |

Three things the installed software can do are not available in the lab and are refused the same way: averaged and
single-shot acquisitions mixed on one readout line, an acquisition protocol other than the integrated I/Q of
`Measure`, and `frequency=` or `voltage_offset=` as arguments of a pulse (`SetClockFrequency` retunes a clock).

Single shots are asked for with `Measure(..., average_segment_repetitions=False)`: the dataset then holds every
repetition of every acquisition, with the coordinate `repetition`.

## Requests a node never made

A node only ever asks for a few shapes of schedule. Free-form code can ask for anything, so for every request
outside those shapes the lab either simulates the consequence or refuses and says why. It never drops an event and
never returns ideal data for a request it cannot simulate.

| Request | What happens |
|---|---|
| A reset shorter than 200 µs | refused: it would leave the cell excited, which is not simulated |
| An acquisition with no readout tone under it | simulated: the bin holds noise only |
| An acquisition that leaves its tone, is shorter than 1 µs, sits on a drive line, or writes a bin twice | refused |
| Pulses on two couplers in one schedule; a qubit outside the cell driven or read | refused: each coupler is simulated in its own isolated cell |
| An amplitude above 1, a waveform sample above 1 | refused by the schema |
| Overlapping pulses on one line (two flux pulses, two readout tones, two gates on a qubit) | refused: their sum is not simulated |
| An event type the schema does not know | refused by the schema |
| A microwave pulse that is not a gate, outside `spectroscopy` and `discovery` | refused: there is no pulse-level model of the drive |
| A gate of another length than 40 ns, on the other qubit's line, or on the wrong clock | refused |
| A gate or a readout on a clock that is not at its committed frequency; a drive clock swept in a `gates` request | refused: gates are calibrated at the committed frequencies |
| A gate during a flux pulse | refused: gates are instantaneous |
| A gate or a flux pulse after the readout of the shot has started | refused |
| Readouts of one shot that start at different times | refused: the lab reads both qubits at one moment |
| More than two excitations in the cell while it evolves | refused: the cell model holds two |
| A gate between two delays or flux pulses while two excitations may be present | refused: the rotation is exact only in the one-excitation sector |
| A flux pulse with a complex envelope, off the 4 ns grid, outside 8–2000 ns, or with a tone outside 10 MHz–1.5 GHz or the line's NCO band | refused |
| A voltage offset on the flux line; a voltage offset left on at the end | refused |
| A clock retuned during a pulse on it; a phase reset inside a flux pulse or between two gates of a shot | refused |
| A pulse or an acquisition during a reset; a repeated block without its own reset | refused |
| A delay inside a shot above 500 µs | refused |
| A coupler request before every frequency is committed | refused |
| A coupler request before a parking current is committed | simulated at 0 A, where the coupler stands until then (as the nodes do) |
| DC currents on a first-light scan | refused: the scan addresses one qubit |
| An LO that cannot reach a tone, of an output the chip does not have, or outside the synthesiser's range | refused |
| A schedule that acquires nothing | refused |
| A flux envelope of any real shape, a carrier that starts at a phase, clock-phase shifts between pulses, several flux pulses and delays in a shot | simulated |
| A setting where the cell's solver or the readout model gives no data | the measurement *fails*: the lab time is spent, no data comes back, and the message is one fixed sentence |

The table is checked case by case in `tests/test_schedule_executor.py` (the `REFUSED` table and the tests after
it), and random event lists never raise inside the trusted side (`tests/test_schedule_events.py`,
`tests/test_schedule_session.py`).

## Idealisations

On top of the simulator's simplifications ([physics.md](physics.md#simplifications)):

- **Single-qubit gates are ideal and instantaneous**, as in the nodes. A gate is recognised by its identity, not
  simulated from its pulse; it rotates in the qubit's calibrated frame, which the environment holds, and takes no
  simulated time. A schedule is simulated as if every 40 ns gate window were cut out.
- **The readout is a fixed response model**: three pointer positions per qubit and Gaussian noise. The readout
  tone's amplitude, duration and frequency do not change it, and a readout off the committed frequency is refused.
- **Each coupler is simulated in an isolated cell** with its two qubits. A schedule cannot touch two cells.
- **Discovery is the effective line model** of the JSON interface: a steady-state response to one drive tone and
  one readout tone, not a simulation of the pulses.
- **Each flux pulse is distorted on its own.** The line's transfer function acts on one pulse at a time; a pulse
  does not see the tail of the previous one.
- **Reset is ideal once it lasts 200 µs.** A shorter one is refused, not simulated.
- **A DC sweep keeps the frames of the parking calibration**, as the nodes do: the 60 s retune that a committed
  bias move costs is not part of a measurement at another current.
- No LO leakage, no image sidebands, no line crosstalk, no model of the mixers: an LO is a band limit on the tones
  of its output and a cost when it moves.

## Logs, replay and the leaderboard

Everything random in an observation comes from the episode's generator, drawn in request order. A rejected request
draws nothing and costs no lab time. No observation or log holds a timestamp, a process id or a random name. So
the same chip and the same requests give the same episode, whatever the wall-clock time, the compile time, the
number of solver workers or the number of episodes running in parallel. What the code prints is its own: code that
prints the time or an unseeded random number shows the model a text that differs from run to run. The lab's
replies and the logs do not.

`requests.jsonl.gz` holds, turn by turn, the requests the environment executed: the event list of every accepted
run, every commit, benchmark and stop. A refused request changed nothing, so the log keeps a mark in its place:
its op and the reason it was given, `{"op": "run", "refused": true, "error": "..."}`, with `"op": "malformed"`
for a request that could not be read. `chipcal.schedule.runner.replay_score` gives the score again from the log,
with no model, no sandbox and none of the model's code; a marked request is refused again for the reason on
record, so a replay answers every request as the lab did. The file is the same bytes for the same episode on the
same machine.

Another machine with the same libraries rounds differently in the last digits. The 100 episodes of the first entry ran
on one machine and were replayed on a second with the same versions of Python, NumPy and SciPy: every score came back
within 1.8e-10, every lab time exactly, the numbers in the replies to the 4078 benchmarks the model had asked for
within 8.9e-10, and the values of the 9243 runs within 5.4e-13 (3652 of the files byte for byte). `verify` compares
scores to 1e-6.

Another NumPy can draw other counts. Every count is drawn with NumPy's binomial and multinomial samplers, and NumPy
2.5.0 corrected the binomial one ([release notes](https://numpy.org/doc/2.5/release/2.5.0-notes.html)): from the same
seed, releases before and after it give a different count in about 3 of 1000 draws of 1000 shots. The final benchmark
draws from a generator of its own, so what the model measured during the episode does not reach the score; the
benchmark's own 399 draws do. With NumPy 2.4.6, 1 of the 100 final scores of that entry differs from the record by
more than 1e-6 (by 0.0055); the entry ran with NumPy 2.5.5. Inside the 24 episodes that were replayed in full with
2.4.6, the reply to 16 of the 1160 benchmarks the model had asked for differs (a fitted fidelity by up to 0.0028), and
5 of 2341 runs returned other counts. So `run.json` records the versions of Python, NumPy and SciPy on the
environment's side (`libraries`), `leaderboard.py new` copies them into the entry's settings, and `verify` says so
when a score differs under another NumPy.

The logs of the first entry on the board were written before the mark held the reason. They replay to the
recorded scores and counters; a replay answers their refused requests with one fixed sentence, and the reasons
are in the replies the run kept.

A run also keeps what the lab answered, so that an episode can be studied and published without simulating it
again. `replies.jsonl.gz` has one record per request, in the order of the request log: the reply the code received
(the fitted fidelity of a benchmark, the reason of a refusal, the lab time charged), without the values of a run.
Those are in `measurements/turn_<n>_run_<k>.json.gz`, one file for run `k` of reply `n`:
`{"turn", "request", "kind", "bins"}`, where `bins` holds one list per pass of `[channel, index, I, Q]`. Nothing
reads these files back, and they hold nothing the code was not sent. `chipcal.schedule.runner.keep_replies` writes
them again from a request log, the same bytes on the same machine, refusals included;
`--no-save-measurements` of `scripts/evaluate.py` leaves them out.

A leaderboard entry of this track is a model entry with `"interface": "schedule"` in `meta.json`; it holds
`requests.jsonl.gz` in place of `actions.jsonl`, and `python scripts/leaderboard.py verify` replays the stored
requests and nothing else ([leaderboard/README.md](../leaderboard/README.md)). The entries of this track have a
board of their own in [LEADERBOARD.md](../LEADERBOARD.md): the chips and the score are the JSON interface's, the
task is not, so the two are not ranked together.

The file grows with the sweeps. A scripted episode of 75 turns and 149 requests is 41 MB of JSON, 3.3 MB
compressed, and its largest turn is 5.9 MB. So the log of an entry with more than a few chips is not kept in the
repository: it is published with the run in the dataset of runs, and the entry holds `requests.json`, the log's
address, size and SHA-256. `verify` uses no file whose hash differs.

## Step time

A request takes the time of its simulation, as a node action does. The table compares each node action of a
scripted episode with the event list of the same measurement (`node_list`), timed from the request line to the
reply line: four frozen 2q1c chips, 109 measurements, one thread on one performance core of an Intel Core i9-14900.

| Node | Events in the list | Node, median (worst) | Event list, median (worst) |
|---|---|---|---|
| `resonator_spectroscopy` | 1604 | 2.5 ms (3.7 ms) | 12 ms (17 ms) |
| `qubit_01_spectroscopy` | 10 025 | 3.4 ms (5.0 ms) | 78 ms (207 ms) |
| `qubit_12_spectroscopy` | 3438 | 3.4 ms (4.8 ms) | 34 ms (114 ms) |
| `readout_calibration` | 21 | 6.5 ms (7.5 ms) | 7.4 ms (8.9 ms) |
| `coupler_dc_spectroscopy` | 287 | 23.0 s (38.8 s) | 23.2 s (38.7 s) |
| `cz_parametrization` | 5535 | 22.6 s (123 s) | 21.9 s (128 s) |
| `cz_chevron` | 21 357 | 130 s (384 s) | 133 s (368 s) |
| `cz_calibration` | 4500 | 1.20 s (2.68 s) | 1.31 s (2.82 s) |
| `cz_local_phases` | 800 | 0.24 s (0.44 s) | 0.25 s (0.45 s) |

- **A coupler measurement takes the node's time.** Both spend it in the same solver. Over the 49 coupler
  measurements the event list took 1.04 times the node's time in the median and 1.19 times at worst.
- **A first-light scan takes longer than its node**, which is a closed-form line model of a few milliseconds. The
  same scan as an event list is 1600 to 10 000 events to parse, check and plan: 10 to 80 ms, 0.2 s at worst.
- **Compiling is the sandbox's time.** Building a `cz_parametrization` schedule as two real-time loops, compiling
  it with the Qblox backend and reducing it to an event list takes about 0.6 s of CPU time for 231 sweep points,
  1.1 s for 546 and 2.3 s for 1107. It counts against the 120 s of an execution and costs no lab time.
- **Single shots are the sandbox's time too.** The table is for averaged acquisitions. The largest single-shot
  reply (1 048 576 values, 42 MB of JSON) takes the lab about 1 s longer than the same request averaged. The client
  then needs about 22 s of CPU time to pass it through its dummy Cluster, which holds one record per shot. That
  also counts against the 120 s of an execution.

## Differences from the JSON interface

- **No analysis, no plot.** The model gets I/Q values and what its own code prints. Fits, classification and the
  decision what to measure next are its own.
- **Guidance is a recorded switch.** At the default level the model can read worked examples, the scheduler's
  documentation and the source of a calibration suite in its sandbox ([Guidance](#guidance)); the JSON interface
  has no such material.
- **Refuse, never repair.** The JSON interface clamps some out-of-range values and tells the agent. This interface
  rejects the request; the code can catch `lab.Rejected` and try again in the same turn.
- **A turn can hold several requests** (up to 32). The reply cap counts replies, a separate cap counts requests,
  and lab time is charged per request. With realism on, the agent's latency passes once per turn, not once per
  request.
- **A commit's reply does not say what it unset.** The JSON interface lists the settings a commit unset in the
  next observation. Here the code reads `lab.state()` to see what is still committed ([A turn](#a-turn)).
- **One readout LO per qubit.** The JSON interface has one per feedline.
- **`commit_frequency` is accepted on the same evidence**: the environment's own analysis of the last scan of that
  transition must have resolved a line within one point spacing of the value. The agent does not see that
  analysis.
- **Every line has an LO**, the flux line and the drive lines during coupler measurements included: a tone must lie
  in its LO's band, and moving an LO costs 2 s. The JSON cell nodes ignore LOs.
- **The price of some nodes differs** ([Lab time](#lab-time)).
