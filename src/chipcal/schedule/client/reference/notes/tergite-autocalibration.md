# tergite-autocalibration: read this first

This folder holds the Python source of tergite-autocalibration 2026.6.2 (from its public source distribution) and
its documentation (`docs/`, from the same release). It is here as reading material: how each calibration
experiment is built, in which order the experiments depend on each other, and how their data is analysed.

**It is written for an older software stack and for other chips.** It targets quantify-scheduler 0.21,
qblox-instruments 0.14 and quantify-core, its own runner, a Redis store and its own device configuration. None of
that is installed here: the package cannot be imported, its code does not run in this sandbox, and its imports
and argument names differ from the installed qblox-scheduler. Every number in it (frequencies, amplitudes,
currents, durations) belongs to other devices. Its configuration templates and example data are not included.

## Where things are

| Path | Content |
|---|---|
| `docs/node-library/available_nodes.md` | the list of calibration nodes |
| `docs/node-library/nodes/*.md` | what a node measures and how its result is read, for the documented nodes (the `cz_*` pages cover the two-qubit gate) |
| `tergite_autocalibration/lib/utils/graph.py` | which node depends on which (`GRAPH_DEPENDENCIES`) |
| `tergite_autocalibration/lib/nodes/<family>/<node>/measurement.py` | the schedule of a node |
| `tergite_autocalibration/lib/nodes/<family>/<node>/analysis.py` | the analysis of its data: the fit and the values it extracts |
| `tergite_autocalibration/lib/nodes/<family>/<node>/node.py` | the swept axes and which stored values the node updates |
| `tergite_autocalibration/lib/base/` | the base classes the three files build on |
| `tergite_autocalibration/utils/dto/` | its own gates and device elements (`Measure_RO_3state_Opt`, `Rxy_12`, `ExtendedTransmon`, the coupler edge) |

The families are `readout`, `qubit_control`, `coupler` and `characterization`.

## What differs in this lab

- The lab's single-qubit gates are ideal and its readout is fixed. Nodes that calibrate a pulse amplitude, a DRAG
  parameter or the readout have nothing to set here. The lab's `Rxy12` is the counterpart of `Rxy_12`.
- The lab returns integrated I/Q values. tergite's coupler nodes read three-state populations from a
  discriminator it trained earlier; here that step is yours.
- tergite names a coupler by its qubits (`q06_q07`) and reads parameters from Redis and from its device elements
  (`edge.cz.square_amp()`); here couplers are `c0`, `c1`, ..., values are your own variables, and what counts is
  what `lab.commit` and `lab.commit_frequency` were given.
- The flux line's down-conversion is the same idea: the clock of the flux line is `downconvert - tone`, with
  4.4e9 Hz in this lab.
- A tergite schedule drives all couplers of a run at once. In this lab one request addresses one coupler.

## Translating its schedules

| tergite-autocalibration (quantify-scheduler 0.21) | here (qblox-scheduler 1.x) |
|---|---|
| `from quantify_scheduler.operations.gate_library import X` and other sub-module imports | `from qblox_scheduler import X` (everything is at the top level) |
| `SetClockFrequency(clock=c, clock_freq_new=f)` | `SetClockFrequency(clock=c, frequency=f)` |
| `SoftSquarePulse(duration=d, amp=a, port=p, clock=c)`, `SquarePulse(amp=a, ...)` | `amplitude=a` |
| `DRAGPulse(G_amp=..., D_amp=..., phase=...)` | `DRAGPulse(amplitude=..., beta=..., ...)` |
| a pulse argument `t0=` | `schedule.add(operation, rel_time=...)` |
| `Measure(q, acq_index=i, bin_mode=BinMode.AVERAGE)` | `Measure(q, coords={"point": i})` |
| `bin_mode=BinMode.APPEND` (every shot kept) | `average_segment_repetitions=False` |
| `acq_channel` | `acq_label`; for `Measure` in this lab it is the qubit's name |
| `LoopOperation(body=shot, repetitions=n)` | `with schedule.repeat(n):` |
| a Python `for` over the sweep with `acq_index=index` | the same with `coords={"point": index}`, or `with schedule.loop(linspace(...)) as x:` with `coords={"x": x}`, which keeps the instrument program short |
| `element.clock_freqs.f01()` (a call) | `element.clock_freqs.f01` (an attribute) |
| `dataset[acq_channel]` with the dimension `acq_index_<channel>` (and `repetition` for single shots) | `result["q0"]`: one dimension, the coords as coordinates (`repetition` among them for single shots) |

`qblox-scheduler/migration_helper/` in the folder next to this one is the library's own list of renamed imports
and arguments.
