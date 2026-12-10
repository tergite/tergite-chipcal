# Reference material

Read-only files for the code in this sandbox. Nothing here is about the chip you are calibrating: no file holds
one of its parameters. Reading costs no lab time.

| Folder | What it is |
|---|---|
| `examples/` | Short schedules written for this lab, one per kind of experiment. Each runs as it stands. |
| `qblox-scheduler/` | The reference documentation of the installed qblox-scheduler: operations, acquisitions and the format of their data, loops, the changelog, and the helper that migrates quantify-scheduler code. |
| `tergite-autocalibration/` | The Python source and the documentation of tergite-autocalibration, an open-source calibration suite for fixed-frequency transmons with tunable couplers. Written for an older software stack: read `tergite-autocalibration/READ_FIRST.md` first. |
| `installed/qblox_scheduler`, `installed/qblox_applications` | The source of the installed packages, docstrings included (through the `ref` helper; on disk they are in site-packages). |

`MANIFEST.json` lists the versions and hashes of what is here.

## Reading it

The sandbox has Python and no shell tools. The object `ref` exists in the interpreter; its methods print.

```python
ref.ls("examples")                                  # a folder: names and sizes
ref.find("chevron")                                 # files whose name or path contains the text
ref.grep("coords", "qblox-scheduler", context=2)    # lines that match a regular expression, as file:line
ref.read("examples/04_flux_pulse_sweep.py")         # a file, with line numbers; start=, lines= for a part
text = ref.text("examples/01_readout_scan.py")      # the content as a string, nothing printed
```

Paths are relative to this folder. Output is capped like all printed output, so search narrowly and read parts.

## qblox-scheduler in this lab, in short

```python
from qblox_scheduler import (Schedule, ClockResource, Measure, Reset, Rxy, X, X90, Y, Y90, Rz, IdlePulse,
                             SetClockFrequency, ShiftClockPhase, ResetClockPhase, SquarePulse, SoftSquarePulse,
                             DRAGPulse, GaussPulse, RampPulse, NumericalPulse, linspace, arange, DType, LoopStrategy)
```

- `Schedule("name", repetitions=n)`; `schedule.add(operation)` starts an operation when the one added before it
  ends; `rel_time=` adds a wait; `ref_op=handle, ref_pt="start"` starts it together with an earlier operation
  (`handle` is what `schedule.add` returned for that one).
- A sweep: `with schedule.loop(linspace(start, stop, num, dtype=DType.FREQUENCY)) as f:`; the variable goes
  wherever a number goes. `DType` is `FREQUENCY`, `AMPLITUDE`, `TIME`, `PHASE` or `NUMBER`. Loops nest;
  `schedule.loop(d1, d2) as (a, b)` steps two domains together; `with schedule.repeat(n):` repeats a block.
- `SetClockFrequency` takes a loop variable as it is, not arithmetic on one: loop over the clock frequency itself
  (or give the loop `strategy=LoopStrategy.UNROLLED`).
- A Python `for` loop that adds operations gives the same sweep, but the instrument program grows by about ten
  instructions per point and a sequencer holds 12288: beyond about 1000 points write a real-time loop, which
  compiles to a short program. `rel_time=None`, which the compiler's error suggests, is not available in this lab.
- Every acquisition needs its own `coords`: `Measure("q0", "q1", coords={"frequency": f})`.
- The result of `lab.run` is an `xarray.Dataset` with one complex variable per measured qubit: `result["q0"].values`
  is one value per acquisition in the order of execution, and `result["q0"]["frequency"].values` are its coords.
- Single shots: `Measure(..., average_segment_repetitions=False)`; the values then carry the coordinate `repetition`.
- Device values are attributes: `device.get_element("q0").clock_freqs.f01`.
