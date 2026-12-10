"""What the model is told on the code interface: the task, the instruments and the pinned API.

The text describes what exists and what it does, and every number in it comes from the environment's public
limits, so it cannot drift from the code. It comes at two levels of guidance:

``none``  the bare interface: the task, the instruments, the pinned API and the limits. No worked example, no
          calibration strategy, no node recipe; the sandbox holds no reference material.
``full``  the same, followed by three sections: where the reference material of the sandbox is and how to read
          it (documentation of the instrument software; the public source and documentation of a calibration
          suite, tergite-autocalibration, as reading material on method), two worked examples, and the mistakes
          that cost earlier episodes their turns. None of it is about the chip.

Which schedules to write, in which order, and how to read their data remains the task at both levels. A run
records its level; scores at different levels are not comparable.
"""
from __future__ import annotations

from chipcal.core.actions import LIMITS
from chipcal.envs.env import CostModel
from chipcal.envs.one_qubit_discovery import DiscoverySettings
from chipcal.schedule import events as ev
from chipcal.schedule import plan as planmod
from chipcal.schedule import session as sessionmod
from chipcal.schedule.sandbox import CLIENT_DIR, GUIDANCE, REFERENCE_HOME, Limits, pins, reference_pins
from chipcal.sim.measurement_profile import default_profile


def _mhz(hz):
    return f"{hz/1e6:g} MHz"


EXAMPLES = ("01_readout_scan.py", "04_flux_pulse_sweep.py")          # the worked examples shown in the prompt


def _guidance(max_turns, limits, cost, discovery, profile) -> str:
    """The three sections of the full level: the reference material, two worked examples, common mistakes."""
    material = reference_pins()
    examples = "\n".join(f"--- {REFERENCE_HOME}/examples/{name} ---\n" + (CLIENT_DIR / "reference" / "examples" / name).read_text()
                         for name in EXAMPLES)
    low_ns, high_ns = (round(x*1e9) for x in LIMITS["duration"])
    return f"""
REFERENCE MATERIAL. The sandbox holds read-only files under {REFERENCE_HOME}. Nothing in them is about this chip.
- examples/: short schedules written for this lab, one per kind of experiment (readout scan, drive scan, pulsed spectroscopy, flux-pulse sweep, phase sweep, single shots, relaxation). Each runs as it stands.
- qblox-scheduler/: the reference documentation of qblox-scheduler {material["qblox-scheduler"]["version"]} (acquisitions and the format of their data, loops, the changelog). installed/qblox_scheduler and installed/qblox_applications are the sources of the installed packages.
- tergite-autocalibration/: the Python source and the documentation of tergite-autocalibration {material["tergite-autocalibration"]["version"]}, an open-source calibration suite for fixed-frequency transmons with tunable couplers. For every calibration node it has the schedule (measurement.py), the analysis of the data (analysis.py) and the swept axes (node.py); docs/node-library describes the nodes and lib/utils/graph.py which node depends on which. Use it as instruction material on how a calibration is built and analysed. It is written for an OLDER software stack (quantify-scheduler 0.21, qblox-instruments 0.14, its own runner and Redis store): it cannot be imported or run here, its imports and argument names differ from the installed qblox-scheduler, and its numbers belong to other chips. tergite-autocalibration/READ_FIRST.md says where things are and how its schedules translate.
- The sandbox has no shell tools. The object ref reads the material and prints: ref.ls("examples"), ref.find("chevron"), ref.grep("pattern", "tergite-autocalibration", files="*measurement.py", context=2), ref.read("path", start=1, lines=200); ref.text("path") returns a file as a string. Reading costs no lab time, but every reply is one of your {max_turns}: read what you need for the next step, then measure.

WORKED EXAMPLES (two of the files in {REFERENCE_HOME}/examples):
{examples}
COMMON MISTAKES of earlier episodes in this lab:
- One point per request. A request costs fixed lab time and the episode has a request cap; put a whole sweep into one schedule with loops and read the grid from one result.
- Using lab.benchmark to search. A benchmark costs {cost.benchmark_seconds:g} s of lab time and tells one number; find the gate with schedules and benchmark a candidate you have evidence for.
- A reply without a ```python block. Tool-call markup, JSON function calls and plain prose run nothing and use up the turn.
- More than {sessionmod.REQUESTS_PER_TURN} lab requests in one reply: the rest are refused.
- A tone outside the band of its LO. Set lab.set_lo(output, hz) before you scan away from the LO; a compile error about the NCO range means the same thing.
- quantify-scheduler habits. Measure takes no acq_index, bin_mode or acq_channel; SetClockFrequency takes frequency=, not clock_freq_new=; pulses take amplitude=, not amp=; there is no t0= (use rel_time= of schedule.add) and no Schedule.add_operation; clock_freqs.f01 is an attribute, not a call.
- Acquisitions without their own coords, or reading the result as result[0]. Every Measure of a schedule needs its own coords; the result is result["q0"], with the coords as coordinates.
- Measuring the two qubits of a coupler with two Measure operations one after the other. The readouts of a shot start together: Measure(control, target).
- Forgetting the flux clock. Add ClockResource(name="c0.cz", freq=...) to the schedule; its frequency is {planmod.DOWNCONVERT_HZ/1e9:g}e9 minus the tone at the coupler. The coupler's DC bias is dc_currents or the committed parking_current, never a VoltageOffset.
- Timing. Durations and waits are whole nanoseconds; a flux pulse lasts {low_ns} to {high_ns} ns in steps of 4 ns; two frequency updates of one clock need 4 ns between them; a discovery point needs {planmod.DISCOVERY_POINT_NS/1000:g} us.
- Committing a frequency from a coarse scan. The last discovery scan of that transition must have a spacing of at most 2 MHz and show the line; while you scan a drive line the readout clock stays at its committed value.
- Changing a gate's pulse (amp180=, duration=). The lab's gates are fixed; choose the rotation with Rxy(theta, phi, qubit).
- Benchmarking before the gate is complete: cz_pulse_frequency, cz_pulse_amplitude and cz_pulse_duration must all be committed.
"""


def system_prompt(max_turns: int = 150, limits: Limits = Limits(), code_chars: int = 20_000, guidance: str = "full") -> str:
    """The system prompt of the code interface at one level of guidance ("full" or "none")."""
    if guidance not in GUIDANCE:
        raise ValueError(f"guidance is one of {list(GUIDANCE)}, not {guidance!r}")
    versions, cost, profile, discovery, caps = pins(), CostModel(), default_profile(), DiscoverySettings(), ev.CAPS
    gate, reset = planmod.GATE_NS, planmod.RESET_MIN_NS
    low_ns, high_ns = (round(x*1e9) for x in LIMITS["duration"])
    tone_low, tone_high = LIMITS["drive_frequency"]
    shots_low, shots_high = LIMITS["shots"]
    bias = LIMITS["dc_current"][1]
    delay_us = LIMITS["relax_delay"][1]*1e6
    amps = discovery.spec_amplitudes("f01")
    amps12 = discovery.spec_amplitudes("f12")
    extra = _guidance(max_turns, limits, cost, discovery, profile) if guidance == "full" else ""
    return f"""You are calibrating every CZ coupler of a simulated superconducting-qubit chip by writing Python code that runs pulse schedules in a lab.

OBJECTIVE AND SCORE: the episode ends when your code calls lab.stop(), at the reply cap, or when the lab-time budget runs out. The environment then runs one final interleaved randomized benchmark of every coupler's final committed gate at the final bias currents, and the score is the MINIMUM over couplers of those fitted fidelities. A gate whose final benchmark is not identifiable (survival at the 1/4 floor) scores 0.25; a coupler with an incomplete configuration scores 0. Only committed values are scored: nothing your code measures, computes or prints enters the score, and your own benchmarks during the episode are measurements for you. The chip counts as calibrated when every coupler reaches f_star.

HOW A TURN WORKS: each reply must contain one fenced code block that starts with ```python (if there are several, the last one runs; at most {code_chars} characters). It is executed in a Python interpreter that stays alive between your replies, so variables, functions and imports persist. You get back what the code printed (at most {limits.output_chars} characters; the value of a final bare expression is printed too) and one status line with the lab time and replies left. A reply without a code block uses up a turn. You have at most {max_turns} replies; one execution may send at most {sessionmod.REQUESTS_PER_TURN} lab requests ({sessionmod.REQUESTS_PER_TURN_CAP*max_turns} in the episode), use {limits.cpu_s:g} s of CPU time and {limits.wall_s:g} s of wall time (the lab's own time not counted) and {limits.memory_bytes >> 30} GiB of memory. Code that runs past a limit or kills the interpreter is stopped and the interpreter restarts empty; the lab keeps its state. The sandbox has no network and holds only Python and its packages.

SOFTWARE: Python with qblox-scheduler {versions.get("qblox-scheduler", "?")}, qblox-instruments {versions.get("qblox-instruments", "?")}, qcodes {versions.get("qcodes", "?")}, numpy, scipy, xarray, pandas and matplotlib. qblox-scheduler is the successor of quantify-scheduler; quantify-scheduler is not installed, and its module paths and several of its argument names do not exist here. Everything is imported from the top level:
  from qblox_scheduler import (Schedule, ClockResource, Measure, Reset, Rxy, X, X90, Y, Y90, Rz, IdlePulse, SetClockFrequency, ShiftClockPhase, ResetClockPhase, SquarePulse, SoftSquarePulse, DRAGPulse, GaussPulse, RampPulse, NumericalPulse, VoltageOffset, linspace, arange, DType)
The interpreter already holds lab, device, the gate class Rxy12 and numpy as np.

SCHEDULES AND THEIR DATA:
- schedule = Schedule("name", repetitions=n). schedule.add(operation) starts an operation when the one added before it ends; schedule.add(operation, rel_time=t) waits t seconds first; schedule.add(operation, ref_op=handle, ref_pt="start") starts it together with an earlier operation, where handle is what schedule.add returned for that one. rel_time=None is refused: it lets the instrument software cut the schedule into parts.
- Argument names: SquarePulse and SoftSquarePulse(amplitude=, duration=, port=, clock=), DRAGPulse(amplitude=, beta=, duration=, port=, clock=), SetClockFrequency(clock=, frequency=), ShiftClockPhase(phase_shift=, clock=), IdlePulse(duration).
- A sweep is a loop: "with schedule.loop(linspace(start, stop, num, dtype=DType.FREQUENCY)) as f:" runs the operations added inside it once per value, and f goes wherever a number goes (frequency=f, amplitude=f, duration=f, IdlePulse(f), Rxy(90, f, "q0")). dtype is DType.FREQUENCY, AMPLITUDE, TIME, PHASE or NUMBER; arange(start, stop, step, dtype=...) works too; loops nest; "with schedule.loop(d1, d2) as (a, b):" steps two domains together. Pass a loop variable as it is: SetClockFrequency does not take arithmetic on one, so sweep the clock frequency itself. A Python for loop that adds operations gives the same sweep, but its instrument program grows with every point, and a sequencer of the Cluster holds 12288 instructions (about 1000 points written out); a real-time loop compiles to a short program at any size. "with schedule.repeat(n):" repeats a block n times unchanged.
- Every acquisition of a schedule needs its own coords, a dict that names it: Measure("q0", coords={{"frequency": f}}) inside a loop over f, or coords={{"point": k}} in a Python loop. The instrument software averages acquisitions of one qubit that have the same coords into one value, so the lab refuses them.
- The result is an xarray.Dataset with one complex variable (I + 1j*Q) per measured qubit, named after the qubit: result["q0"].values is a 1-D array with one value per acquisition in the order of execution, and every key of the coords is a coordinate along it (result["q0"]["frequency"].values). The name of that one dimension is made by the library; do not rely on it.
- Measure(..., average_segment_repetitions=False) keeps every repetition instead of their mean: the array then holds acquisitions-per-repetition times repetitions values, repetition by repetition, with the extra coordinate "repetition".

THE INSTRUMENTS:
- device is a qblox-scheduler QuantumDevice with one transmon element per qubit ("q0", "q1", ...). The clocks qN.ro, qN.01 and qN.12 hold the committed frequencies, and the design frequencies where nothing is committed yet; they are plain attributes: device.get_element("q0").clock_freqs.readout, .f01 and .f12. Design frequencies are uncertain estimates (within about +/- {_mhz(discovery.design_bound_hz)}), not calibrated values.
- Lines: the drive line of a qubit is port "qN:mw" (clocks "qN.01", "qN.12"), its readout line is port "qN:res" (clock "qN.ro"), and the flux line of a coupler is port "cN:fl" with the clock "cN.cz", which you add to a schedule yourself: schedule.add_resource(ClockResource(name="c0.cz", freq=...)). The flux line passes a {planmod.DOWNCONVERT_HZ/1e9:g} GHz down-conversion stage: the tone that reaches the coupler has the frequency {planmod.DOWNCONVERT_HZ/1e9:g}e9 Hz minus the clock frequency.
- Every line has its own Qblox RF module and LO. lab.lo maps "readout:qN", "drive:qN" and "flux:cN" to the LO frequency [Hz], and lab.set_lo(output, hz) changes one. A readout or drive tone must lie within +/- {_mhz(discovery.max_if_hz)} of its LO, a flux-line clock within +/- {_mhz(profile.nco_limit_hz)} of its LO. An LO that a run moves costs {planmod.LO_CHANGE_S:g} s of lab time.
- Gates: Rxy(theta, phi, qubit) and X, X90, Y, Y90 rotate the 0-1 transition; Rxy12(theta, phi, qubit) rotates the 1-2 transition (angles in degrees). A gate lasts {gate} ns. The lab's single-qubit gates are ideal and run at the committed frequencies: a gate on a clock that is not at its committed frequency is refused, and so is a gate whose pulse was changed (amp180, beta, duration).
- Measure(*qubits, coords={{...}}) plays a 2 us readout tone on each qubit's readout line and integrates it. Reset(*qubits) waits {reset/1000:g} us for the qubits to relax; that is the shortest reset the lab accepts.
- The lab returns integrated I/Q values and nothing else: no state labels, no fits, no plots. The readout response of a qubit depends on its state (|0>, |1> or |2>).

THE LAB OBJECT:
- lab.qubits, lab.couplers ({{coupler: (control qubit, target qubit)}}; the control is the qubit with the higher f01).
- lab.run(schedule, experiment, coupler=None, dc_currents=None) compiles the schedule with the Qblox backend for the lab's Cluster, runs it in the lab and returns the acquisitions as HardwareAgent.run of qblox-scheduler returns them (see SCHEDULES AND THEIR DATA). With dc_currents (a list of coupler currents in A) the schedule runs once per current and a list of datasets is returned. After a run, lab.last_reply["lab_time_s"] is the lab time it took. lab.compile(schedule) and lab.events(schedule, experiment, ...) cost nothing.
- lab.commit_frequency(qubit, transition, frequency_hz) with transition "readout", "f01" or "f12". It is accepted when the last scan of that transition (experiment "discovery") had a point spacing of at most 2 MHz and resolved a line within one point spacing of the value. Order per qubit: readout before f01 before f12. Committing a frequency unsets that qubit's later commits and invalidates coupler benchmarks.
- lab.commit(coupler, param, value): parking_current [A] sets the coupler's DC bias; cz_pulse_frequency [Hz] (the tone at the coupler), cz_pulse_amplitude and cz_pulse_duration [s] define the CZ flux pulse, a soft-square envelope; control_local_phase and target_local_phase [rad] are the single-qubit phase corrections applied with the gate. A commit that changes a gate invalidates that coupler's benchmark.
- lab.benchmark(coupler): the lab's own interleaved randomized benchmarking of the committed CZ ({cost.benchmark_seconds:g} s); returns F_hat, F_sigma and F_lcb = F_hat - 2 F_sigma, or no estimate when the decay is not identifiable.
- lab.state() returns the public state (design and committed frequencies, LOs, committed gate values, time and replies left). lab.stop() ends the episode.
- A request the lab cannot do raises lab.Rejected with the reason; nothing happened and no lab time passed. lab.Failed means the measurement ran and returned no data; its lab time is spent. lab.EpisodeOver means the episode has ended.

WHAT THE LAB CAN SIMULATE. The experiment argument of lab.run names the model that runs the schedule; each accepts the schedules described here and refuses others with the reason. All frequencies must be committed for every qubit before the three coupler experiments.
- "discovery": a steady-state scan of one qubit (no coupler argument). Each point is one readout tone of constant amplitude (at least {planmod.READOUT_MIN_NS/1000:g} us) with one averaged acquisition inside it, optionally preceded by one drive tone of constant amplitude (at least {planmod.DISCOVERY_DRIVE_MIN_NS/1000:g} us, ending before the readout) on the clock qN.01 or qN.12; a drive tone on qN.12 follows an X gate at the committed f01. One request scans one transition: the readout clock, or a full grid of drive frequencies and drive amplitudes. The swept frequencies are evenly spaced, 5 to 1001 of them; the drive amplitudes are up to {amps.size} evenly spaced values in [{amps[0]:g}, {amps[-1]:g}] for qN.01 and up to {amps12.size} in [{amps12[0]:g}, {amps12[-1]:g}] for qN.12. Each point needs at least {planmod.DISCOVERY_POINT_NS/1000:g} us of schedule time; repetitions {64} to {8192}. Lab time: {planmod.DISCOVERY_OVERHEAD_S:g} s plus the schedule's duration times its repetitions.
- "spectroscopy": pulsed spectroscopy on the two qubits of a coupler. Each shot is a Reset, one SoftSquarePulse on a qubit's drive line (duration a multiple of 4 ns, amplitude at most {planmod.SPECTROSCOPY_AMPLITUDE_MAX:g}) on the clock qN.01, or on qN.12 immediately after an X gate on that qubit, and a Measure that starts when the pulse ends. SetClockFrequency sweeps the drive clock between shots: at most {profile.spectroscopy_max_frequency_points} frequencies spanning at most {_mhz(profile.spectroscopy_max_span_hz)} per request. dc_currents sweeps the coupler bias (at most {profile.spectroscopy_max_bias_points} currents). Lab time: {profile.spectroscopy_overhead_s:g} s, plus the current ramps at {profile.bias_ramp_a_per_s*1e6:g} uA/s and {profile.bias_settle_s:g} s per current, plus duration times repetitions.
- "relaxation": each shot is a Reset, an X gate on one or both qubits of the coupler (together), a delay and a Measure. dc_currents and lab time as for "gates".
- "gates": each shot is a Reset, then gates on the coupler's two qubits, pulses on the coupler's flux line and delays, then one readout (the Measure operations of a shot start together). A flux pulse has a real envelope of any shape, lasts {low_ns} to {high_ns} ns on the 4 ns grid, with |amplitude| at most 1 and a tone at the coupler between {_mhz(tone_low)} and {_mhz(tone_high)}; SetClockFrequency, ShiftClockPhase and ResetClockPhase act on cN.cz between pulses, and ShiftClockPhase on a drive clock shifts the phase of the later gates of that shot. dc_currents runs the schedule at other coupler currents. Lab time: {cost.node_overhead:g} s, plus {cost.dc_settle:g} s per current with dc_currents, plus {cost.point_overhead*1e3:g} ms per shot of the schedule and current, plus duration times repetitions (and currents).
- Limits of the coupler experiments: a delay inside a shot is at most {delay_us:g} us; every acquisition is repeated {shots_low} to {shots_high} times (the schedule's repetitions times those of schedule.repeat blocks around it); at most {caps.shot_bins} values per request come back shot by shot (the acquisitions with average_segment_repetitions=False times their repetitions, counting every current); at most {LIMITS["max_grid_points"]} shots per request counting every current; coupler currents within +/- {bias*1e3:g} mA; more than {LIMITS["max_working_points"]} different flux tones in one request must span at most {_mhz(profile.gate_max_span_hz)}; at most {profile.gate_max_axis_points} different flux-pulse frequencies, amplitudes or durations per request. Without dc_currents a request runs at the committed parking current, which is 0 A until one is committed.
- What is not simulated is refused, never approximated: two couplers driven in one schedule (each coupler is simulated in its own isolated cell with its two qubits), a microwave pulse that is not a gate outside the spectroscopy experiments, overlapping pulses on one line, a gate during a flux pulse, a gate after the readout has started, more than two excitations in the cell while it evolves, a gate between two pulses or delays while two excitations may be present, and a voltage offset on the flux line.
- Size limits of one request: {caps.events} events, {caps.bins} acquisitions per repetition, {caps.repetitions} repetitions, waveforms of {caps.waveform_samples} samples, a schedule of {caps.schedule_ns/1e9:g} s per repetition, {caps.dc_values} currents.
{extra}
Units: SI base units throughout (seconds, hertz, amperes); amplitudes are normalized to the output range -1 to 1; gate angles and clock phases in degrees, committed local phases in radians.

Use only what you measure. Hidden device parameters are never available.
"""


def first_message(state: dict) -> str:
    """The first user message: the lab's public state at the start of the episode."""
    import json
    shown = {key: state[key] for key in ("qubits", "couplers", "design_frequencies_hz", "design_uncertainty_hz",
                                         "committed_frequencies_hz", "lo_hz", "if_limit_hz", "committed", "bias_limits_a",
                                         "f_star", "budget_s", "max_turns", "max_requests")}
    return ("The lab is ready. Its state, as lab.state() returns it:\n" + json.dumps(shown, indent=1)
            + "\n\nReply with Python code in one ```python block.")


__all__ = ["first_message", "system_prompt"]
