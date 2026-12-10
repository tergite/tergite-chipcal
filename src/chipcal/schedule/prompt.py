"""What the model is told on the code interface: the task, the instruments and the pinned API.

Like the JSON interface's raw prompt, this text describes what exists and what it does. It holds no calibration
strategy and no node recipe: which schedules to write, in which order, and how to read their data is the task.
Every number in it comes from the environment's public limits, so the text cannot drift from the code.
"""
from __future__ import annotations

from chipcal.core.actions import LIMITS
from chipcal.envs.env import CostModel
from chipcal.envs.one_qubit_discovery import DiscoverySettings
from chipcal.schedule import events as ev
from chipcal.schedule import plan as planmod
from chipcal.schedule import session as sessionmod
from chipcal.schedule.sandbox import Limits, pins
from chipcal.sim.measurement_profile import default_profile


def _mhz(hz):
    return f"{hz/1e6:g} MHz"


def system_prompt(max_turns: int = 150, limits: Limits = Limits(), code_chars: int = 20_000) -> str:
    """The system prompt of the code interface."""
    versions, cost, profile, discovery, caps = pins(), CostModel(), default_profile(), DiscoverySettings(), ev.CAPS
    gate, reset = planmod.GATE_NS, planmod.RESET_MIN_NS
    low_ns, high_ns = (round(x*1e9) for x in LIMITS["duration"])
    tone_low, tone_high = LIMITS["drive_frequency"]
    shots_low, shots_high = LIMITS["shots"]
    bias = LIMITS["dc_current"][1]
    delay_us = LIMITS["relax_delay"][1]*1e6
    amps = discovery.spec_amplitudes("f01")
    amps12 = discovery.spec_amplitudes("f12")
    return f"""You are calibrating every CZ coupler of a simulated superconducting-qubit chip by writing Python code that runs pulse schedules in a lab.

OBJECTIVE AND SCORE: the episode ends when your code calls lab.stop(), at the reply cap, or when the lab-time budget runs out. The environment then runs one final interleaved randomized benchmark of every coupler's final committed gate at the final bias currents, and the score is the MINIMUM over couplers of those fitted fidelities. A gate whose final benchmark is not identifiable (survival at the 1/4 floor) scores 0.25; a coupler with an incomplete configuration scores 0. Only committed values are scored: nothing your code measures, computes or prints enters the score, and your own benchmarks during the episode are measurements for you. The chip counts as calibrated when every coupler reaches f_star.

HOW A TURN WORKS: each reply must contain one fenced code block that starts with ```python (if there are several, the last one runs; at most {code_chars} characters). It is executed in a Python interpreter that stays alive between your replies, so variables, functions and imports persist. You get back what the code printed (at most {limits.output_chars} characters; the value of a final bare expression is printed too) and one status line with the lab time and replies left. A reply without a code block uses up a turn. You have at most {max_turns} replies; one execution may send at most {sessionmod.REQUESTS_PER_TURN} lab requests ({sessionmod.REQUESTS_PER_TURN_CAP*max_turns} in the episode), use {limits.cpu_s:g} s of CPU time and {limits.wall_s:g} s of wall time (the lab's own time not counted) and {limits.memory_bytes >> 30} GiB of memory. Code that runs past a limit or kills the interpreter is stopped and the interpreter restarts empty; the lab keeps its state. The sandbox has no network and holds only Python and its packages.

SOFTWARE: Python with quantify-scheduler {versions.get("quantify-scheduler", "?")}, qblox-instruments {versions.get("qblox-instruments", "?")}, quantify-core {versions.get("quantify-core", "?")}, qcodes {versions.get("qcodes", "?")}, numpy, scipy and xarray. Use the argument names of exactly these versions; later releases (qblox-scheduler) name the same arguments differently. Useful imports:
  from quantify_scheduler import Schedule
  from quantify_scheduler.enums import BinMode
  from quantify_scheduler.resources import ClockResource
  from quantify_scheduler.operations.gate_library import Measure, Reset, Rxy, X, X90, Y, Y90
  from quantify_scheduler.operations.pulse_library import (IdlePulse, SetClockFrequency, ShiftClockPhase, ResetClockPhase, SquarePulse, SoftSquarePulse, DRAGPulse, RampPulse, NumericalPulse, VoltageOffset)
  from quantify_scheduler.operations.control_flow_library import LoopOperation
Two objects already exist in the interpreter, lab and device, and one gate class, Rxy12.

THE INSTRUMENTS:
- device is a quantify_scheduler QuantumDevice with one BasicTransmonElement per qubit ("q0", "q1", ...). The clocks qN.ro, qN.01 and qN.12 hold the committed frequencies, and the design frequencies where nothing is committed yet. Design frequencies are uncertain estimates (within about +/- {_mhz(discovery.design_bound_hz)}), not calibrated values.
- Lines: the drive line of a qubit is port "qN:mw" (clocks "qN.01", "qN.12"), its readout line is port "qN:res" (clock "qN.ro"), and the flux line of a coupler is port "cN:fl" with the clock "cN.cz", which you add to a schedule yourself: schedule.add_resource(ClockResource(name="c0.cz", freq=...)). The flux line passes a {planmod.DOWNCONVERT_HZ/1e9:g} GHz down-conversion stage: the tone that reaches the coupler has the frequency {planmod.DOWNCONVERT_HZ/1e9:g}e9 Hz minus the clock frequency.
- Every line has its own Qblox RF module and LO. lab.lo maps "readout:qN", "drive:qN" and "flux:cN" to the LO frequency [Hz], and lab.set_lo(output, hz) changes one. A readout or drive tone must lie within +/- {_mhz(discovery.max_if_hz)} of its LO, a flux-line clock within +/- {_mhz(profile.nco_limit_hz)} of its LO. An LO that a run moves costs {planmod.LO_CHANGE_S:g} s of lab time.
- Gates: Rxy(theta, phi, qubit) and X, X90, Y, Y90 rotate the 0-1 transition; Rxy12(theta, phi, qubit) rotates the 1-2 transition (angles in degrees). A gate lasts {gate} ns. The lab's single-qubit gates are ideal and run at the committed frequencies; a gate on a clock that is not at its committed frequency is refused.
- Measure(*qubits, acq_index=i, bin_mode=BinMode.AVERAGE or BinMode.APPEND) plays a 2 us readout tone and integrates it (acquisition channel N for qubit qN). Reset(*qubits) waits {reset/1000:g} us for the qubits to relax; that is the shortest reset the lab accepts.
- The lab returns integrated I/Q values and nothing else: no state labels, no fits, no plots. The readout response of a qubit depends on its state (|0>, |1> or |2>).

THE LAB OBJECT:
- lab.qubits, lab.couplers ({{coupler: (control qubit, target qubit)}}; the control is the qubit with the higher f01).
- lab.run(schedule, experiment, coupler=None, dc_currents=None) compiles the schedule with the Qblox backend, runs it in the lab and returns the acquisitions exactly as InstrumentCoordinator.retrieve_acquisition() does: an xarray.Dataset with one complex variable (I + 1j*Q) per acquisition channel. With dc_currents (a list of coupler currents in A) the schedule runs once per current and a list of datasets is returned. lab.compile(schedule) and lab.events(schedule, experiment, ...) cost nothing.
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
- Limits of the coupler experiments: a delay inside a shot is at most {delay_us:g} us; every acquisition is repeated {shots_low} to {shots_high} times (schedule repetitions times loop repetitions); at most {caps.shot_bins} values per request come back shot by shot (the acquisitions with BinMode.APPEND times their repetitions, counting every current); at most {LIMITS["max_grid_points"]} shots per request counting every current; coupler currents within +/- {bias*1e3:g} mA; more than {LIMITS["max_working_points"]} different flux tones in one request must span at most {_mhz(profile.gate_max_span_hz)}; at most {profile.gate_max_axis_points} different flux-pulse frequencies, amplitudes or durations per request. Without dc_currents a request runs at the committed parking current, which is 0 A until one is committed.
- What is not simulated is refused, never approximated: two couplers driven in one schedule (each coupler is simulated in its own isolated cell with its two qubits), a microwave pulse that is not a gate outside the spectroscopy experiments, overlapping pulses on one line, a gate during a flux pulse, a gate after the readout has started, more than two excitations in the cell while it evolves, a gate between two pulses or delays while two excitations may be present, and a voltage offset on the flux line.
- Size limits of one request: {caps.events} events, {caps.bins} acquisitions per repetition, {caps.repetitions} repetitions, waveforms of {caps.waveform_samples} samples, a schedule of {caps.schedule_ns/1e9:g} s per repetition, {caps.dc_values} currents.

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
