"""Pulsed spectroscopy of one qubit of a coupler, at several coupler currents. Experiment "spectroscopy".

Each shot: a reset, one soft-square pulse on the qubit's drive line, and a readout of both qubits that starts
when the pulse ends. dc_currents runs the same schedule once per coupler current and returns a list of datasets.
"""
from qblox_scheduler import DType, Measure, Reset, Schedule, SetClockFrequency, SoftSquarePulse, linspace

coupler = next(iter(lab.couplers))
control, target = lab.couplers[coupler]
qubit, clock = target, f"{target}.01"
f01 = device.get_element(qubit).clock_freqs.f01                # the committed value

schedule = Schedule("pulsed spectroscopy", repetitions=128)
with schedule.loop(linspace(f01 - 8e6, f01 + 8e6, 41, dtype=DType.FREQUENCY)) as f:
    schedule.add(Reset(control, target))
    schedule.add(SetClockFrequency(clock=clock, frequency=f))
    schedule.add(SoftSquarePulse(amplitude=0.003, duration=6e-6, port=f"{qubit}:mw", clock=clock))
    schedule.add(Measure(control, target, coords={"frequency": f}))

currents = np.linspace(-200e-6, 200e-6, 5)                     # coupler bias [A]
results = lab.run(schedule, "spectroscopy", coupler=coupler, dc_currents=currents)
for current, result in zip(currents, results):
    trace = result[qubit]
    away = np.abs(trace.values - np.median(trace.values))
    print(f"{current*1e6:+7.1f} uA: largest response at {trace['frequency'].values[np.argmax(away)]:.6e} Hz")
