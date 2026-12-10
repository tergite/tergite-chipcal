"""A two-tone scan of one qubit: drive frequency and drive amplitude. Experiment "discovery".

Each point is one long drive tone of constant amplitude followed by the readout tone. Two nested real-time
loops make the grid; both loop variables go into the coords. The readout clock stays at its committed value.

For the 1-2 transition use the clock "<qubit>.12", add X(qubit) right before the SetClockFrequency (and shorten
the idle by the gate's 40 ns), and take the amplitudes from the range the lab states for that transition.
"""
from qblox_scheduler import DType, IdlePulse, Measure, Schedule, SetClockFrequency, SquarePulse, linspace

qubit = lab.qubits[0]
clock = f"{qubit}.01"
center = device.get_element(qubit).clock_freqs.f01
lab.set_lo(f"drive:{qubit}", center)
amplitudes, frequencies = 3, 101

schedule = Schedule("drive scan", repetitions=256)
with schedule.loop(linspace(0.001, 0.008, amplitudes, dtype=DType.AMPLITUDE)) as a:
    with schedule.loop(linspace(center - 50e6, center + 50e6, frequencies, dtype=DType.FREQUENCY)) as f:
        schedule.add(IdlePulse(12e-6))
        schedule.add(SetClockFrequency(clock=clock, frequency=f))
        schedule.add(SquarePulse(amplitude=a, duration=6e-6, port=f"{qubit}:mw", clock=clock))
        schedule.add(Measure(qubit, coords={"amplitude": a, "frequency": f}))

result = lab.run(schedule, "discovery")
data = result[qubit]                                           # one value per point, the outer loop first
grid = data.values.reshape(amplitudes, frequencies)
frequency = data["frequency"].values.reshape(amplitudes, frequencies)[0]
for row, amplitude in zip(np.abs(grid), data["amplitude"].values.reshape(amplitudes, frequencies)[:, 0]):
    away = np.abs(row - np.median(row))
    print(f"amplitude {amplitude:g}: largest deviation at {frequency[np.argmax(away)]:.6e} Hz")
