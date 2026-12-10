"""A pulse on the coupler's flux line, swept in frequency and duration. Experiment "gates".

Each shot: a reset, gates that prepare the two qubits, one flux pulse, and one readout of both qubits. The flux
line's clock is "<coupler>.cz"; it is not in the device, so the schedule gets it as a ClockResource. The tone
that reaches the coupler is 4.4e9 Hz minus the clock frequency, so the loop runs over the clock frequency:
the compiler takes a loop variable as it is, but not arithmetic on one in SetClockFrequency
(frequency=4.4e9 - tone is refused unless the loop is given strategy=LoopStrategy.UNROLLED).
"""
from qblox_scheduler import (ClockResource, DType, Measure, Reset, Schedule, SetClockFrequency, SoftSquarePulse, X,
                             arange, linspace)

coupler = next(iter(lab.couplers))
control, target = lab.couplers[coupler]
clock = f"{coupler}.cz"
tones, durations = 11, 10

schedule = Schedule("flux pulse sweep", repetitions=128)
schedule.add_resource(ClockResource(name=clock, freq=4.4e9 - 300e6))
with schedule.loop(linspace(4.4e9 - 290e6, 4.4e9 - 310e6, tones, dtype=DType.FREQUENCY)) as f:       # tones 290 to 310 MHz
    with schedule.loop(arange(40e-9, 440e-9, 40e-9, dtype=DType.TIME)) as duration:
        schedule.add(Reset(control, target))
        first = schedule.add(X(control))
        schedule.add(X(target), ref_op=first, ref_pt="start")              # both gates start together
        schedule.add(SetClockFrequency(clock=clock, frequency=f))
        schedule.add(SoftSquarePulse(amplitude=0.2, duration=duration, port=f"{coupler}:fl", clock=clock))
        schedule.add(Measure(control, target, coords={"clock_frequency": f, "duration": duration}))

result = lab.run(schedule, "gates", coupler=coupler)           # at the committed parking current
for qubit in (control, target):
    grid = result[qubit].values.reshape(tones, durations)      # the outer loop first
    print(qubit, "spread of |I + 1j*Q| over the grid:", np.ptp(np.abs(grid)))
print("tones [Hz]:", 4.4e9 - result[control]["clock_frequency"].values.reshape(tones, durations)[:, 0])
print("durations [s]:", result[control]["duration"].values.reshape(tones, durations)[0])
