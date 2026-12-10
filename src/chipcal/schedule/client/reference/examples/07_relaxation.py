"""A pi pulse, a swept wait and a readout. Experiment "relaxation".

A loop over DType.TIME changes how long the schedule is; the compiler writes such a loop out, which is fine.
"""
from qblox_scheduler import DType, IdlePulse, Measure, Reset, Schedule, X, linspace

coupler = next(iter(lab.couplers))
control, target = lab.couplers[coupler]

schedule = Schedule("relaxation", repetitions=128)
with schedule.loop(linspace(4e-6, 204e-6, 21, dtype=DType.TIME)) as delay:
    schedule.add(Reset(control, target))
    schedule.add(X(target))
    schedule.add(IdlePulse(delay))
    schedule.add(Measure(control, target, coords={"delay": delay}))

result = lab.run(schedule, "relaxation", coupler=coupler)
decay = result[target]
print("delays [s]:", decay["delay"].values)
print("|I + 1j*Q|:", np.round(np.abs(decay.values), 4))
