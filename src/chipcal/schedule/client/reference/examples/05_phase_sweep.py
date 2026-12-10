"""Two half-pi pulses with a swept phase of the second one, with a wait between them. Experiment "gates".

Gate angles are in degrees. A loop over DType.PHASE gives the phase of Rxy; a loop over DType.TIME would give
the wait. ShiftClockPhase(phase_shift=..., clock="<qubit>.01") shifts the phase of all later gates of the shot.
"""
from qblox_scheduler import DType, IdlePulse, Measure, Reset, Rxy, Schedule, X90, linspace

coupler = next(iter(lab.couplers))
control, target = lab.couplers[coupler]

schedule = Schedule("phase sweep", repetitions=128)
with schedule.loop(linspace(0, 330, 12, dtype=DType.PHASE)) as phase:
    schedule.add(Reset(control, target))
    schedule.add(X90(target))
    schedule.add(IdlePulse(200e-9))
    schedule.add(Rxy(90, phase, target))
    schedule.add(Measure(control, target, coords={"phase": phase}))

result = lab.run(schedule, "gates", coupler=coupler)
fringe = result[target]
print("phases [deg]:", fringe["phase"].values)
print("I:", np.round(fringe.values.real, 4))
print("Q:", np.round(fringe.values.imag, 4))
