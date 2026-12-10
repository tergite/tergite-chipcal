"""Single-shot readout of prepared states. Experiment "gates".

average_segment_repetitions=False keeps every repetition instead of their mean: the result then holds
(acquisitions per repetition) x (repetitions) values, repetition by repetition, with the extra coordinate
"repetition". Rxy12 is the lab's gate on the 1-2 transition; it exists in the interpreter without an import.
"""
from qblox_scheduler import Measure, Reset, Schedule, X

coupler = next(iter(lab.couplers))
control, target = lab.couplers[coupler]

schedule = Schedule("single shots", repetitions=512)
for state in (0, 1, 2):                                        # a Python loop adds the operations one by one
    schedule.add(Reset(control, target))
    if state >= 1:
        first = schedule.add(X(control))
        schedule.add(X(target), ref_op=first, ref_pt="start")
    if state == 2:
        first = schedule.add(Rxy12(180, 0, control))
        schedule.add(Rxy12(180, 0, target), ref_op=first, ref_pt="start")
    schedule.add(Measure(control, target, coords={"state": state}, average_segment_repetitions=False))

result = lab.run(schedule, "gates", coupler=coupler)
for qubit in (control, target):
    shots = result[qubit]                                      # 3 x 512 complex values
    for state in (0, 1, 2):
        cloud = shots.values[shots["state"].values == state]
        print(f"{qubit} prepared in |{state}>: mean {complex(cloud.mean()):.4f}, spread {np.abs(cloud - cloud.mean()).mean():.4f}")
