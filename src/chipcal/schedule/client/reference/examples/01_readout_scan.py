"""A readout scan of one qubit. Experiment "discovery".

Each point is one 2 us readout tone with its acquisition, and lasts 20 us in all. The readout clock is swept
inside a real-time loop; the loop variable goes into the acquisition's coords, so the result has one value per
frequency and carries the frequencies as a coordinate.
"""
from qblox_scheduler import DType, IdlePulse, Measure, Schedule, SetClockFrequency, linspace

qubit = lab.qubits[0]
center = device.get_element(qubit).clock_freqs.readout         # the design value until one is committed
lab.set_lo(f"readout:{qubit}", center)                         # every tone must stay in the band around its LO

schedule = Schedule("readout scan", repetitions=256)
with schedule.loop(linspace(center - 40e6, center + 40e6, 81, dtype=DType.FREQUENCY)) as f:
    schedule.add(IdlePulse(18e-6))
    schedule.add(SetClockFrequency(clock=f"{qubit}.ro", frequency=f))
    schedule.add(Measure(qubit, coords={"frequency": f}))

result = lab.run(schedule, "discovery")                        # an xarray.Dataset
trace = result[qubit]                                          # complex I + 1j*Q, one value per frequency
frequency = trace["frequency"].values
magnitude = np.abs(trace.values)
away = np.abs(magnitude - np.median(magnitude))
print("lab time of this run:", lab.last_reply["lab_time_s"], "s")
print("largest deviation from the median:", frequency[np.argmax(away)], "Hz,", away.max()/np.median(magnitude), "of it")
