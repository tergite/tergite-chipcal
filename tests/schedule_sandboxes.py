"""The sandboxes the tests can use on this machine, and small pieces for tests that run code in one.

A test that needs a sandbox is skipped where none can be started: the client's virtual environment
(``python -m chipcal.schedule.sandbox setup``) and bubblewrap or docker are optional.
"""
import functools
import json
import math

import numpy as np
import pytest

from chipcal.core.actions import axis_values
from chipcal.schedule import plan as planmod
from chipcal.schedule import sandbox
from chipcal.sim.multimode import MultimodeSettings

QUICK = sandbox.Limits(start_s=120, cpu_s=4, wall_s=8, output_chars=4000)
ROOMY = sandbox.Limits(start_s=120, cpu_s=120, wall_s=300)
PROVIDERS = ("bubblewrap", "docker")
TRANSITION_OF = {node: transition for transition, node in planmod.NODE_OF.items()}


@functools.lru_cache(maxsize=None)
def _found(name):
    try:
        return sandbox.provider(name)
    except sandbox.SandboxUnavailable as problem:
        return problem


def provider(name=None, guidance="none"):
    """The provider called ``name`` (any that works when None), or skip the test. With ``guidance`` "full" it
    must also hold the reference material (``python -m chipcal.schedule.sandbox reference``)."""
    found = _found(name)
    if isinstance(found, Exception):
        pytest.skip(f"no {name or 'client'} sandbox on this machine: {found}")
    try:
        found.material(guidance)
    except sandbox.SandboxUnavailable as problem:
        pytest.skip(f"no reference material in the {found.name} sandbox on this machine: {problem}")
    return found


def guided(name=None):
    """A provider whose sandbox holds the reference material, for episodes at guidance "full"; or skip the test."""
    return provider(name, "full")


def run(box, session, code):
    """One turn that runs ``code``; returns the execution."""
    session.begin_turn()
    execution = box.execute(code, session.handle, session.state)
    session.end_turn(execution.status)
    return execution


def node_spec(lab, action, config):
    """A node action of the JSON interface with every axis written out, for ``schedule_qblox_nodes.py``."""
    node, sw = action["node"], action.get("sweeps", {})
    spec = {"node": node, "shots": int(action.get("shots", 128))}
    if "qubit" in action:
        transition = TRANSITION_OF[node]
        center, span, count = sw["frequencies"]
        rows = None if transition == "readout" else [float(a) for a in lab.discovery.spec_amplitudes(transition)]
        return {**spec, "qubit": action["qubit"], "transition": transition, "amplitudes": rows,
                "frequencies": [float(x) for x in np.linspace(center - span/2, center + span/2, count)]}
    cell = action["coupler"]
    control, target = lab.couplers[cell]
    spec["coupler"] = cell

    def values(key):
        return [float(x) for x in axis_values(sw[key])]
    if "dc_currents" in sw:
        spec["dc"] = values("dc_currents")
    if node.endswith("spectroscopy"):
        settings = MultimodeSettings()
        spec.update(frequencies=values("qubit_frequencies"), qubit=(control, target)[int(sw.get("drive_qubit", 0))],
                    transition=int(sw.get("transition", 1)),
                    duration=float(sw.get("spec_pulse_duration", settings.pulse_duration)),
                    amplitude=float(sw.get("spec_pulse_amplitude", settings.pulse_amplitude)))
    elif node == "cz_parametrization":
        spec.update(frequencies=values("cz_pulse_frequencies"), amplitudes=values("cz_pulse_amplitudes"),
                    duration=float(sw.get("cz_pulse_duration", 280e-9)))
    elif node == "cz_chevron":
        spec.update(frequencies=values("cz_pulse_frequencies"), durations=values("cz_pulse_durations"),
                    amplitude=float(sw.get("cz_pulse_amplitude", config.get("cz_pulse_amplitude"))))
    elif node == "cz_calibration":
        spec.update(points=[[float(f), float(d)] for f, d in sw["working_points"]],
                    phases=[float(x) for x in axis_values(sw.get("ramsey_phases", (0., 360., 25)))],
                    amplitude=float(config["cz_pulse_amplitude"]))
    elif node == "cz_local_phases":
        spec.update(phases=[float(x) for x in axis_values(sw.get("local_phases", (0., 360., 25)))],
                    frequency=float(config["cz_pulse_frequency"]), duration=float(config["cz_pulse_duration"]),
                    amplitude=float(config["cz_pulse_amplitude"]))
    elif node == "qubit_t1":
        spec.update(delays=values("delays"))
    elif node == "qubit_ramsey":
        delays = values("delays")
        spec.update(delays=delays, phases=[math.fmod(-360*float(sw.get("ramsey_detuning", 1e6))*d, 360.0) for d in delays])
    return spec


def node_call(spec) -> str:
    """The code that runs one node's schedule in a sandbox that has executed the fixture file."""
    return f"run_node({json.dumps(json.dumps(spec))})"
