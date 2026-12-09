"""Shared pieces of the schedule-protocol tests."""
import numpy as np

from chipcal import splits, tiers
from chipcal.core.actions import MeasureAction
from chipcal.core.config import CommittedConfig
from chipcal.envs import multimode_nodes
from chipcal.schedule import events as ev
from chipcal.schedule import executor, node_events
from chipcal.schedule import plan as planmod
from chipcal.schedule.plan import lab_of
from chipcal.sim.realism import parity_branches


def frozen_seeds(tier, count=3):
    return [chip["seed"] for chip in splits.benchmark(tier)[:count]]


def chip(tier, seed, **overrides):
    """A reset environment on one frozen chip."""
    env = tiers.make_env(tier, **overrides)
    env.reset(seed=seed, chain=tiers.sample(tier, seed).chain)
    return env


def cell_lab(chain_env, parking=None):
    """A lab for executor tests on an environment without discovery: any clocks will do, the executor rotates
    in the environment's own frames."""
    clocks, lo = {}, {}
    for n, qubit in enumerate(chain_env.qubit_labels()):
        clocks.update({f"{qubit}.ro": 6.6e9 + 1e8*n, f"{qubit}.01": 4.6e9 + 1e7*n, f"{qubit}.12": 4.4e9 + 1e7*n})
        lo.update({f"readout:{qubit}": 6.6e9 + 1e8*n, f"drive:{qubit}": 4.5e9 + 1e7*n})
    lo.update({f"flux:{coupler}": planmod.FLUX_LO_HZ for coupler in chain_env.coupler_labels()})
    lab = lab_of(chain_env, lo, clocks)
    if parking:
        lab.parking.update(parking)
    return lab


def config(parking):
    return CommittedConfig(parking_current=parking, cz_pulse_frequency=4.1e8, cz_pulse_amplitude=0.21, cz_pulse_duration=1.2e-7)


def node_populations(theta, k, action):
    """What ``multimode_nodes.run_node`` samples from: the node's populations, mixed over the parity branches."""
    act = MeasureAction(node=action["node"], sweeps=dict(action["sweeps"]), shots=action["shots"])
    branches = parity_branches(theta)
    _, pcs, pts, _, _ = multimode_nodes._populations(branches[0][1], k, act)
    if len(branches) > 1:
        pcs, pts = branches[0][0]*pcs, branches[0][0]*pts
        for weight, branch in branches[1:]:
            _, pc, pt, _, _ = multimode_nodes._populations(branch, k, act)
            pcs, pts = pcs + weight*pc, pts + weight*pt
    return pcs, pts


def list_populations(chain_env, coupler, action, k, text=False):
    """The same populations through the node's event list: (control, target) in the node's shape, and the plan."""
    label = chain_env.coupler_labels()[coupler]
    lab = cell_lab(chain_env, {label: k.parking_current})
    listing = node_events.node_list(lab, {**action, "coupler": label}, k.as_dict())
    doc = ev.parse(ev.dumps(listing.doc)) if text else listing.doc
    plan = planmod.build(doc, lab)
    pops, _ = executor.populations(plan, chain_env._theta(coupler), k.parking_current)
    out = []
    for role in (0, 1):
        mine = sorted((item.index, item.shot) for item in plan.bins if item.role == role)
        out.append(np.array([[pops[p, shot, role] for _, shot in mine] for p in range(len(plan.passes))])
                   .reshape(*listing.shape, 3))
    return out[0], out[1], plan


def gates_doc(lab, cell, points, shots=64, **top):
    """A small gates request built by hand: ``points`` is a list of callables that add one shot to the builder."""
    build = node_events._Build(lab, "gates", cell)
    for add in points:
        add(build)
    doc = build.doc(shots)
    doc.update(top)
    return doc
