"""The reference policy of the schedule protocol: the scripted bring-up, speaking protocol requests only.

A test fixture; it runs outside the sandbox. The calibration logic is ``chipcal.baselines.scripted`` unchanged.
What changes is everything it stands on: ``ProtocolLab`` gives that routine the few things it asks of an
environment, and gets every one of them from the lab's replies to JSON request lines.

* A measurement is the event list of a node (``chipcal.schedule.node_events``), sent as a ``run`` request that asks
  for every acquisition shot by shot. What comes back is the I/Q value of each shot and nothing else: no states, no
  counts, no fit, no analysis.
* Its own readout calibration turns that into what the analysis code reads. The shots of the prepared states 0, 1
  and 2 give a qubit's three pointer positions, and every later shot is counted for the nearest of the three. A
  node makes its counts the same way.
* A request with more single shots than the lab returns is sent averaged instead. An average is a mixture of the
  three positions, and solving for the weights gives the populations. That takes three numbers from two quadratures
  and their sum, and the middle position lies near the line through the other two, so the estimate is noisier than
  counting shots. With its default settings the routine's sweeps all fit, and none needs it.
* A first-light scan is analysed with ``one_qubit_discovery.analyze`` on the policy's own estimate of the noise.
* Commits, benchmarks and the stop are protocol requests. The public state comes from ``state`` requests.

The numbers it reads besides replies are public constants: the measurement profile, the first-light settings and
the cost model that the system prompt quotes.
"""
import json
from types import SimpleNamespace

import numpy as np
import xarray as xr

from chipcal.baselines.scripted import ScriptedChainAgent
from chipcal.core.config import CommittedConfig
from chipcal.envs import one_qubit_discovery
from chipcal.schedule import events as ev
from chipcal.schedule import node_events
from chipcal.schedule import plan as planmod
from chipcal.sim.measurement_profile import default_profile

TRANSITION_KEY = {"readout": "ro", "f01": "01", "f12": "12"}


def records(listing, bins) -> dict:
    """{qubit: complex array} of a reply's bins, in the node's shape. Single-shot bins add a last axis of shots."""
    out = {}
    for channel, qubit in enumerate(listing.qubits):
        rows = [sorted((b[1], b[2], b[3]) for b in one if b[0] == channel) for one in bins]
        values = np.array([[np.asarray(i) + 1j*np.asarray(q) for _, i, q in row] for row in rows])
        out[qubit] = values.reshape(*listing.shape, *values.shape[2:])
    return out


def noise_of(signal) -> float:
    """The noise of a scan from the scan itself: the spread of point-to-point differences, which a line that is
    many points wide hardly moves."""
    steps = np.diff(np.atleast_2d(signal), axis=-1).ravel()
    return float(1.4826*np.median(np.abs(steps - np.median(steps)))/np.sqrt(2))


class ProtocolLab:
    """What ``ScriptedChainAgent`` asks of an environment, served by protocol requests alone.

    ``exchange(*requests) -> replies`` runs one turn; ``state`` is the public state the first message shows."""

    def __init__(self, exchange, state: dict):
        self._exchange = exchange
        self._terminated = False
        self.last_raw_result = None
        self.centres = {}                         # qubit -> its three pointer positions (complex), once calibrated
        self.shot_cap = ev.CAPS.shot_bins         # the single-shot values one request may return
        self.requests = []                        # (kind, node or op) of every request sent, for the tests
        self.lo = dict(state["lo_hz"])            # where this policy wants the LOs; a run request carries them
        self.benchmarks = [None]*len(state["couplers"])
        self.measurement_profile = default_profile()
        self._settings = one_qubit_discovery.DiscoverySettings()
        self._update(state)
        self.observation = self._observation(None)

    # ------------------------------------------------------------------ what the routine reads
    @property
    def _env(self):
        return self                               # the "inner" environment: configs, benchmarks, f_star, the profile

    def _update(self, state):
        self.public = state
        self.turn, self.max_turns = int(state["turn"]), int(state["max_turns"])
        self.f_star = float(state["f_star"])
        self.n_couplers = len(state["couplers"])
        self.configs = [CommittedConfig(**state["committed"][c["label"]]) for c in state["couplers"]]
        committed = state["committed_frequencies_hz"]
        self._ctx_raw = {"couplers": state["couplers"],
                         "clock_freqs:f01": {q: v["f01"] for q, v in committed.items() if "f01" in v},
                         "clock_freqs:f12": {q: v["f12"] for q, v in committed.items() if "f12" in v}}

    def _label_index(self, label):
        labels = [c["label"] for c in self.public["couplers"]]
        return labels.index(label) if label in labels else None

    def _observation(self, analysis):
        limit = float(self.public["if_limit_hz"])
        context = {"discovery": {"ready": bool(self.public["discovery_complete"]),
                                 "design_frequencies_hz": self.public["design_frequencies_hz"],
                                 "signed_if_limits_hz": [-limit, limit],
                                 # one readout module, with its own LO, per qubit
                                 "readout_feedlines": {f"readout:{q}": [q] for q in self.public["qubits"]}}}
        return SimpleNamespace(context=context, last_analysis=analysis)

    def lab(self) -> planmod.Lab:
        """The public lab state, as the node lists need it."""
        state = self.public
        clocks = {f"{q}.{TRANSITION_KEY[key]}": float(hz) for q, found in state["committed_frequencies_hz"].items()
                  for key, hz in found.items()}
        return planmod.Lab(
            qubits=tuple(state["qubits"]), couplers={c["label"]: (c["control"], c["target"]) for c in state["couplers"]},
            clocks=clocks, lo=dict(self.lo), parking={c: v["parking_current"] for c, v in state["committed"].items()},
            ready=bool(state["discovery_complete"]), if_limit_hz=float(state["if_limit_hz"]),
            discovery=self._settings, profile=self.measurement_profile)

    def score(self):
        return None                               # the score is the lab's; this side never sees it

    # ------------------------------------------------------------------ one action, one turn
    def _turn(self, request):
        self.requests.append((request["op"], request.get("node")))
        wire = {key: value for key, value in request.items() if key != "node"}
        reply, state = self._exchange(wire, {"op": "state"})
        if state.get("ok"):
            self._update(state)
        if reply.get("ended") or state.get("ended"):
            self._terminated = True
        return reply

    def _outcome(self, reply, analysis=None, dataset=None, **info):
        if not reply.get("ok"):
            info["invalid"] = [reply.get("error", "refused")]
        self.last_raw_result = SimpleNamespace(info=info, dataset=dataset)
        return SimpleNamespace(terminated=self._terminated, truncated=False, info=info,
                               observation=self._observation(analysis))

    def step(self, action, **_):
        if self._terminated:
            return self._outcome({"ok": False, "error": "the episode is over"})
        if "configure_lo" in action:
            self.lo[action["configure_lo"]["channel"]] = float(action["configure_lo"]["frequency_hz"])
            return self._outcome({"ok": True})
        if action.get("stop"):
            return self._outcome(self._turn({"op": "stop"}))
        if "commit_frequency" in action:
            value = action["commit_frequency"]
            return self._outcome(self._turn({"op": "commit_frequency", "qubit": action["qubit"],
                                             "transition": value["transition"], "frequency_hz": float(value["frequency_hz"])}))
        if "commit" in action:
            value = action["commit"]
            reply = self._turn({"op": "commit", "coupler": action["coupler"], "param": value["param"], "value": float(value["value"])})
            self._stale(reply)
            return self._outcome(reply)
        if action.get("benchmark"):
            reply = self._turn({"op": "benchmark", "coupler": action["coupler"]})
            if reply.get("ok"):
                self.benchmarks[self._label_index(action["coupler"])] = SimpleNamespace(f_lcb=reply.get("F_lcb"))
            return self._outcome(reply, **{key: reply[key] for key in ("F_hat", "F_sigma", "F_lcb") if key in reply})
        return self._measure(action)

    def _stale(self, reply):
        for label in reply.get("benchmarks_invalidated", []):
            self.benchmarks[self._label_index(label)] = None

    # ------------------------------------------------------------------ measurements
    def _run(self, action, config=None, single_shots=False):
        """(node list, reply) of one node action; the list is None when this side could not even write it."""
        try:
            listing = node_events.node_list(self.lab(), action, config)
        except (ValueError, KeyError, TypeError, ev.Rejected) as problem:
            return None, {"ok": False, "error": f"no event list: {problem}"}
        if single_shots:
            self._shot_by_shot(listing.doc)
        reply = self._turn({"op": "run", "events": listing.doc, "node": action["node"]})
        if reply.get("ok"):
            self.lo.update(listing.doc["settings"]["lo_hz"])
        return listing, reply

    def _shot_by_shot(self, doc):
        """Ask for every acquisition of ``doc`` shot by shot, unless that is more than the lab returns."""
        acquisitions = [event for event in doc["events"] if event["op"] == "acquire"]
        passes = max((len(currents) for currents in doc["settings"].get("dc_a", {}).values()), default=1)
        if len(acquisitions)*int(doc["repetitions"])*passes <= self.shot_cap:
            for event in acquisitions:
                event["bin_mode"] = "append"

    def _measure(self, action):
        if "qubit" in action:
            return self._scan(action)
        if action["node"] != "readout_calibration" and not self.centres:
            self._calibrate(action["coupler"])
        index = self._label_index(action["coupler"])
        listing, reply = self._run(action, self.configs[index].as_dict(), single_shots=True)
        if listing is None or not reply.get("ok"):
            return self._outcome(reply)
        found, shots = records(listing, reply["bins"]), int(action["shots"])
        single = all(values.ndim > len(listing.shape) for values in found.values())
        means = {qubit: values.mean(axis=-1) if single else values for qubit, values in found.items()}
        if action["node"] == "readout_calibration":
            self.centres.update(means)
        data = {}
        for qubit, values in found.items():
            counts = self.counts(qubit, values) if single else self.populations(qubit, values)*shots
            data[f"y_{qubit}"] = (("state", *listing.axes), np.moveaxis(counts, -1, 0))
            data[f"iq_{qubit}"] = ((*listing.axes, "quadrature"), np.stack((means[qubit].real, means[qubit].imag), -1))
        attrs = {"node": action["node"], "shots": shots}
        if action["node"] == "cz_calibration":
            points = action["sweeps"]["working_points"]
            attrs.update(wp_frequencies=[float(f) for f, _ in points], wp_durations=[float(d) for _, d in points])
        dataset = xr.Dataset(data, coords={"state": [0, 1, 2], **listing.axes, "quadrature": [0, 1]}, attrs=attrs)
        return self._outcome(reply, dataset=dataset)

    def _calibrate(self, coupler):
        """This policy's own readout calibration: the three pointer positions of both qubits of ``coupler``."""
        listing, reply = self._run({"coupler": coupler, "node": "readout_calibration", "sweeps": {}, "shots": 1024},
                                   single_shots=True)
        if listing is not None and reply.get("ok"):
            found = records(listing, reply["bins"])
            self.centres.update({qubit: values.mean(axis=-1) if values.ndim > len(listing.shape) else values
                                 for qubit, values in found.items()})

    def counts(self, qubit, shots):
        """Single shots to the counts of 0, 1 and 2: a shot counts for the nearest calibrated position."""
        nearest = np.abs(shots[..., None] - self.centres[qubit]).argmin(axis=-1)
        return np.stack([(nearest == state).sum(axis=-1) for state in range(3)], axis=-1)

    def populations(self, qubit, means):
        """Averaged I/Q to the populations of 0, 1 and 2: the weights that mix the three calibrated positions
        into each average (two quadratures and the sum of the weights make three equations). The fallback of a
        request too large for single shots."""
        centres = self.centres[qubit]
        mixing = np.array([centres.real, centres.imag, np.ones(3)])
        observed = np.stack((means.real, means.imag, np.ones(means.shape)), -1)
        return observed @ np.linalg.inv(mixing).T

    def _scan(self, action):
        listing, reply = self._run(action)
        if listing is None or not reply.get("ok"):
            return self._outcome(reply)
        signal = listing.arrays(reply["bins"])[action["qubit"]].real
        dataset = xr.Dataset({"signal": (tuple(listing.axes), signal)}, coords=listing.axes,
                             attrs=dict(node=action["node"], qubit=action["qubit"], shots=int(action["shots"]),
                                        noise_sigma=noise_of(signal), discovery=True))
        return self._outcome(reply, analysis=one_qubit_discovery.analyze(dataset), dataset=dataset)


def lines(session):
    """One turn of JSON lines to ``session`` and back: the only way the policy reaches the lab."""
    def exchange(*requests):
        session.begin_turn()
        replies = [json.loads(session.handle_line(ev.dumps(request))) for request in requests]
        session.end_turn()
        return replies
    return exchange


def run_reference(tier, seed, **agent_kwargs) -> dict:
    """The reference policy on one chip: the lab's score, and what the policy logged."""
    from chipcal.schedule.runner import make_env
    from chipcal.schedule.session import Session
    session = Session(make_env(tier, seed))
    lab = ProtocolLab(lines(session), json.loads(ev.dumps(session.state())))
    agent = ScriptedChainAgent(lab, **agent_kwargs)
    agent.run(lab.observation)
    session.finish()
    return {**session.score(), "events": agent.log.events, "requests": lab.requests}
