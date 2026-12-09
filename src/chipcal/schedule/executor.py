"""Runs a plan on the simulated chip and fills its acquisition bins.

The physics is the nodes' physics, called the way the nodes call it:

* A flux pulse goes through the arithmetic of ``Cell.flux_pulse_many`` (the same time grid, step table, Strang
  split loss and frame removal), generalised only where a schedule can differ from a node: the envelope is the
  request's own waveform instead of the built-in soft square, and the carrier may start at a phase other than
  zero. With a soft-square waveform and zero phase it is that solver, number for number.
* A delay is ``Cell.idle``. A gate is an ideal rotation in the qubit's calibrated frame (``Cell.frame_energies``)
  and takes no time. Relaxation and spectroscopy call ``Cell.idle`` and ``Cell.spectroscopy_many`` as their
  nodes do, and a first-light scan runs ``OneQubitDiscovery.execute`` itself.
* With charge-parity splitting every shot sees one branch at random, so the populations are the branches'
  mixture, as in ``multimode_nodes.run_node``. The readout is the nodes' fixed dispersive model and classifier
  noise; the bins hold the integrated IQ of the simulated shots and nothing else.

``populations`` is deterministic and draws no random number. ``acquire`` draws the shots from the episode
generator, in a fixed order: control qubit then target qubit, and for each the DC passes in order and the bins
in schedule order, first the latent states and then the IQ noise, exactly as ``multimode_nodes._acquire`` draws
them. Everything that can fail is computed before the first draw.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from chipcal.envs.multimode_nodes import _iq_centers, _map
from chipcal.schedule.events import Rejected
from chipcal.schedule.plan import Plan, Relaxation, Spectroscopy
from chipcal.sim import physics, readout
from chipcal.sim.multimode import Cell, conjugate, pair_populations, rotation
from chipcal.sim.realism import parity_branches

FAILED = "the measurement returned no usable data at this setting (the lab time was spent)"


class Failed(Exception):
    """The lab ran the request and got no data. The request is charged in full; no random number was drawn.

    The message is the same for every cause, so it says nothing about the chip beyond the fact itself."""

    def __init__(self):
        super().__init__(FAILED)


def gate_matrix(level, theta, phi):
    """Ideal rotation of a qutrit: between |0> and |1> (level 1) or |1> and |2> (level 2)."""
    u = rotation(theta, phi)
    if level == 1:
        return u
    out = np.eye(3, dtype=complex)
    out[1:, 1:] = u[:2, :2]
    return out


def prepared(gates):
    """(control, target) qutrit state vectors after ``gates`` on the ground state."""
    state = [np.array([1, 0, 0], complex), np.array([1, 0, 0], complex)]
    for role, level, theta, phi in gates:
        state[role] = gate_matrix(level, theta, phi) @ state[role]
    return state


class _Pass:
    """One charge-parity branch of the cell at one DC current."""

    def __init__(self, theta, bias, parking):
        self.cell = cell = Cell(theta, bias)
        # Gates rotate in the calibrated frames, which were set at the committed current and stay there.
        fc, ft = (cell if bias == parking else Cell(theta, parking)).frame_energies()
        self.frame_hz = frame_hz = theta.f01_t
        self.local = fc*cell.basis[:, 0] + ft*cell.basis[:, 2] + frame_hz*cell.basis[:, 1]
        self._idle = {}
        self._gates = {}

    # ---------------------------------------------------------------- pieces
    def embed(self, vc, vt):
        cell = self.cell
        vector = np.zeros(cell.dim, complex)
        for i in range(3):
            for j in range(3):
                at = cell.index.get((i, 0, j))
                if at is not None:
                    vector[at] = vc[i]*vt[j]
        return vector

    def gate(self, role, level, theta, phi):
        """The gate on the cell's truncated space. Exact on states with at most one excitation."""
        key = (role, level, theta, phi)
        if key not in self._gates:
            cell, u, mode = self.cell, gate_matrix(level, theta, phi), 2*role
            g = np.zeros((cell.dim, cell.dim), complex)
            for column, state in enumerate(cell.basis):
                if state[mode] > 2:
                    g[column, column] = 1
                    continue
                for level_out in range(3):
                    out = state.copy()
                    out[mode] = level_out
                    row = cell.index.get(tuple(out))
                    if row is not None:
                        g[row, column] = u[level_out, state[mode]]
            self._gates[key] = g
        return self._gates[key]

    def idle(self, rho, ns):
        """``Cell.idle`` on a lab-frame state, returned in the dressed basis with the frame's idle phase removed."""
        cell, duration = self.cell, ns/1e9
        if ns not in self._idle:
            from scipy.linalg import expm
            from chipcal.sim.multimode import liouvillian
            self._idle[ns] = expm(liouvillian(cell.h0, cell.collapses)*duration).T
        rho = (rho.reshape(-1, cell.dim**2) @ self._idle[ns]).reshape(rho.shape)
        rho = conjugate(cell.dress.conj().T, rho)
        phase = np.exp(2j*np.pi*self.local*duration)
        return phase[:, None]*rho*phase.conj()[None, :]

    def flux(self, rho, samples, ns, frequencies, amplitudes, phases):
        """``Cell.flux_pulse_many(rho, frequencies, amplitudes, ns, rotating=True)`` for a sampled envelope and a
        carrier that starts at ``phases`` [rad]. One call is one solver batch."""
        cell = self.cell
        s, t = cell.settings, cell.theta
        duration = ns/1e9
        frequencies, amplitudes, phases = (np.asarray(x, float) for x in (frequencies, amplitudes, phases))
        batch = frequencies.size
        blocks = max(1, int(np.ceil(duration/s.dissipation_step)))
        dt = duration/blocks
        substeps = max(1, int(np.ceil(dt/min(s.max_step, 1/(s.carrier_samples*frequencies.max())))))
        tiny = dt/substeps
        centers = (np.arange(blocks*substeps)+.5)*tiny
        response = s.ac_gain*np.exp(-2j*np.pi*frequencies*s.ac_delay)/(1+2j*np.pi*frequencies*s.ac_lowpass_tau)
        count = len(samples)
        envelope = np.interp(centers, np.arange(count)*duration/count, samples)
        if t.dist_lowpass_tau > 0:
            from scipy.signal import lfilter
            decay = np.exp(-tiny/t.dist_lowpass_tau)
            envelope = lfilter([1-decay], [1, -decay], envelope)
        if t.dist_droop_amp and t.dist_droop_tau > 0:
            from scipy.signal import lfilter
            decay = np.exp(-tiny/t.dist_droop_tau)
            envelope -= t.dist_droop_amp*lfilter([1-decay], [1, -decay], envelope)
        frame_hz = self.frame_hz
        base = cell.h0 - frame_hz*cell.total
        bus0 = float(physics.omega_c(cell.flux, t))
        peak = float(np.max(abs(t.ac_flux_per_amp*amplitudes*response))*np.max(abs(envelope)))
        shifts = physics.omega_c(cell.flux + np.linspace(-peak, peak, 4097), t) - bus0
        grid, table = cell._step_table(base, tiny, float(shifts.min()), float(shifts.max()), bus0=bus0)
        dx = grid[1] - grid[0]
        exact_shift = not s.g_reference_hz > 0
        bus_number = np.diag(cell.n[1]).astype(float)
        rho = np.broadcast_to(rho, (batch, *rho.shape)).copy()
        for block in range(blocks):
            window = slice(block*substeps, (block+1)*substeps)
            carrier = np.real(response[:, None]*np.exp(2j*np.pi*frequencies[:, None]*centers[None, window]
                                                       + 1j*phases[:, None]))
            flux = cell.flux + t.ac_flux_per_amp*amplitudes[:, None]*envelope[None, window]*carrier
            shift = physics.omega_c(flux, t) - bus0
            index = np.clip(np.rint((shift - grid[0])/dx).astype(int), 0, len(grid) - 1)
            steps = table[index]
            if exact_shift:
                half = np.exp(-1j*np.pi*(shift - grid[index])[..., None]*tiny*bus_number)
                steps = half[..., :, None]*steps*half[..., None, :]
            else:
                position = np.clip((shift - grid[0])/dx, 0, len(grid) - 1 - 1e-9)
                lower = position.astype(int)
                weight = (position - lower)[..., None, None]
                steps = (1 - weight)*table[lower] + weight*table[lower + 1]
            u = cell._ordered_product(steps).reshape(batch, cell.dim, cell.dim)
            rho = cell.apply_damping(rho, dt/2)
            rho = u @ rho @ u.conj().swapaxes(-1, -2)
            rho = cell.apply_damping(rho, dt/2)
        phase = np.exp(2j*np.pi*(self.local - frame_hz*cell.basis.sum(axis=1))*duration)
        rho = conjugate(cell.dress.conj().T, rho)
        return phase[:, None]*rho*phase.conj()[None, :]

    # ---------------------------------------------------------------- kinds
    def gates(self, program, shots, waveforms):
        cell = self.cell
        if any(what == "flux" for what, _ in program.work) and (cell.settings.extra_modes or cell.settings.pulse_solver != "batched"):
            raise Rejected("flux pulses with a free waveform are not simulated in this lab's cell model")
        waveforms = [np.asarray(w, float) for w in waveforms]
        state = [None]*len(program.nodes)       # a prepared (vc, vt) pair, or a density matrix in the dressed basis

        def lab(node, start_ns):
            """The lab-frame state a step starts from."""
            value = state[node]
            if isinstance(value, tuple):
                vector = cell.dress @ self.embed(*value)
                return np.outer(vector, vector.conj())
            if start_ns:
                turn = np.exp(-2j*np.pi*self.local*(start_ns/1e9))
                value = turn[:, None]*value*turn.conj()[None, :]
            return conjugate(cell.dress, value)

        def keep(members, start_ns, results):
            turn = np.exp(2j*np.pi*self.local*(start_ns/1e9)) if start_ns else None
            for node, rho in zip(members, results):
                state[node] = rho if turn is None else turn[:, None]*rho*turn.conj()[None, :]

        for what, members in program.work:
            parent, step, start_ns = program.nodes[members[0]]
            if what == "prepared":
                state[members[0]] = tuple(prepared(step))
            elif what == "gate":
                state[members[0]] = conjugate(self.gate(*step[1:]), state[parent])
            elif what == "idle":
                keep(members, start_ns, [self.idle(lab(parent, start_ns), step[1])])
            else:
                steps = [program.nodes[m][1] for m in members]
                keep(members, start_ns, self.flux(lab(parent, start_ns), waveforms[step[1]], step[2],
                                                  [x[4] for x in steps], [x[3] for x in steps], [x[5] for x in steps]))
        out = np.empty((len(shots), 2, 3))
        pairs = {}
        for i, (shot, node) in enumerate(zip(shots, program.leaf)):
            value = state[node]
            if isinstance(value, tuple):
                out[i] = [abs(value[0])**2, abs(value[1])**2]
                continue
            marginals = cell.marginals(value)                     # also the solver's sanity check
            if not shot.final:
                out[i] = marginals
                continue
            if node not in pairs:
                pairs[node] = cell.pair_density(value)
            u = [np.eye(3, dtype=complex), np.eye(3, dtype=complex)]
            for role, level, theta, phi in shot.final:
                u[role] = gate_matrix(level, theta, phi) @ u[role]
            out[i] = pair_populations(conjugate(np.kron(u[0], u[1]), pairs[node]))
        return out

    def relaxation(self, shots):
        cell = self.cell
        return np.array([cell.marginals(cell.idle(cell.state(int(0 in s.excited), int(1 in s.excited), dressed=False),
                                                  s.delay_ns/1e9)) for s in shots])

    def spectroscopy(self, shots):
        cell = self.cell
        out = np.empty((len(shots), 2, 3))
        groups = {}
        for i, shot in enumerate(shots):
            groups.setdefault((shot.drive, shot.transition, shot.duration_ns, shot.amplitude), []).append(i)
        for (drive, transition, ns, amplitude), members in groups.items():
            frequencies = [shots[i].hz for i in members]
            if cell.settings.spectroscopy_model == "dressed_ladder":
                pc, pt = cell.spectroscopy_many(frequencies, drive=drive, transition=transition, duration=ns/1e9,
                                                amplitude=amplitude)
            else:
                rows = [cell.spectroscopy(f, drive=drive, transition=transition, duration=ns/1e9, amplitude=amplitude)
                        for f in frequencies]
                pc, pt = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
            out[members, 0], out[members, 1] = pc, pt
        return out


def _pass_populations(theta, bias, parking, kind, shots, program, waveforms):
    """Populations (shots, 2, 3) of one branch at one DC current, or None when the simulation fails there."""
    try:
        run = _Pass(theta, bias, parking)
        if kind == "gates":
            out = run.gates(program, shots, waveforms)
        elif kind == "relaxation":
            out = run.relaxation(shots)
        else:
            out = run.spectroscopy(shots)
    except (FloatingPointError, np.linalg.LinAlgError, ZeroDivisionError):
        return None
    return out if np.isfinite(out).all() else None


def populations(plan: Plan, theta, parking):
    """(populations[pass, shot, qubit, level], the cell of every pass) for a cell plan. Draws nothing.

    ``theta`` is the coupler's effective device now (``ChainCalibrationEnv._theta``) and ``parking`` its committed
    current, or None. The independent (branch, current) slices run on CHIPCAL_SIM_WORKERS processes; every slice
    is the same call for any worker count."""
    home = 0.0 if parking is None else float(parking)
    passes = [home if value is None else float(value) for value in plan.passes]
    branches = parity_branches(theta)
    shots = plan.shots
    if not shots:
        return np.zeros((len(passes), 0, 2, 3)), [Cell(branches[0][1], bias) for bias in passes]
    jobs = [(branch, bias, home, plan.kind, shots, plan.program, plan.waveforms) for _, branch in branches for bias in passes]
    parts = _map(_pass_populations, jobs)
    if any(part is None for part in parts):
        raise Failed()
    parts = np.array(parts).reshape(len(branches), len(passes), len(shots), 2, 3)
    mixed = branches[0][0]*parts[0]
    for (weight, _), part in zip(branches[1:], parts[1:]):
        mixed = mixed + weight*part
    return mixed, [Cell(branches[0][1], bias) for bias in passes]


def acquire(plan: Plan, pops, cells, theta, rng, noise=None):
    """The bins of every pass: ``values[pass][bin]`` is a complex number (average) or an array of shots (append)."""
    reference = Cell(theta, 0.)
    confusions = (theta.confusion_c, theta.confusion_t)
    try:
        reference_centers = [_iq_centers(reference, q) for q in (0, 1)]
        centers = [[_iq_centers(cell, q) for q in (0, 1)] for cell in cells]
    except ValueError:
        raise Failed() from None
    if not np.isfinite(pops).all() or pops.min() < -1e-6:
        raise Failed()
    values = [[None]*len(plan.bins) for _ in cells]
    for q in (0, 1):
        mine = [(p, b) for p in range(len(cells)) for b, item in enumerate(plan.bins) if item.role == q]
        sigma = reference.settings.iq_sigma*min(abs(np.diff(reference_centers[q])))
        lit = [(p, b) for p, b in mine if plan.bins[b].shot is not None]
        counts, start = {}, 0
        while start < len(lit):
            shots = plan.bins[lit[start][1]].shots
            stop = start
            while stop < len(lit) and plan.bins[lit[stop][1]].shots == shots:
                stop += 1
            rows = np.array([pops[p, plan.bins[b].shot, q] for p, b in lit[start:stop]])
            drawn = readout.measure(rows, confusions[q], shots, rng, noise=noise).reshape(-1, 3)
            counts.update(zip(lit[start:stop], drawn))
            start = stop
        for p, b in mine:
            item = plan.bins[b]
            iq = sigma*(rng.normal(size=item.shots) + 1j*rng.normal(size=item.shots))
            if item.shot is not None:
                iq = centers[p][q][np.repeat(np.arange(3), counts[p, b])] + iq
            if item.mode == "append":
                # The latent states above are sorted by level; a real record is not.
                values[p][b] = iq[rng.permutation(item.shots)]
            else:
                values[p][b] = complex(iq.mean())
    return values


def run_discovery(plan: Plan, discovery, lo):
    """Run a first-light plan on ``discovery`` and return its bins, ``values[0][bin]``.

    ``lo`` is the LO of every output during the request; the scan uses the addressed qubit's readout and drive
    LOs. ``discovery`` is changed (LOs, evidence, its random stream): hand over a copy and keep it only on
    success."""
    qubit = plan.discovery["action"]["qubit"]
    discovery.lo[discovery.feedline[qubit]] = lo[f"readout:{qubit}"]
    discovery.lo[f"drive:{qubit}"] = lo[f"drive:{qubit}"]
    settings, ladder, transition = discovery.settings, plan.discovery["ladder"], plan.discovery["transition"]
    if ladder is not None:
        low, high, points = ladder
        if transition == "f12":
            scale = settings.spec_amplitude_12_scale
            discovery.settings = replace(settings, spec_amplitude_min=low/scale, spec_amplitude_max=high/scale,
                                         spec_amplitude_12_points=points)
        else:
            discovery.settings = replace(settings, spec_amplitude_min=low, spec_amplitude_max=high,
                                         spec_amplitude_points=points)
    try:
        dataset, _, _ = discovery.execute({**plan.discovery["action"], "sweeps": dict(plan.discovery["action"]["sweeps"])})
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise Rejected(str(exc)) from None
    finally:
        discovery.settings = settings
    signal = np.atleast_2d(dataset.signal.values)
    return [[complex(signal[item.point]) for item in plan.bins]]


def bins_json(plan: Plan, values):
    """The bins as the plain JSON the client receives: one list per pass of [channel, index, I, Q]."""
    out = []
    for row in values:
        bins = []
        for item, value in zip(plan.bins, row):
            if item.mode == "append":
                bins.append([item.channel, item.index, [float(x) for x in value.real], [float(x) for x in value.imag]])
            else:
                bins.append([item.channel, item.index, float(value.real), float(value.imag)])
        out.append(bins)
    return out
