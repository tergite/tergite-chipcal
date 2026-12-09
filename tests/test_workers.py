"""CHIPCAL_SIM_WORKERS must not change a measurement: the same populations for any worker count."""
import numpy as np
import pytest

from chipcal import tiers
from chipcal.core.actions import MeasureAction
from chipcal.envs import multimode_nodes
from chipcal.sim.multimode import PULSE_BATCH

SEED = 3000000


@pytest.fixture
def cell():
    device = tiers.sample("2q1c", SEED)
    env = tiers.make_env("2q1c", discovery=False)
    env.reset(seed=SEED, chain=device.chain)
    return env._env._theta(0), env._env.configs[0]


@pytest.fixture
def workers(monkeypatch):
    def use(count):
        monkeypatch.setenv("CHIPCAL_SIM_WORKERS", str(count))
    yield use
    multimode_nodes._close_pool()
    multimode_nodes._POOL = None


def _populations(cell, action):
    _, pc, pt, _, _ = multimode_nodes._populations(*cell, action)
    return np.stack([pc, pt])


PARAMETRIZATION = MeasureAction(node="cz_parametrization", shots=16, sweeps={
    "cz_pulse_frequencies": [400e6, 30e6, 9], "cz_pulse_amplitudes": [0.2, 0.2, 5], "cz_pulse_duration": 120e-9})


def test_sweep_is_cut_at_whole_solver_batches():
    for points in (1, 15, 16, 17, 45, 231, 5000):
        for count in (1, 2, 3, 4, 7, 64):
            chunks = multimode_nodes._batch_chunks(points, count)
            assert 1 <= len(chunks) <= count
            assert chunks[0][0] == 0 and chunks[-1][1] == points
            assert all(stop == nxt for (_, stop), (nxt, _) in zip(chunks, chunks[1:]))
            assert all(start % PULSE_BATCH == 0 and stop > start for start, stop in chunks)
    assert multimode_nodes._batch_chunks(45, 1) == [(0, 45)]


def test_parametrization_populations_do_not_depend_on_the_worker_count(cell, workers):
    """45 points are three solver batches. One worker integrates them in one call, four workers in three; a
    point's result depends on its batch (time step, step table), so the batches themselves must be the same."""
    workers(1)
    serial = _populations(cell, PARAMETRIZATION)
    workers(4)
    assert multimode_nodes._workers() == 4
    assert np.array_equal(_populations(cell, PARAMETRIZATION), serial)
    workers(3)
    multimode_nodes._close_pool()
    multimode_nodes._POOL = None
    assert np.array_equal(_populations(cell, PARAMETRIZATION), serial)


def test_single_worker_parametrization_is_the_v0_2_result(cell, workers):
    """Values recorded from release 0.2.1 with one worker: the fix must not move the default path."""
    workers(1)
    control, target = _populations(cell, PARAMETRIZATION)
    assert np.allclose(control[0, 8, 4], [0.039531389262037295, 0.42021392594672996, 0.5402546847913303], rtol=0, atol=1e-9)
    assert np.allclose(target[0, 3, 2], [0.006451457843665672, 0.9931127671222574, 0.00043577503419136687], rtol=0, atol=1e-9)
    assert np.allclose(control[0, 0, 0], [0.01975688042066585, 0.9802359868543327, 7.132725143696233e-06], rtol=0, atol=1e-9)


def test_chevron_and_spectroscopy_do_not_depend_on_the_worker_count(cell, workers):
    chevron = MeasureAction(node="cz_chevron", shots=16, sweeps={
        "cz_pulse_frequencies": [400e6, 20e6, 5], "cz_pulse_durations": [120e-9, 80e-9, 3], "cz_pulse_amplitude": 0.2})
    spectroscopy = MeasureAction(node="coupler_dc_spectroscopy", shots=16, sweeps={
        "dc_currents": [0.0, 4e-4, 3], "qubit_frequencies": [cell[0].f01_t, 10e6, 5], "drive_qubit": 1})
    workers(1)
    serial = [_populations(cell, chevron), _populations(cell, spectroscopy)]
    workers(4)
    assert np.array_equal(_populations(cell, chevron), serial[0])
    assert np.array_equal(_populations(cell, spectroscopy), serial[1])
