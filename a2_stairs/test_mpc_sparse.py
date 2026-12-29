"""Equivalent preview costs in OSQP's original and compact CSC layouts."""
import mujoco
import numpy as np
import pytest

from .dynamic import DynamicPlanner
from .gait_reference import DEFAULT_REFERENCE, load_reference
from .model import build_model, initialize
from .mpc import ALPHA_LOWER, ALPHA_UPPER, PreviewMPC, TuningFault
from .terrain import StairModel
from .tuning import Tuner


@pytest.fixture(scope='module')
def model():
    return build_model(4)


@pytest.fixture(scope='module')
def reference(model):
    data = mujoco.MjData(model)
    base = np.array([-1., 0., .43])
    feet = np.array([[-.74, .20, .032], [-.74, -.20, .032],
                     [-1.26, .20, .032], [-1.26, -.20, .032]])
    initialize(model, data, base, np.eye(3), feet)
    stair = StairModel.from_scene(model, data, 4)
    plan = DynamicPlanner(stair, feet, base, model=None, gait='auto', speed=.25,
                          horizon=20, prior=load_reference(DEFAULT_REFERENCE, .25))
    forces = np.full(4, 100.)
    return data, plan.update(0., feet, base, np.zeros(4, int), forces), forces


@pytest.mark.parametrize('horizon', [1, 4, 12, 20, 25])
def test_constant_pattern_for_all_gains(model, horizon):
    old = PreviewMPC(model, mu=.32, horizon=horizon)
    new = PreviewMPC(model, mu=.32, horizon=horizon, sparse_cost=True)
    n = 12*horizon
    assert old.cost.nnz == n*(n+1)//2+n
    assert new.cost.nnz == 3*n-12
    rng = np.random.default_rng(125)
    for alpha in [ALPHA_LOWER, ALPHA_UPPER, *rng.uniform(ALPHA_LOWER, ALPHA_UPPER, (8, 5)), np.ones(5)]:
        new.set_multipliers(alpha)
        old.set_multipliers(alpha)
        new._validate_structure()
        assert (new.cost != old.cost).nnz == 0
        assert (new.matrix != old.matrix).nnz == 0
        assert np.all(new.cost.data != 0)


def test_sparse_solver_setup_update_hold_restore(model, reference):
    data, ref, _ = reference
    old = PreviewMPC(model, mu=.32, horizon=20)
    new = PreviewMPC(model, mu=.32, horizon=20, sparse_cost=True)
    rng = np.random.default_rng(2026)
    # No policy, tuned, unchanged cost, and updated Px with warm starts.
    gains = [None, np.ones(5), None, *rng.uniform(ALPHA_LOWER, ALPHA_UPPER, (6, 5))]
    for i, alpha in enumerate(gains):
        data.time = i*.02
        if alpha is not None:
            for c in (old, new):
                c.set_multipliers(alpha)
        np.testing.assert_allclose(new.compute(data, ref), old.compute(data, ref), atol=1.e-7, rtol=0.)
        np.testing.assert_allclose(new.solution, old.solution, atol=1.e-8, rtol=0.)
    assert len(new.residuals) == len(gains)-1
    assert not new.failures
    new.restore(data.time)
    assert new.solver is None and not new.tuning
    assert new.cost.nnz == 708
    assert (new.cost != old._base_cost).nnz == 0
    assert np.isfinite(new.compute(data, ref)).all()


@pytest.mark.parametrize('fault', ['coefficient', 'layout', 'slots', 'solver', 'residual'])
def test_sparse_corruption_falls_back(model, reference, fault, monkeypatch):
    data, ref, forces = reference
    data.time = 0.
    mpc = PreviewMPC(model, mu=.32, horizon=20, sparse_cost=True)
    tuner = Tuner(lambda obs: np.array([1., -1., .5, .75, .1]))
    tuner.compute(data, ref, forces, mpc)
    tuner.steps = [None]
    data.time = .02
    old = mpc.solver
    if fault == 'coefficient':
        mpc.cost.data[mpc._force_off[0]] = np.nan
    if fault == 'layout':
        mpc.cost.indices[0] += 1
    if fault == 'slots':
        mpc._force_off[0] += 1
        with pytest.raises(TuningFault, match='slots'):
            mpc.set_multipliers(np.ones(5))
    if fault == 'solver':
        monkeypatch.setattr(old, 'update', lambda **kw: 1)
    if fault == 'residual':
        solve = old.solve

        def corrupt(**kwargs):
            solution = solve(**kwargs)
            solution.x[0] += 10.
            return solution

        monkeypatch.setattr(old, 'solve', corrupt)
    result = tuner.compute(data, ref, forces, mpc)
    if fault == 'residual':
        assert 'residuals' in tuner.reason
    assert np.isfinite(result).all()
    assert tuner.disabled and not mpc.tuning and mpc.solver is not old
    np.testing.assert_array_equal(mpc.effective, np.ones(5))
    np.testing.assert_array_equal(mpc.cost.data, mpc._base_cost.data)
