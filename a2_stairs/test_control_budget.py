"""Check on-demand V4 previews and reusable WBC constraint/cost blocks."""
import pickle
from dataclasses import replace
from unittest.mock import patch

import mujoco
import numpy as np

from .adaptive import AdaptivePlanner, angles
from .control import _cone_rows, _force_cost
from .gait_reference import DEFAULT_REFERENCE, load_reference
from .model import build_model, initialize
from .terrain import StairModel
from .test_lidar import BASE, FEET


def test_joint_preview_is_private_to_the_reference_and_lazy_across_ipc():
    model = build_model(6)
    data = mujoco.MjData(model)
    initialize(model, data, BASE, np.eye(3), FEET)
    stairs = replace(StairModel.from_scene(model, data, 6), run_m=.20)
    planner = AdaptivePlanner(stairs, FEET, BASE, model=model, gait='auto',
                              speed=.30, prior=load_reference(DEFAULT_REFERENCE, .30), horizon=20)
    with patch('a2_stairs.adaptive.angles', wraps=angles) as ik:
        ref = planner.update(0., FEET, BASE, [0]*4, np.full(4, 100.))
        expected = angles(ref.preview_pose[:-1], ref.preview_rot[:-1], ref.preview_feet)
        worker = pickle.loads(pickle.dumps(ref))
        ik.assert_not_called()
        planner.path[:] = np.nan
        planner.pose[:] = np.nan
        planner.rotations[:] = np.nan
        for i, sample in enumerate((ref, worker), 1):
            np.testing.assert_array_equal(sample.preview_joints, expected)
            assert sample.preview_joints is sample.preview_joints
            assert ik.call_count == i


def test_wbc_blocks_follow_stance_count_gait_and_friction_changes():
    for count in range(5):
        for mu in (.48, .25, .32, .48):
            cone = [[0, 0, 1], [0, 0, -1], [1, 1, mu], [1, -1, mu], [-1, 1, mu], [-1, -1, mu]]
            rows = _cone_rows(count, mu)
            np.testing.assert_array_equal(rows, np.kron(np.eye(count), cone))
            assert not rows.flags.writeable
        for dynamic in (False, True):
            reg, diag = _force_cost(count, dynamic)
            weights = [.032, .032, .018] if dynamic else [.012, .012, .002]
            expected = np.tile(weights, count)**2
            np.testing.assert_array_equal(reg, expected)
            np.testing.assert_array_equal(diag, np.diag(expected + .007**2))
            assert not reg.flags.writeable and not diag.flags.writeable
