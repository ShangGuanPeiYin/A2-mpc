"""V5 unit checks plus closed-loop smoke tests."""

import tempfile
import unittest

import mujoco
import numpy as np

from .descent import station, Down, body, rolling
from .descent_lidar import Dual, DownMap, mounts
from .down_run import simulate
from .model import build_model
from .terrain import StairModel, Surface


class DescentTests(unittest.TestCase):
    def test_mount_chain(self):
        (front, R), (rear, Q) = mounts()
        np.testing.assert_allclose(front, [0.33767, 0, 0.08134])
        np.testing.assert_allclose(rear, [-0.279974, 0, 0.087337], atol=4e-6)
        np.testing.assert_allclose(R[:, 2], [1.0, 0, 0], atol=5e-6)
        np.testing.assert_allclose(Q[:, 2], [-1.0, 0, 0], atol=5e-6)

    def test_timestamp(self):
        dual = Dual(42)
        m = build_model(0)
        d = mujoco.MjData(m)
        d.qpos[:3] = [0, 0, 0.44]
        mujoco.mj_forward(m, d)
        for k in range(110):
            self.assertIsNone(dual.tick(k, m, d))
        front, rear = dual.tick(110, m, d)
        self.assertGreater(len(front), 100)
        self.assertGreater(len(rear), 100)
        self.assertLess(rear[:, 0].mean(), 0)
        self.assertGreater(front[:, 0].mean(), 0)

    def test_missing_lane_and_confirmation(self):
        m = DownMap()

        def plane(lo, hi, z):
            x, y = np.meshgrid(np.linspace(lo, hi, 100), np.linspace(-0.3, 0.3, 31))
            return np.column_stack((x.ravel(), y.ravel(), np.full(x.size, z)))

        first = plane(0, 1, 0.4)
        lower = plane(-0.2, -0.01, 0.17)
        empty = np.zeros((0, 3))
        for i, frame in enumerate([first, first, lower[lower[:, 1] > 0], empty, lower, lower]):
            m.observe([frame, empty], 0.1 * i)
            self.assertEqual(len(m.levels), [0, 1, 1, 1, 1, 2][i])
        self.assertIsNone(m.bottom)
        for i in range(2):
            m.observe([empty, plane(-1, -0.22, 0.0)], 0.6 + 0.1 * i)
        self.assertEqual(m.bottom, 2)

    def test_down_arc_and_stance(self):
        model = StairModel(
            (Surface(0, 0, 1, -0.4, 0.4, 0.23, 0.3), Surface(1, -0.2, 0, -0.4, 0.4, 0, 0.3)), 1
        )
        f, ids = station(model, 0, None)
        goal, target = station(model, 1, None)
        p = Down(model, f, ids, body(f), goal, target, 8)
        self.assertEqual(p.support.sum(1).min(), 3)
        self.assertTrue(np.isfinite(p.joints).all())
        for leg in [2, 3]:
            edge = np.flatnonzero(p.path[:, leg, 0] < 0)[0]
            self.assertGreater(p.path[edge, leg, 2], 0.23 + 0.032 + 0.03)
        np.testing.assert_allclose(p.path[-1], goal)
        self.assertTrue((p.sid[-1] == target).all())

    def test_trot_diagonals(self):
        model = StairModel(
            (Surface(0, 0, 1, -0.4, 0.4, 0.23, 0.3), Surface(1, -0.2, 0, -0.4, 0.4, 0, 0.3)), 1
        )
        f, ids = station(model, 0, None)
        goal, target = station(model, 1, None)
        p = Down(model, f, ids, body(f), goal, target, 12, gait="trot")
        self.assertEqual([tr.legs for tr in p.transfers], [(1, 2), (0, 3)])
        self.assertEqual(p.support.sum(1).min(), 2)
        self.assertLess(p.transfers[0].end, p.transfers[1].start)
        for tr in p.transfers:
            for leg in tr.legs:
                self.assertFalse(p.support[tr.start : tr.end, leg].any())
                self.assertTrue((p.sid[: tr.end, leg] == ids[leg]).all())
                self.assertTrue((p.sid[tr.end :, leg] == target[leg]).all())
        np.testing.assert_allclose(p.path[-1], goal)

    def test_trot_blends_only_confirmed_steps(self):
        surfaces = (Surface(0, 0, 1, -0.4, 0.4, 0.8, 0.3),) + tuple(
            Surface(i, -0.2 * i, 0.2 * (1 - i), -0.4, 0.4, 0.8 - 0.17 * i, 0.3) for i in range(1, 5)
        )

        def stride(n, visible, previous=None, hold=None):
            terrain = StairModel(surfaces[: visible + 1], visible)
            feet, ids = station(terrain, n - 1, None, continuous=True)
            goal, target = station(terrain, n, None, continuous=True)
            return rolling(terrain, n, None, feet, ids, body(feet), goal, target, 12, previous, hold)

        p = stride(2, 3)
        q = stride(3, 4, p)
        self.assertLess(p.outgoing[0], -0.15)
        self.assertEqual(q.index, q.start_tick)
        np.testing.assert_allclose(q.incoming, p.outgoing)
        for name in ("pose", "path", "loads", "support"):
            np.testing.assert_allclose(getattr(p, name)[p.stop], getattr(q, name)[q.index])
        np.testing.assert_allclose(p.velocity[p.stop - 1], q.velocity[q.index], atol=0.01)
        self.assertLess(p.loads[p.stop - 1, 1], 0.95)
        self.assertTrue((p.support.sum(axis=1) >= 2).all())
        for stop in (stride(3, 3, p), stride(3, 4, p, hold="scan timeout")):
            np.testing.assert_allclose(stop.outgoing, 0)
            np.testing.assert_allclose(stop.velocity[stop.stop], 0, atol=1e-3)
            self.assertTrue(stop.support[stop.stop :].all())

    def test_trot_scan_loss_during_blend(self):
        with tempfile.TemporaryDirectory() as folder:
            result = simulate([0.15] * 7, False, folder, gait="trot", dropout=3.7)
            self.assertEqual(result["reason"], "hold: scan timeout")
            self.assertFalse(result["completed"])
            self.assertTrue(np.all(np.load(folder + "/loads.npz")["load"][-500:] > 1))

    def test_trot_closed_loop(self):
        with tempfile.TemporaryDirectory() as folder:
            s = simulate([0.15, 0.23, 0.1], False, folder, gait="trot")
            self.assertTrue(s["completed"], s)
            self.assertEqual(s["min_support"], 2)
            self.assertGreater(s["two_s"], 1.0)
            with np.load(folder + "/loads.npz") as raw:
                air = raw["load"] < 1
                for pair in ([True, False, False, True], [False, True, True, False]):
                    self.assertGreater(np.sum((air == pair).all(axis=1)), 100)

    def test_single_drop(self):
        with tempfile.TemporaryDirectory() as folder:
            result = simulate([0.23], True, folder)
            self.assertTrue(result["completed"], result)
            self.assertEqual(result["crossings"], 4)

    def test_lost_scans(self):
        with tempfile.TemporaryDirectory() as folder:
            result = simulate([0.10, 0.23, 0.15], False, folder, dropout=2.8)
            self.assertFalse(result["bottom"])
            self.assertEqual(result["reason"], "hold: scan timeout")
            self.assertTrue(np.all(np.load(folder + "/loads.npz")["load"][-500:] > 1))


class ForwardDescentTests(unittest.TestCase):
    def test_two_frame_floor_extension(self):
        from .forward import station as forward_station

        mapper = DownMap(forward=True)
        empty = np.empty((0, 3))

        def plane(lo, hi, h):
            x, y = np.meshgrid(np.linspace(lo, hi, 100), np.linspace(-0.30, 0.30, 31))
            return np.column_stack((x.ravel(), y.ravel(), np.full(x.size, h)))

        def observe(points):
            mapper.observe((points, empty), mapper.scans * 0.1)

        for band in (plane(0, 1, 0.30), plane(-0.20, -0.02, 0.15)):
            observe(band)
            observe(band)
        self.assertEqual(len(mapper.levels), 2)
        feet, ids = forward_station(mapper.terrain(), 1, None)
        np.testing.assert_array_equal(ids, [1, 1, 0, 0])
        self.assertTrue(np.all(feet[:2, 0] < 0))
        self.assertLess(feet[0, 1], feet[1, 1])
        # One broad scan, a missing scan and a one-sided return cannot
        # retroactively turn a normal tread into a landing.
        wide = plane(-0.80, -0.02, 0.15)
        for frame in [wide, empty, wide[wide[:, 1] > 0], wide]:
            observe(frame)
            self.assertIsNone(mapper.bottom)
        observe(wide)
        self.assertEqual(mapper.bottom, 1)
        self.assertLess(mapper.levels[-1][0], -0.70)
        self.assertGreater(mapper.events[-1][1], -0.22)
        self.assertEqual(len(mapper.extensions), 1)
        forward_station(mapper.terrain(), 3, mapper.bottom)

    def test_forward_closed_loop(self):
        for solid in [True, False]:
            with self.subTest(solid=solid), tempfile.TemporaryDirectory() as folder:
                s = simulate([0.15, 0.14, 0.12, 0.16], solid, folder, forward=True)
                self.assertTrue(s["completed"], s)
                self.assertTrue(s["front_first"] and s["heading_downhill"])
                self.assertEqual(s["min_support"], 2)
                self.assertEqual(s["crossings"], 16)
                self.assertLess(s["yaw"], 5.0)
                self.assertIsNone(s["collision"])
                with np.load(folder + "/loads.npz") as raw:
                    x = raw["feet"][:, :, 0]
                    for edge in np.arange(4) * 0.20:
                        arrival = np.argmax(x < edge, axis=0)
                        self.assertLess(arrival[:2].max(), arrival[2:].min())
                    self.assertTrue(np.all(raw["load"][-1000:] >= 1.0))

    def test_forward_scan_loss(self):
        with tempfile.TemporaryDirectory() as folder:
            s = simulate([0.15] * 5, False, folder, dropout=2.4, forward=True)
            self.assertEqual(s["reason"], "hold: scan timeout")
            self.assertFalse(s["completed"])
            self.assertEqual(s["n"], 1)
            with np.load(folder + "/loads.npz") as raw:
                self.assertTrue((raw["load"][-500:] > 1).all())
