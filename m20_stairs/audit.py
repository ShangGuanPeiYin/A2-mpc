"""Independent MuJoCo contact and transfer scoring for single and continuous routes."""

import mujoco
import numpy as np

from a2_stairs.evaluation import DiagonalSwing
from .model import LEGS, WHEEL_GEOMS


class StairAudit:
    def __init__(self, model, data, steps, down):
        self.model = model
        names = ["ground"]
        if steps:
            names.extend(f"tread_{i:02}" for i in range(1, steps + 1))
            names.append("top_landing")
        self.surface = {
            model.geom(name).id: max(0, steps - i) if down else i for i, name in enumerate(names)
        }
        self.wheels = [model.body(leg + "_wheel").id for leg in LEGS]
        self.geoms = [model.geom(name).id for name in WHEEL_GEOMS]
        self.previous = data.xpos[self.wheels].copy()
        self.time = 0.0
        self.active = None
        self.transfers = []
        self.force = np.zeros(6)

    def contacts(self, data):
        """Only normal loads are released to the controller, via delayed feedback."""
        m = self.model
        loads = np.zeros(4)
        ids = np.full(4, -1)
        for i, c in enumerate(data.contact):
            a, b = int(c.geom1), int(c.geom2)
            if b in self.surface:
                a, b = b, a
            if a not in self.surface:
                continue
            mujoco.mj_contactForce(m, data, i, self.force)
            if self.force[0] < 1:
                continue
            body = m.geom_bodyid[b]
            if body not in self.wheels:
                raise RuntimeError(f"{m.body(int(body)).name} touched {m.geom(a).name}")
            if abs(c.frame[2]) < 0.90 or c.pos[2] < data.geom_xpos[a, 2] + m.geom_size[a, 2] - 0.008:
                raise RuntimeError(
                    f"{m.body(int(body)).name} hit edge or underside of {m.geom(a).name}"
                )
            leg = self.wheels.index(body)
            loads[leg] += self.force[0]
            ids[leg] = self.surface[a]
        return ids, loads

    def observe(self, data, ref, ids, loads):
        pair = tuple(ref.swing_pair) if ref.stage == "swing" else ()
        if self.active is not None and (not pair or self.active.identifier != ref.phase_id):
            self.transfers.append(self.active.result(True))
            self.active = None
        hubs = data.xpos[self.wheels]
        if len(pair) == 2:
            if self.active is None:
                self.active = DiagonalSwing(
                    ref.phase_id, pair, ref.landing_targets, ref.target_ids, self.previous, self.time
                )
            airborne = np.zeros(4, dtype=bool)
            for leg in pair:
                airborne[leg] = all(
                    mujoco.mj_geomDistance(self.model, data, self.geoms[leg], g, 0.003, None) > 0.001
                    for g in self.surface
                )
            self.active.observe(data.time, hubs, airborne, ids, loads)
        self.previous = hubs
        self.time = data.time

    @property
    def unverified(self):
        return [row["pair_id"] for row in self.transfers if not row["passed"]]
