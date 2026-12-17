"""Measure closed-loop stair trials from MuJoCo contact and actuation data."""

import csv
import json
import itertools
from pathlib import Path

import mujoco
import numpy as np


LEGS = ("FL", "FR", "RL", "RR")


# Vertex signs and finite edges of a unit box, shared by the oriented shank
# boxes and the axis-aligned tread boxes.
_SIGNS = np.array(list(itertools.product((-1., 1.), repeat=3)))
_EDGE_IDX = np.array([(i, j) for i in range(8) for j in range(i)
                      if np.count_nonzero(_SIGNS[i] != _SIGNS[j]) == 1])


def box_clearance(center_a, rotation_a, half_a, center_b, half_b):
    """Distance from oriented boxes A to horizontal tread boxes B (pairwise).

    Disjoint convex polyhedra attain their minimum at vertex-face or edge-edge
    features. SAT additionally recognizes intersecting pairs, whose clearance is 0.
    Inputs share a leading pair axis. rotation_a maps local coordinates to world.
    """
    # Use B-centered coordinates throughout.
    offset = center_a - center_b
    rot_t = rotation_a.swapaxes(1, 2)
    va = offset[:, None, :] + (_SIGNS[None] * half_a[:, None, :]) @ rot_t
    vb = _SIGNS[None] * half_b[:, None, :]
    local_b = (vb - offset[:, None, :]) @ rotation_a
    vertex_gaps_a = np.maximum(np.abs(va) - half_b[:, None, :], 0.)
    vertex_gaps_b = np.maximum(np.abs(local_b) - half_a[:, None, :], 0.)
    vertex_d2 = np.minimum(np.sum(vertex_gaps_a**2, axis=-1).min(axis=1),
                           np.sum(vertex_gaps_b**2, axis=-1).min(axis=1))

    # Interior-interior candidates on nonparallel edge pairs. For parallel
    # segments the nearest pair also has a boundary endpoint, covered above.
    sa, ea = (va[:, _EDGE_IDX[:, k]] for k in (0, 1))
    sb, eb = (vb[:, _EDGE_IDX[:, k]] for k in (0, 1))
    u = (ea - sa)[:, :, None, :]
    v = (eb - sb)[:, None, :, :]
    w = sa[:, :, None, :] - sb[:, None, :, :]
    aa = (u * u).sum(axis=-1)
    bb = (u * v).sum(axis=-1)
    cc = (v * v).sum(axis=-1)
    dd = (u * w).sum(axis=-1)
    ee = (v * w).sum(axis=-1)
    denom = aa*cc - bb*bb
    valid = denom > 1e-12 * aa*cc
    denom = np.where(valid, denom, 1.)
    s = (bb*ee - cc*dd) / denom
    t = (aa*ee - bb*dd) / denom
    interior = valid & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    residual = w + s[..., None] * u - t[..., None] * v
    edge_d2 = np.where(interior, (residual*residual).sum(axis=-1), np.inf).min(axis=(1, 2))

    # Test all fifteen OBB separating axes for intersection. Degenerate cross
    # products naturally have zero projections, hence cannot separate boxes.
    identity = np.broadcast_to(np.eye(3), rotation_a.shape)
    cross = np.cross(rot_t[:, :, None, :], identity[:, None, :, :]).reshape(-1, 9, 3)
    axes = np.concatenate((identity, rot_t, cross), axis=1)
    delta = abs((axes * offset[:, None, :]).sum(axis=-1))
    ra = (abs(axes @ rotation_a) * half_a[:, None, :]).sum(axis=-1)
    rb = (abs(axes) * half_b[:, None, :]).sum(axis=-1)
    separated = (delta > ra + rb + 1e-12).any(axis=1)
    return np.where(separated, np.sqrt(np.minimum(vertex_d2, edge_d2)), 0.)


class Evaluator:
    """Update after each mj_step. Contact normals point from geom1 towards geom2."""

    def __init__(self, model, data, output_dir, *, save_replay=True, model_path=None):
        self.model = model
        self.out = Path(output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.save_replay = save_replay
        self.model_path = str(Path(model_path).resolve()) if model_path else ""
        self.feet = [model.geom(f"{leg}_foot_collision").id for leg in LEGS]
        self.leg_of = {geom: i for i, geom in enumerate(self.feet)}
        self.calf_geoms = [
            [i for i in range(model.ngeom)
             if (model.geom(i).name or "").startswith(f"{leg}_calf")
             and (model.geom(i).name or "").endswith("_collision")]
            for leg in LEGS
        ]
        treads = sorted((i for i in range(model.ngeom)
                         if (model.geom(i).name or "").startswith("tread_")),
                        key=lambda i: int(model.geom(i).name.split("_")[-1]))
        self.surfaces = [model.geom("ground").id, *treads, model.geom("top_landing").id]
        self.number = {gid: i for i, gid in enumerate(self.surfaces)}
        self.steps = len(treads)
        self.front_edges = data.geom_xpos[treads, 0] - model.geom_size[treads, 0]
        self.top_z = data.geom_xpos[treads, 2] + model.geom_size[treads, 2]
        self.edge_y = data.geom_xpos[treads, 1]
        self.half_width = model.geom_size[treads, 1]
        self.prev_pos = data.geom_xpos[self.feet].copy()
        self.prev_swings = ()
        self.shanks = np.concatenate(self.calf_geoms)
        self.plates = np.asarray(self.surfaces[1:])
        self.all_shank_gap = None
        self.prev_id = np.full(4, -1)
        self.support_ids = np.full(4, -1)
        self.support_force = np.zeros(4)
        self.tangent_speed = np.zeros(4)
        self.cumulative_slide = np.zeros(4)
        self.last_time = float(data.time)
        self.swing_duration = 0.
        self.short_support_duration = 0.
        self.short_support_streak = 0.
        self.longest_short_support = 0.
        self.low_support_duration = self.low_support_streak = 0.
        self.longest_low_support = self.shift_low_support = 0.
        self.max_torque_jump = 0.
        self.previous_torque = None
        self.min_loaded_edge = None
        self.point_jac = np.zeros((3, model.nv))
        self.support_start = self.prev_pos.copy()
        self.peak_slip = 0.
        self.max_landing_error = 0.
        self.min_edge_clearance = None
        self.min_shank_clearance = None
        self.min_landing_margin = None
        self.peak_torque = 0.
        self.saturation_steps = 0
        self.total_steps = 0
        self.peak_step = 0
        self.stable_since = None
        self.success = False
        self.last_failure = None
        self.failure_leg = None
        self.failure_surface = None
        self.samples = []
        self.times = []
        self.next_sample = 0.
        self._force = np.zeros(6)
        self._csv_file = (self.out / "steps.csv").open("w", newline="")
        self._csv = csv.writer(self._csv_file)
        self._csv.writerow(["time_s", "phase", "swing_leg", "solver_status",
                            "base_x", "base_y", "base_z", "peak_torque_Nm",
                            *[f"{l}_surface" for l in LEGS],
                            *[f"{l}_normal_force_N" for l in LEGS],
                            *[f"{l}_target_error_m" for l in LEGS],
                            *[f"{l}_contact_slide_speed_mps" for l in LEGS]])
        self._events_file = (self.out / "contacts.csv").open("w", newline="")
        self._events = csv.writer(self._events_file)
        self._events.writerow(["time_s", "leg", "surface", "event", "target_error_m",
                               "distance_to_edge_m"])
        self.last_planned_leg = None
        self.last_target_surface = None

    def _contacts(self, data):
        self.support_ids.fill(-1)
        self.support_force.fill(0)
        self.tangent_speed.fill(0)
        for c_index, c in enumerate(data.contact):
            a, b = int(c.geom1), int(c.geom2)
            if a in self.number:
                surface, robot, nz = a, b, c.frame[2]
            elif b in self.number:
                surface, robot, nz = b, a, -c.frame[2]
            else:
                continue
            mujoco.mj_contactForce(self.model, data, c_index, self._force)
            load = self._force[0]
            if load < 1.e-4:
                continue
            leg = self.leg_of.get(robot)
            if leg is None:
                name = self.model.geom(robot).name
                self.failure_leg = next((l for l in LEGS if name and name.startswith(l)), None)
                self.failure_surface = int(self.number[surface])
                return f"{name} touched {self.model.geom(surface).name}"
            if nz < .95:
                self.failure_leg = LEGS[leg]
                self.failure_surface = int(self.number[surface])
                side = "underside" if nz < -.5 else "edge"
                return f"{LEGS[leg]} hit {self.model.geom(surface).name} {side}"
            if surface == self.surfaces[0] and c.pos[0] > self.front_edges[0] + .032:
                self.failure_leg = LEGS[leg]
                self.failure_surface = 0
                return f"{LEGS[leg]} reached the floor below the staircase"
            if load >= 1.0 and load > self.support_force[leg]:
                self.support_ids[leg] = self.number[surface]
                self.support_force[leg] = load
                # Point Jacobian includes the foot sphere's angular velocity.
                # Stair contacts are static, so tangential world velocity equals
                # foot/terrain slip velocity (a rolling sphere may have zero slip).
                body = self.model.geom_bodyid[robot]
                mujoco.mj_jac(self.model, data, self.point_jac, None, c.pos, body)
                point_vel = self.point_jac @ data.qvel
                n = c.frame[:3]
                self.tangent_speed[leg] = np.linalg.norm(point_vel - n * np.dot(n, point_vel))
        return None

    def _clearance(self, data, leg, pos, sample):
        previous = self.prev_pos[leg]
        current = pos[leg]
        if leg in self.prev_swings and current[0] > previous[0]:
            crossed = np.flatnonzero((self.front_edges > previous[0]) &
                                     (self.front_edges <= current[0]))
            for i in crossed:
                s = (self.front_edges[i] - previous[0]) / (current[0] - previous[0])
                at_edge = previous + s * (current - previous)
                if abs(at_edge[1] - self.edge_y[i]) <= self.half_width[i]:
                    gap = at_edge[2] - self.top_z[i] - self.model.geom_size[self.feet[leg], 0]
                    if self.min_edge_clearance is None or gap < self.min_edge_clearance:
                        self.min_edge_clearance = float(gap)
        if sample:
            # Use actual box features. Generic MuJoCo 3.5 box-box distance
            # queries can yield spurious zero or negative separation here.
            geoms = self.calf_geoms[leg]
            x = data.geom_xpos[geoms, 0:1]
            near = ((self.front_edges < x + .20) & (self.front_edges > x - .40))
            gi, ti = np.nonzero(near)
            if len(gi):
                shank = np.asarray(geoms)[gi]
                tread = np.asarray(self.surfaces)[ti + 1]
                gap = float(np.min(box_clearance(data.geom_xpos[shank],
                    data.geom_xmat[shank].reshape(-1, 3, 3), self.model.geom_size[shank],
                    data.geom_xpos[tread], self.model.geom_size[tread])))
                if self.min_shank_clearance is None or gap < self.min_shank_clearance:
                    self.min_shank_clearance = gap

    def _sample_shanks(self, data):
        # AABB distance lower bound prunes pairs before exact OBB distances.
        g, b = self.shanks, self.plates
        R = data.geom_xmat[g].reshape(-1, 3, 3)
        half = self.model.geom_size
        extent = (abs(R) @ half[g, :, None])[:, :, 0]
        gap = abs(data.geom_xpos[g, None] - data.geom_xpos[b]) - extent[:, None] - half[b]
        lo = np.linalg.norm(np.maximum(gap, 0.), axis=2)
        i, j = np.nonzero(lo <= (self.all_shank_gap or lo.min()+.01))
        if i.size:
            distance = box_clearance(data.geom_xpos[g[i]], R[i], half[g[i]],
                                     data.geom_xpos[b[j]], half[b[j]])
            self.all_shank_gap = min(float(distance.min()), self.all_shank_gap if self.all_shank_gap is not None else np.inf)

    def update(self, data, *, swing_legs=None, swing_leg=None, targets=None, phase="", solver_status="", zero_command=False,
               planned_leg=None, target_surface=None):
        """Return a physical failure immediately. Success requires four loaded feet."""
        self.last_planned_leg = LEGS[planned_leg] if planned_leg is not None and planned_leg >= 0 else None
        self.last_target_surface = None if target_surface is None else int(target_surface)
        self.total_steps += 1
        self.last_failure = self._contacts(data)
        pos = data.geom_xpos[self.feet]
        target_errors = np.full(4, np.nan) if targets is None else np.linalg.norm(pos - targets, axis=1)
        self.peak_step = max(self.peak_step, int(max(self.support_ids)))
        t = float(data.time)
        dt = t - self.last_time
        self.cumulative_slide += dt * self.tangent_speed
        if swing_leg is not None:
            self.swing_duration += dt
        if swing_leg is not None and np.count_nonzero(self.support_ids >= 0) < 3:
            self.short_support_duration += dt
            self.short_support_streak += dt
            self.longest_short_support = max(self.longest_short_support, self.short_support_streak)
        else:
            self.short_support_streak = 0.
        if np.count_nonzero(self.support_ids >= 0) < 3:
            self.low_support_duration += dt
            self.low_support_streak += dt
            if phase == 'shift':
                self.shift_low_support += dt
            self.longest_low_support = max(self.longest_low_support, self.low_support_streak)
        else:
            self.low_support_streak = 0.
        if self.previous_torque is not None:
            self.max_torque_jump = max(self.max_torque_jump, float(abs(data.ctrl-self.previous_torque).max()))
        self.previous_torque = data.ctrl.copy()
        self.last_time = t
        sample = t + 1.e-9 >= self.next_sample
        if swing_legs is not None and sample:
            self._sample_shanks(data)
        swings = tuple(swing_legs) if swing_legs is not None else (() if swing_leg is None else (swing_leg,))
        for leg in swings:
            self._clearance(data, leg, pos, sample)
        for leg, surface in enumerate(self.support_ids):
            if surface < 0:
                continue
            if surface > 0:
                geom = self.surfaces[surface]
                gap = float(min(self.model.geom_size[geom, :2] - abs(data.geom_xpos[geom, :2] - pos[leg, :2])))
                if self.min_loaded_edge is None or gap < self.min_loaded_edge:
                    self.min_loaded_edge = gap
            if self.prev_id[leg] != surface:
                self.support_start[leg] = pos[leg]
                geom = self.surfaces[surface]
                margin = min(self.model.geom_size[geom, :2] - abs(data.geom_xpos[geom, :2] - pos[leg, :2]))
                err = float(target_errors[leg])
                self._events.writerow([t, LEGS[leg], surface, "touchdown", err, margin])
                if surface > 0:
                    self.min_landing_margin = float(min(margin, self.min_landing_margin)) if self.min_landing_margin is not None else float(margin)
                    if np.isfinite(err):
                        self.max_landing_error = max(err, self.max_landing_error)
            else:
                drift = np.linalg.norm(pos[leg, :2] - self.support_start[leg, :2])
                self.peak_slip = max(float(drift), self.peak_slip)
        peak = float(np.max(abs(data.actuator_force))) if self.model.nu else 0.
        self.peak_torque = max(peak, self.peak_torque)
        limits = self.model.actuator_ctrlrange
        limited = self.model.actuator_ctrllimited.astype(bool)
        if np.any(limited & ((data.ctrl <= limits[:, 0] + .01) | (data.ctrl >= limits[:, 1] - .01))):
            self.saturation_steps += 1
        landed = (self.support_ids == self.steps + 1).all()
        stable = (zero_command and landed and np.linalg.norm(data.qvel[:3]) < .05 and
                  np.linalg.norm(data.qvel[3:6]) < .10)
        if stable and self.stable_since is None:
            self.stable_since = t
        elif not stable:
            self.stable_since = None
        self.success = self.stable_since is not None and t - self.stable_since >= 2 - 1e-8
        if sample or self.last_failure or self.success:
            if sample:
                self.next_sample += 1 / 30.
            self._csv.writerow([t, phase, swing_leg, solver_status, *data.qpos[:3], peak,
                                *self.support_ids, *self.support_force, *target_errors, *self.tangent_speed])
            if self.save_replay:
                self.times.append(t)
                self.samples.append(data.qpos.copy())
        self.prev_id[:] = self.support_ids
        self.prev_pos[:] = pos
        self.prev_swings = swings
        if self.last_failure is None and not np.isfinite(data.qpos).all():
            self.last_failure = "nonfinite robot state"
        return self.last_failure

    def finish(self, data, reason=None, extra=None):
        self._csv_file.close()
        self._events_file.close()
        success = bool(self.success and not reason and not self.last_failure)
        result = dict(success=success, reason=self.last_failure or reason or ("summit" if success else "incomplete"),
                      step_count=self.steps, sim_time_s=float(data.time), support_ids=self.support_ids.tolist(),
                      highest_surface=self.peak_step, failed_leg=self.failure_leg, failed_surface=self.failure_surface,
                      planned_leg=self.last_planned_leg, planned_surface=self.last_target_surface,
                      min_foot_nosing_clearance_m=self.min_edge_clearance,
                      sampled_min_swing_shank_to_tread_m=self.min_shank_clearance,
                      min_touchdown_edge_distance_m=self.min_landing_margin,
                      max_touchdown_error_m=self.max_landing_error, max_stance_foot_drift_m=self.peak_slip,
                      swing_fraction_under_three_loaded_feet=self.short_support_duration / max(1e-12, self.swing_duration),
                      longest_swing_under_three_loaded_feet_s=self.longest_short_support,
                      cumulative_contact_slide_m=dict(zip(LEGS, self.cumulative_slide.tolist())),
                      under_three_s=self.low_support_duration,
                      shift_under_three_s=self.shift_low_support,
                      longest_under_three_s=self.longest_low_support,
                      peak_torque_change_Nm=self.max_torque_jump,
                      min_loaded_edge_m=self.min_loaded_edge,
                      peak_joint_torque_Nm=self.peak_torque, saturated_sample_fraction=self.saturation_steps / max(1, self.total_steps))
        if extra is not None:
            result.update(extra, sampled_min_all_shank_to_plate_m=self.all_shank_gap)
        result = {k: v.item() if isinstance(v, np.generic) else v for k, v in result.items()}
        if self.save_replay:
            if not self.times or data.time > self.times[-1]:
                self.times.append(float(data.time))
                self.samples.append(data.qpos.copy())
            np.savez_compressed(self.out / "replay.npz", time=self.times, qpos=self.samples,
                                steps=self.steps, dt=self.model.opt.timestep, model_path=self.model_path)
        (self.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return result
