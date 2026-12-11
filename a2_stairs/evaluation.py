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


class DiagonalSwing:
    """One commanded diagonal transfer, including any wait for the second foot."""

    def __init__(self, identifier, pair, goals, surfaces, previous, start):
        self.identifier = int(identifier)
        self.pair = tuple(int(i) for i in pair)
        if set(self.pair) not in ({0, 3}, {1, 2}) or len(self.pair) != 2:
            raise ValueError("trot must swing FL+RR or FR+RL")
        self.legs = np.asarray(self.pair)
        self.support_legs = np.array(sorted({0, 1, 2, 3} - set(self.pair)))
        self.goals = np.asarray(goals, dtype=float)
        self.surfaces = np.asarray(surfaces, dtype=int)
        if self.goals.shape == (4, 3):
            self.goals = self.goals[self.legs]
        if self.surfaces.shape == (4,):
            self.surfaces = self.surfaces[self.legs]
        if self.goals.shape != (2, 3) or self.surfaces.shape != (2,):
            raise ValueError("pair goals and surface IDs are required for both feet")
        self.goals = self.goals.copy()
        self.surfaces = self.surfaces.copy()
        self.start = float(start)
        self.end = self.start
        self.air_time = 0.
        self.progress = np.zeros(2)
        self.prev_xy_error = np.linalg.norm(previous[self.legs, :2] - self.goals[:, :2], axis=1)
        self.lifted = np.zeros(2, dtype=bool)
        self.touch_times = np.full(2, np.nan)
        self.unloaded_time = np.zeros(2)
        self.min_support_force = np.full(2, np.inf)

    def observe(self, t, positions, air, ids, loads):
        dt = t - self.end
        self.end = t
        pair_air = air[self.legs]
        delta = positions[self.legs] - self.goals
        xy_error = np.linalg.norm(delta[:, :2], axis=1)
        # Measure horizontal motion so a pair lifting vertically in place does
        # not receive credit simply because the target tread is higher.
        # Net approach in the common airborne interval; both feet must make
        # measured progress even when the controller advertises two swing tasks.
        if pair_air.all():
            self.air_time += dt
            self.progress += self.prev_xy_error - xy_error
        self.prev_xy_error = xy_error
        self.lifted |= pair_air
        on_goal = (ids[self.legs] == self.surfaces) & (xy_error < .045)
        newly_landed = ~np.isfinite(self.touch_times) & self.lifted & on_goal
        self.touch_times[newly_landed] = t
        self.unloaded_time += dt * (loads[self.support_legs] < 1.)
        self.min_support_force = np.minimum(self.min_support_force, loads[self.support_legs])

    def result(self, complete):
        fraction = self.air_time / max(1e-12, self.end - self.start)
        landed = np.isfinite(self.touch_times).all()
        passed = bool(complete and landed and fraction >= .5 - 1e-10 and min(self.progress) > .001)
        return dict(pair_id=self.identifier, pair="+".join(LEGS[i] for i in sorted(self.pair)),
                    start_s=self.start, end_s=self.end, complete=bool(complete),
                    both_air_s=self.air_time, both_air_fraction=fraction,
                    progress_foot1_m=float(self.progress[0]), progress_foot2_m=float(self.progress[1]),
                    target_surface_foot1=int(self.surfaces[0]), target_surface_foot2=int(self.surfaces[1]),
                    touchdown_foot1_s=float(self.touch_times[0]) if np.isfinite(self.touch_times[0]) else None,
                    touchdown_foot2_s=float(self.touch_times[1]) if np.isfinite(self.touch_times[1]) else None,
                    touchdown_offset_s=float(abs(self.touch_times[1]-self.touch_times[0])) if landed else None,
                    supports="+".join(LEGS[i] for i in self.support_legs),
                    unloaded_support1_s=float(self.unloaded_time[0]),
                    unloaded_support2_s=float(self.unloaded_time[1]),
                    minimum_support1_N=float(self.min_support_force[0]),
                    minimum_support2_N=float(self.min_support_force[1]), passed=passed)


class Evaluator:
    """Update after each mj_step. Contact normals point from geom1 towards geom2."""

    def __init__(self, model, data, output_dir, *, save_replay=True, model_path=None, gait="crawl", platform_walk_distance=0.):
        if gait not in ("crawl", "trot"):
            raise ValueError("gait must be crawl or trot")
        self.platform_walk_distance = platform_walk_distance
        self.platform_entry_x = None
        self.platform_entry_time = None
        self.gait = gait
        self.active_pair = None
        self.transfers = []
        self.replay_support = []
        self.replay_air = []
        self.replay_pair = []
        self.replay_phase = []
        self.latest_pair_mask = np.zeros(4, dtype=bool)
        self.latest_phase = ""
        self.foot_min_edge = np.full(4, np.inf)
        self.shank_min_gap = np.full(4, np.inf)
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
        self.surface_centers = data.geom_xpos[self.surfaces].copy()
        self.surface_sizes = model.geom_size[self.surfaces].copy()
        self.air = np.zeros(4, dtype=bool)
        self.number = {gid: i for i, gid in enumerate(self.surfaces)}
        self.steps = len(treads)
        self.front_edges = data.geom_xpos[treads, 0] - model.geom_size[treads, 0]
        self.top_z = data.geom_xpos[treads, 2] + model.geom_size[treads, 2]
        self.edge_y = data.geom_xpos[treads, 1]
        self.half_width = model.geom_size[treads, 1]
        self.prev_pos = data.geom_xpos[self.feet].copy()
        self.prev_swing = ()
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
        failure = None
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
            under_floor = surface == self.surfaces[0] and c.pos[0] > self.front_edges[0] + .032
            if leg is None or nz < .95 or under_floor:
                if failure is None:
                    self.failure_surface = int(self.number[surface])
                    name = self.model.geom(robot).name or "robot"
                    self.failure_leg = next((l for l in LEGS if name.startswith(l)), None)
                    if leg is None:
                        failure = f"{name} touched {self.model.geom(surface).name}"
                    elif nz < .95:
                        side = "underside" if nz < -.5 else "edge"
                        failure = f"{LEGS[leg]} hit {self.model.geom(surface).name} {side}"
                    else:
                        failure = f"{LEGS[leg]} reached the floor below the staircase"
                continue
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
        return failure

    def _clearance(self, data, leg, pos, sample):
        previous = self.prev_pos[leg]
        current = pos[leg]
        if leg in self.prev_swing and current[0] > previous[0]:
            crossed = np.flatnonzero((self.front_edges > previous[0]) &
                                     (self.front_edges <= current[0]))
            for i in crossed:
                s = (self.front_edges[i] - previous[0]) / (current[0] - previous[0])
                at_edge = previous + s * (current - previous)
                if abs(at_edge[1] - self.edge_y[i]) <= self.half_width[i]:
                    gap = at_edge[2] - self.top_z[i] - self.model.geom_size[self.feet[leg], 0]
                    self.foot_min_edge[leg] = min(self.foot_min_edge[leg], gap)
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
                self.shank_min_gap[leg] = min(self.shank_min_gap[leg], gap)
                if self.min_shank_clearance is None or gap < self.min_shank_clearance:
                    self.min_shank_clearance = gap

    def _close_pair(self, complete):
        if self.active_pair is None:
            return None
        row = self.active_pair.result(complete)
        self.transfers.append(row)
        self.active_pair = None
        path = self.out / "diagonal_windows.csv"
        with path.open("w" if len(self.transfers) == 1 else "a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if len(self.transfers) == 1:
                writer.writeheader()
            writer.writerow(row)
        if complete and not row["passed"]:
            return (f"diagonal {row['pair_id']} {row['pair']} failed: "
                    f"air={row['both_air_fraction']:.3f}, "
                    f"progress=({row['progress_foot1_m']:.3f},{row['progress_foot2_m']:.3f}) m, "
                    f"touchdowns=({row['touchdown_foot1_s']},{row['touchdown_foot2_s']})")

    def _observe_pair(self, pair, identifier, goals, surfaces, pos, t):
        self.latest_pair_mask[:] = False
        if self.active_pair is not None and (pair is None or identifier != self.active_pair.identifier):
            error = self._close_pair(True)
            if error:
                return error
        if pair is None:
            return None
        if self.active_pair is None:
            current = "+".join(LEGS[i] for i in sorted(pair))
            if self.transfers and current == self.transfers[-1]["pair"]:
                return f"expected alternating diagonal, repeated {current}"
            self.active_pair = DiagonalSwing(identifier, pair, goals, surfaces, self.prev_pos, self.last_time)
        elif tuple(pair) != self.active_pair.pair:
            raise ValueError("diagonal pair changed inside a swing window")
        self.latest_pair_mask[self.active_pair.legs] = True
        self.active_pair.observe(t, pos, self.air, self.support_ids, self.support_force)

    def _replay_sample(self, data):
        self.times.append(float(data.time))
        self.samples.append(data.qpos.copy())
        self.replay_support.append(self.support_ids.copy())
        self.replay_air.append(self.air.copy())
        self.replay_pair.append(self.latest_pair_mask.copy())
        self.replay_phase.append(self.latest_phase)

    def update(self, data, *, swing_leg=None, targets=None, phase="", solver_status="", zero_command=False,
               planned_leg=None, target_surface=None, swing_legs=None, pair=None, pair_id=None,
               pair_targets=None, pair_surfaces=None):
        """Return a physical failure immediately. Success requires four loaded feet."""
        self.last_planned_leg = LEGS[planned_leg] if planned_leg is not None and planned_leg >= 0 else None
        self.last_target_surface = None if target_surface is None else int(target_surface)
        self.latest_phase = str(phase)
        swings = tuple(int(i) for i in swing_legs) if swing_legs is not None else (() if swing_leg is None else (swing_leg,))
        self.total_steps += 1
        self.last_failure = self._contacts(data)
        pos = data.geom_xpos[self.feet]
        # Positive sphere-to-box separation is independent of contact load.
        offsets = np.maximum(abs(pos[:, None] - self.surface_centers) - self.surface_sizes, 0.)
        gap = np.min(np.linalg.norm(offsets, axis=-1), axis=1) - self.model.geom_size[self.feet, 0]
        self.air = gap > .001
        target_errors = np.full(4, np.nan) if targets is None else np.linalg.norm(pos - targets, axis=1)
        self.peak_step = max(self.peak_step, int(max(self.support_ids)))
        t = float(data.time)
        if self.gait == "trot":
            if swings and (pair is None or not set(swings).issubset(pair)):
                self.last_failure = self.last_failure or "swing command outside its diagonal window"
            else:
                window_failure = self._observe_pair(pair, pair_id, pair_targets, pair_surfaces, pos, t)
                self.last_failure = self.last_failure or window_failure
        dt = t - self.last_time
        self.cumulative_slide += dt * self.tangent_speed
        if swings:
            self.swing_duration += dt
        if swings and np.count_nonzero(self.support_ids >= 0) < 3:
            self.short_support_duration += dt
            self.short_support_streak += dt
            self.longest_short_support = max(self.longest_short_support, self.short_support_streak)
        else:
            self.short_support_streak = 0.
        self.last_time = t
        sample = t + 1.e-9 >= self.next_sample
        for leg in swings:
            self._clearance(data, leg, pos, sample)
        for leg, surface in enumerate(self.support_ids):
            if surface < 0:
                continue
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
        if landed and self.platform_entry_x is None:
            self.platform_entry_x = float(data.qpos[0])
            self.platform_entry_time = t
        walked = self.platform_entry_x is not None and data.qpos[0] - self.platform_entry_x >= self.platform_walk_distance
        stable = (zero_command and landed and (self.platform_walk_distance == 0. or walked) and np.linalg.norm(data.qvel[:3]) < .05 and
                  np.linalg.norm(data.qvel[3:6]) < .10)
        if stable and self.stable_since is None:
            self.stable_since = t
        elif not stable:
            self.stable_since = None
        self.success = self.stable_since is not None and t - self.stable_since >= 2 - 1e-8
        if self.success and self.gait == "trot":
            verified = (len(self.transfers) >= 2 and {r["pair"] for r in self.transfers} == {"FL+RR", "FR+RL"}
                        and all(r["passed"] for r in self.transfers))
            if not verified:
                self.success = False
                self.last_failure = self.last_failure or "summit without verified diagonal cycles"
        if sample or self.last_failure or self.success:
            if sample:
                self.next_sample += 1 / 30.
            self._csv.writerow([t, phase, "+".join(str(i) for i in swings), solver_status, *data.qpos[:3], peak,
                                *self.support_ids, *self.support_force, *target_errors, *self.tangent_speed])
            if self.save_replay:
                self._replay_sample(data)
        self.prev_id[:] = self.support_ids
        self.prev_pos[:] = pos
        self.prev_swing = swings
        if self.last_failure is None and not np.isfinite(data.qpos).all():
            self.last_failure = "nonfinite robot state"
        return self.last_failure

    def finish(self, data, reason=None):
        self._close_pair(False)
        self._csv_file.close()
        self._events_file.close()
        success = bool(self.success and not reason and not self.last_failure)
        result = dict(success=success, gait=self.gait, reason=self.last_failure or reason or ("summit" if success else "incomplete"),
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
                      peak_joint_torque_Nm=self.peak_torque, saturated_sample_fraction=self.saturation_steps / max(1, self.total_steps))
        if self.gait == "trot":
            completed = [r for r in self.transfers if r["complete"]]
            offsets = [r["touchdown_offset_s"] for r in completed if r["touchdown_offset_s"] is not None]
            result.update(platform_entry_time_s=self.platform_entry_time,
                          platform_forward_m=float(data.qpos[0] - self.platform_entry_x) if self.platform_entry_x is not None else None,
                          platform_walk_target_m=self.platform_walk_distance,
                          completed_diagonal_transfers=len(completed),
                          verified_diagonal_transfers=sum(r["passed"] for r in completed),
                          min_pair_air_fraction=min((r["both_air_fraction"] for r in completed), default=None),
                          max_pair_touchdown_offset_s=max(offsets, default=None),
                          foot_nosing_clearance_m={l: float(x) if np.isfinite(x) else None for l, x in zip(LEGS, self.foot_min_edge)},
                          sampled_shank_clearance_m={l: float(x) if np.isfinite(x) else None for l, x in zip(LEGS, self.shank_min_gap)})
        result = {k: v.item() if isinstance(v, np.generic) else v for k, v in result.items()}
        if self.save_replay:
            if not self.times or data.time > self.times[-1]:
                self._replay_sample(data)
            np.savez_compressed(self.out / "replay.npz", time=self.times, qpos=self.samples,
                                steps=self.steps, dt=self.model.opt.timestep, model_path=self.model_path,
                                surface=self.replay_support, air=self.replay_air, pair=self.replay_pair,
                                phase=self.replay_phase, gait=self.gait)
        (self.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        return result
