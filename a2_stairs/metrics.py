"""High-rate motion and contact diagnostics for two- and three-foot phases."""
import numpy as np
from scipy.spatial.transform import Rotation


def motion(t, x, y, vx, start=1., end=3.):
    if len(x) == 0 or x[0] >= start or x.max() < end:
        return {}
    a, b = np.argmax(x >= start), np.argmax(x >= end)
    if b <= a:
        return {}
    dx = np.diff(x[a:b+1])
    v = vx[a:b]
    return dict(mid_speed_mps=(end-start)/(t[b]-t[a]), mid_duration_s=t[b]-t[a],
                mid_stopped_fraction=np.mean(abs(v) < .02), mid_reverse_fraction=np.mean(v < -.02),
                mid_reverse_m=-np.minimum(dx, 0.).sum(), mid_vx_std_mps=v.std(),
                mid_lateral_travel_m=abs(np.diff(y[a:b+1])).sum())


def unplanned_loss(stance, loads, force):
    """A scheduled transfer ramp may deliberately unload one foot."""
    measured = force >= 1.
    return ((measured.sum(1) < 2)
            | np.any(stance & (loads >= .5) & ~measured, axis=1))


class MotionTrace:
    def __init__(self, speed_limits=None):
        self.frames = []
        self.speed_limits = speed_limits

    def append(self, data, ref, ev, wbc_s, tau_cmd, tau_wbc):
        self.frames.append((data.time, data.qpos[:7].copy(), data.qvel.copy(), ref.base_pos,
                            ref.base_vel, ref.stance, ref.scheduled_loading, ev.support_force.copy(),
                            data.actuator_force.copy(), wbc_s, tau_cmd.copy(), tau_wbc.copy(), data.qpos[7:].copy()))

    def finish(self, out, mpc):
        if not self.frames:
            return {}
        t, pose, vel, target, cmd, stance, loads, force, tau, wbc, tau_cmd, tau_wbc, joints = map(np.asarray, zip(*self.frames))
        np.savez_compressed(out/'motion.npz', time=t, pose=pose, vel=vel, joints=joints, target=target, cmd=cmd,
                            stance=stance, loads=loads, force=force, tau=tau, tau_cmd=tau_cmd, tau_wbc=tau_wbc,
                            mpc_s=mpc.times, wbc_s=wbc)
        dt = mpc.model.opt.timestep
        measured = force >= 1.
        count = measured.sum(1)
        rpy = Rotation.from_quat(pose[:, [4, 5, 6, 3]]).as_euler('xyz', degrees=True)
        error = tau_cmd - tau
        result = dict(command_peak_change_Nm=np.max(abs(np.diff(tau_cmd, axis=0)), initial=0.),
                      motor_rmse_Nm=np.sqrt(np.mean(error**2)),
                      motor_peak_error_Nm=np.max(np.abs(error)),
                      planned_two_s=np.sum(stance.sum(1) == 2)*dt,
                      measured_two_s=np.sum(count == 2)*dt,
                      under_two_s=np.sum(count < 2)*dt,
                      unplanned_loss_s=np.sum(unplanned_loss(stance, loads, force))*dt,
                      peak_roll_deg=abs(rpy[:, 0]).max(), peak_pitch_deg=abs(rpy[:, 1]).max(),
                      peak_yaw_deg=abs(rpy[:, 2]).max(), peak_lateral_m=abs(pose[:, 1]).max(),
                      abs_mechanical_work_J=np.sum(abs(tau*vel[:, 6:]))*dt,
                      mpc_fallbacks=mpc.failures, mpc_solves=len(mpc.times))
        if self.speed_limits is not None:
            qd = vel[:,6:]
            ratios = np.abs(qd)/self.speed_limits
            ranges = mpc.model.jnt_range[1:]
            margin = np.minimum(joints-ranges[:,0],ranges[:,1]-joints)
            result.update(max_joint_speed_ratio=ratios.max(),
                          min_joint_margin_rad=margin.min(),
                          speed_violation_s=dt*np.sum((ratios>1.).any(axis=1)),
                          max_joint_acceleration_rad_s2=np.max(abs(np.diff(qd,axis=0)),initial=0.)/dt,
                          peak_joint_speeds_rad_s=np.max(abs(qd),axis=0).tolist())
        for name, samples in [('mpc', mpc.times), ('wbc', wbc)]:
            for quantile in (50, 95, 99, 100):
                result[f'{name}_p{quantile}_ms'] = np.percentile(samples, quantile)*1000
        result.update(motion(t, pose[:, 0], pose[:, 1], vel[:, 0]))
        return result
