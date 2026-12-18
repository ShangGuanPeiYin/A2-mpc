"""Yaw-locked planar walking. Coordinates are forward and left in metres."""
import argparse
import numpy as np
import mujoco
from .model import build_model, initialize, FOOT_RADIUS, LEGS
from .planner import Reference, blend
from .control import WholeBodyController
from .mpc import ForceMPC
from .latency import Timing, Feedback, TorquePreview, foot_loads
from .motor import MotorResponse

DIRECTIONS = ('front','front-left','left','back-left','back','back-right','right','front-right')
HOME = np.array([[.26,.205], [.26,-.205], [-.26,.205], [-.26,-.205]])
STEP = .30
SWING = .22


class FlatPlan:
    """Interpolate velocity between half-strides and place diagonal pairs in turn."""
    def __init__(self, commands):
        v = np.asarray(commands, float)
        if v.ndim != 2 or v.shape[1] != 2 or not np.isfinite(v).all() or np.any(np.linalg.norm(v,axis=1) > .250001):
            raise ValueError('Expected planar velocities up to 0.25 m/s')
        self.v = np.vstack(([0,0], [0,0], v, np.zeros((5,2))))
        self.xy = np.vstack(([0,0], np.cumsum((self.v[:-1]+self.v[1:])*STEP/2,axis=0)))
        self.feet = np.zeros((len(self.v),4,3))
        self.feet[:,:,2] = FOOT_RADIUS
        self.feet[0,:,:2] = HOME
        for i in range(len(self.v)-1):
            self.feet[i+1] = self.feet[i]
            if i and np.any(self.v[i-1:i+2]):
                legs = [0,3] if i%2 else [1,2]
                target = self.xy[i+1] + .5*STEP*self.v[i+1]
                self.feet[i+1,legs,:2] = HOME[legs] + target

    def sample(self,t):
        i = min(int(t/STEP),len(self.v)-2)
        u = min(1.,t/STEP-i)
        dv = self.v[i+1]-self.v[i]
        xy = self.xy[i]+STEP*(u*self.v[i]+.5*u*u*dv)
        vel = self.v[i]+u*dv
        feet = self.feet[i].copy()
        delta = self.feet[i+1]-feet
        phase = (u*STEP-(STEP-SWING)/2)/SWING
        active = np.any(delta != 0,axis=1)
        s,d,a = blend(phase)
        feet += delta*s
        speed = delta*d/SWING
        acc = delta*a/SWING**2
        # Smooth lift and landing with zero endpoint velocity and acceleration.
        h,hv,ha = blend(2*min(phase,1-phase))
        feet[active,2] += .045*h
        speed[active,2] = .045*hv*(2 if phase<.5 else -2)/SWING
        acc[active,2] = .045*ha*4/SWING**2
        stance = ~(active & (0 < phase < 1))
        return feet,stance,speed,acc,np.r_[xy,.45],np.r_[vel,0.]

    def reference(self,t,mpc):
        feet,stance,speed,acc,pos,vel = self.sample(t)
        future = [self.sample(t+k*mpc.dt) for k in range(mpc.horizon)]
        contacts = np.array([f[1] for f in future])
        return Reference(pos,np.eye(3),vel,feet,speed,acc,stance,
                         np.array([f[0] for f in future]),contacts,False,'flat',-1,0,
                         stance.astype(float),np.zeros(6),contacts.astype(float))


def simulate(commands):
    plan = FlatPlan(commands)
    if np.max(abs(plan.xy)) > 1.45:
        raise ValueError("Path exceeds the 4 m square simulation floor")
    model = build_model(steps=0)
    dt = model.opt.timestep
    data = mujoco.MjData(model)
    initialize(model,data,[0,0,.45],np.eye(3),plan.feet[0])
    state = mujoco.MjData(model)
    motor = MotorResponse(12,dt,4,5)
    feedback = Feedback(1)
    preview = TorquePreview(Timing('high',4,5,2,0,True,4,5),dt,model.actuator_ctrlrange[:,1])
    mpc = ForceMPC(model)
    wbc = WholeBodyController(model,'mujoco')
    ids = {model.geom(leg+'_foot_collision').id:i for i,leg in enumerate(LEGS)}
    log = []
    for k in range(round((len(plan.v)-1)*STEP/dt)):
        obs = feedback.sample(data.qpos,data.qvel,foot_loads(model,data,ids))
        state.qpos[:],state.qvel[:],_ = preview.predict(model,obs)
        state.time = k*dt
        mujoco.mj_forward(model,state)
        r = plan.reference(state.time,mpc)
        forces = mpc.compute(state,r)
        tau = wbc.compute(state,r.feet,r.foot_vel,r.foot_acc,r.base_pos,r.base_rot,
                          r.base_vel,r.stance,forces,loading=r.loading,base_acc=r.base_acc)
        data.ctrl[:] = motor.step(preview.command(tau))
        mujoco.mj_step(model,data)
        mujoco.mj_forward(model,data)
        log.append(np.r_[data.time,data.qpos,data.qvel[:3],r.base_pos])
        if data.qpos[2]<.32:
            raise RuntimeError(f'fell at {data.time}')
    return np.array(log)


def route(names, speed=.2, strides=14):
    """Each direction lasts strides half-steps, without resetting the plant."""
    angles = np.arange(8)*np.pi/4
    vectors = dict(zip(DIRECTIONS, np.column_stack((np.cos(angles),np.sin(angles)))))
    return np.repeat([np.round(vectors[name],12)*speed for name in names], strides, axis=0)


def metrics(log):
    from scipy.spatial.transform import Rotation
    angles = Rotation.from_quat(log[:,[5,6,7,4]]).as_euler('xyz',degrees=True)
    err = np.linalg.norm(log[:,1:3]-log[:,23:25],axis=1)
    return dict(x_m=log[-1,1], y_m=log[-1,2], end_error_mm=1000*err[-1],
                max_error_mm=1000*err.max(), max_tilt_deg=abs(angles[:,:2]).max(),
                max_yaw_deg=abs(angles[:,2]).max(),
                stop_speed=np.linalg.norm(log[-100:,20:22],axis=1).max())


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directions',choices=DIRECTIONS,nargs='+')
    parser.add_argument('--speed',type=float,default=.2)
    parser.add_argument('--half-steps',type=int,default=14)
    parser.add_argument('--save')
    args = parser.parse_args()
    if not 0 < args.speed <= .25 or args.half_steps < 1:
        parser.error('Use speed in (0, 0.25] and positive half-steps')
    log = simulate(route(args.directions,args.speed,args.half_steps))
    if args.save:
        np.savez_compressed(args.save,qpos=log[:,1:20],time=log[:,0],steps=0,dt=.002,
                            model_path='',target=log[:,23:26])
    print(json.dumps(metrics(log),indent=2))


if __name__ == '__main__':
    main()
