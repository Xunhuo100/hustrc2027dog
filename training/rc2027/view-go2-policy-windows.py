"""Windows MuJoCo demonstration of the team's existing Go2 policy."""
from pathlib import Path
import argparse
import os
import time
import contextlib
import numpy as np
import mujoco
import mujoco.viewer

ROOT = Path(__file__).resolve().parent

def rotation(q):
    w, x, y, z = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--seconds', type=float, default=0)
    parser.add_argument('--robot', choices=['go2', 'go2w'], default='go2')
    args = parser.parse_args()
    wheeled = args.robot == 'go2w'
    n = 16 if wheeled else 12
    weights = np.load(ROOT / f'.{args.robot}-policy-demo/policy.npz')
    assert weights['0.weight'].shape[1] == (62 if wheeled else 50)
    assert weights['6.weight'].shape[0] == n
    def policy(obs):
        value = obs
        for layer in (0, 2, 4, 6):
            value = weights[f'{layer}.weight'] @ value + weights[f'{layer}.bias']
            if layer != 6:
                value = np.where(value > 0, value, np.expm1(np.minimum(value, 0)))
        return np.clip(value, -100, 100)
    # Relative paths avoid MuJoCo's Unicode absolute-path issue on this machine.
    robot_folder = 'go2_w' if wheeled else 'go2'
    os.chdir(ROOT / f'unitree_rl_gym_team/resources/robots/{robot_folder}/urdf')
    model = mujoco.MjModel.from_xml_path('scene_flat.xml')
    model.opt.timestep = .002
    data = mujoco.MjData(model)
    default = np.array([.1,.8,-1.5, -.1,.8,-1.5, .1,1.,-1.5, -.1,1.,-1.5], dtype=np.float32)
    wheels = np.array([3,7,11,15], dtype=int) if wheeled else np.array([],dtype=int)
    if wheeled:
        default = np.insert(default.reshape(4,3), 3, 0, axis=1).reshape(-1)
    kp = np.full(n,20.,dtype=np.float32)
    kd = np.full(n,.5,dtype=np.float32)
    kp[wheels] = 0
    kd[wheels] = .3
    assert model.nq == n+7 and model.nv == n+6 and model.nu == n
    names = [mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,i) for i in range(1,model.njnt)]
    expected_names = [f'{leg}_{joint}_joint' for leg in ('FL','FR','RL','RR')
                      for joint in (('hip','thigh','calf','foot') if wheeled else ('hip','thigh','calf'))]
    assert names == expected_names, names
    order = np.array([model.jnt_qposadr[model.actuator_trnid[a,0]]-7 for a in range(model.nu)])
    if wheeled:
        key = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_KEY,'home')
        assert key >= 0, 'Missing home keyframe'
        mujoco.mj_resetDataKeyframe(model,data,key)
    else:
        data.qpos[2] = .42
        data.qpos[7:] = default
    mujoco.mj_forward(model, data)
    action = np.zeros(n, dtype=np.float32)
    target = default.copy()
    command = np.array([.5,0,0], dtype=np.float32)
    print(f'TEAM {args.robot} pretrained policy loaded: {12+3*n+2} observations, {n} actions; forward command 0.5 m/s.', flush=True)
    manager = contextlib.nullcontext(None) if args.headless else mujoco.viewer.launch_passive(model,data)
    with manager as viewer:
        if viewer:
            viewer.cam.distance = 2.2
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -20
        counter = 0
        start = time.perf_counter()
        while (viewer is None or viewer.is_running()) and (not args.seconds or counter*.002 < args.seconds):
            tick = time.perf_counter()
            if counter % 10 == 0:
                rot = rotation(data.qpos[3:7])
                phase = counter*.002 % .45 / .45
                joint_obs = (data.qpos[7:]-default).copy()
                joint_obs[wheels] = 0
                obs = np.concatenate((rot.T @ data.qvel[:3]*2, data.qvel[3:6]*.25,
                    rot.T @ np.array([0,0,-1]), command*np.array([2,2,.25]),
                    joint_obs, data.qvel[6:]*.05, action,
                    [np.sin(2*np.pi*phase),np.cos(2*np.pi*phase)])).astype(np.float32)
                action = policy(np.clip(obs,-100,100))
                target = default + .25*action
            target_vel = np.zeros(n)
            target_vel[wheels] = 10*action[wheels]
            torque = kp*(target-data.qpos[7:])+kd*(target_vel-data.qvel[6:])
            data.ctrl[:] = np.clip(torque[order],model.actuator_ctrlrange[:,0],model.actuator_ctrlrange[:,1])
            mujoco.mj_step(model,data)
            counter += 1
            if not np.isfinite(data.qpos).all():
                raise RuntimeError('Non-finite simulation state')
            if counter % 500 == 0:
                vel = rotation(data.qpos[3:7]).T @ data.qvel[:3]
                wheel_info = f' wheel_target={np.round(target_vel[wheels],2)} wheel_actual={np.round(data.qvel[6:][wheels],2)}' if wheeled else ''
                print(f't={counter*.002:.1f}s height={data.qpos[2]:.3f} vx={vel[0]:.3f} xy={data.qpos[:2]}{wheel_info}',flush=True)
            if viewer and counter % 10 == 0:
                viewer.cam.lookat[:] = data.qpos[:3]
                viewer.sync()
            if viewer:
                remaining = .002-(time.perf_counter()-tick)
                if remaining > 0:
                    time.sleep(remaining)
        print(f'Finished {counter} steps in {time.perf_counter()-start:.1f}s.', flush=True)

if __name__ == '__main__':
    main()
