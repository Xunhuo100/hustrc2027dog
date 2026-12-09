"""Real CPU PhysX drop probes for exported geometry, including all tire holes."""
import json

import isaacgym
from isaacgym import gymapi
import numpy as np

from legged_gym.envs.rc2027.map_asset import ASSET_DIR, add_map, load_meshes


def main():
    manifest = json.loads((ASSET_DIR/'manifest.json').read_text())
    colliders = manifest['colliders']
    probes = [('wall',[.65,1.9,.9],.32),('bridge',[-2.1,1.9,.9],.12),
              ('platform',[2.9,1.9,.9],.22),
              ('rubble_pit',[-5.95,.9,.9],.12),
              ('frame_roof',[.55,-1.8,.9],.33),
              ('frame_clearance',[.55,-1.8,.15],.02)]
    for tire in range(8):
        bounds = np.array([c['bounds'] for c in colliders if '/tire_%02d_sector_'%tire in c['path']])
        assert len(bounds) == 48
        center = (bounds[:,0].min(0)+bounds[:,1].max(0))/2
        probes.append(('tire_%d_hole'%tire,[float(center[0]),float(center[1]),.9],.02))
        probes.append(('tire_%d_tread'%tire,[float(center[0]+.22),float(center[1]),.9],.185))
    # Additional top contacts cover cylinders and the source ditch mesh.
    for name, prefix in [('slalom','/post_0'),('ditch','/step_0')]:
        match = [c for c in colliders if c['obstacle']==name and c['path'].endswith(prefix)]
        if match:
            lo,hi = np.array(match[0]['bounds'])
            center = (lo+hi)/2
            probes.append((name,[float(center[0]),float(center[1]),.9],float(hi[2]+.02)))
    gym = gymapi.acquire_gym()
    params = gymapi.SimParams()
    params.dt = .005
    params.up_axis = gymapi.UP_AXIS_Z
    params.gravity = gymapi.Vec3(0,0,-9.81)
    params.use_gpu_pipeline = False
    params.physx.use_gpu = False
    params.physx.num_threads = 4
    params.physx.contact_offset = .001
    params.physx.rest_offset = 0.
    sim = gym.create_sim(0,-1,gymapi.SIM_PHYSX,params)
    if sim is None:
        raise RuntimeError('Cannot create PhysX contact check')
    try:
        add_map(gym,sim,load_meshes(),[0,0,0])
        options = gymapi.AssetOptions()
        options.density = 1000
        ball = gym.create_sphere(sim,.02,options)
        env = gym.create_env(sim,gymapi.Vec3(0,0,0),gymapi.Vec3(0,0,0),1)
        actors = []
        for i,(name,pos,expected) in enumerate(probes):
            pose = gymapi.Transform()
            pose.p = gymapi.Vec3(*pos)
            actors.append(gym.create_actor(env,ball,pose,name,i,0))
        gym.prepare_sim(sim)
        for _ in range(800):
            gym.simulate(sim)
            gym.fetch_results(sim,True)
        result = []
        for actor,(name,pos,expected) in zip(actors,probes):
            state = gym.get_actor_rigid_body_states(env,actor,gymapi.STATE_ALL)
            z = float(state['pose']['p']['z'][0])
            tolerance = .05 if name == 'rubble_pit' else .015
            result.append({'probe':name,'actual_z':z,'expected_z':expected,
                           'tolerance_m':tolerance,'passed':abs(z-expected)<tolerance})
        report = {'passed':all(r['passed'] for r in result),'backend':'Isaac Gym CPU PhysX',
                  'steps':800,'checks':result,'mesh_sha256':manifest['mesh_sha256']}
        out = ASSET_DIR/'checks'
        out.mkdir(exist_ok=True)
        (out/'contacts.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('RC2027_CONTACT_RESULT '+json.dumps(report))
        if not report['passed']:
            raise RuntimeError('RC2027 contact check failed')
    finally:
        gym.destroy_sim(sim)


if __name__ == '__main__':
    main()
